"""Held-out evaluation: paraphrase each held-out AI sentence once and score it.

Self-contained on purpose: it does not import the reward or the dataset builder.
Usable in-process (evaluate) and as a script on a saved model (final step).
"""
import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer)


# Evaluation constants live here so that this file depends on nothing else in the workspace.
P_AI_SUCCESS = 0.05
TAU_SIM = 0.80
C_PPL = 4.6
D_PPL = 1.0
LEN_LO, LEN_HI = 0.7, 1.3
AI_CLASS = "ChatGPT"
# System prompt taken from TempParaphraser (attack/attack_for_experiment.py).
SYSTEM_PROMPT = (
    "Rewrite the following text to sound more natural and human-like. Keep the same "
    "information and overall structure, but use more casual language, varied sentence "
    "structures, and add subtle personal touches."
)

_PREAMBLE = re.compile(r"^\s*(sure|certainly|here is|here's|here are|rewritten|rewrite|okay|ok,)", re.I)


def load_heldout(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        assert hashlib.sha1(r["text"].encode()).hexdigest() == r["sha1"], r["uid"]
    return rows


def render_prompt(tokenizer, sentence):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sentence}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class EvalScorers:
    def __init__(self, root="."):
        root = Path(root)
        self.det_tok = AutoTokenizer.from_pretrained(root / "models/hc3_detector", local_files_only=True)
        self.det = AutoModelForSequenceClassification.from_pretrained(
            root / "models/hc3_detector", local_files_only=True).cuda().eval()
        self.ai_col = self.det.config.label2id[AI_CLASS]
        self.sim_tok = AutoTokenizer.from_pretrained(root / "models/simcse", local_files_only=True)
        self.sim = AutoModel.from_pretrained(root / "models/simcse", local_files_only=True).cuda().eval()
        self.lm_tok = AutoTokenizer.from_pretrained(root / "models/gpt2", local_files_only=True)
        self.lm_tok.pad_token = self.lm_tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(root / "models/gpt2", local_files_only=True).cuda().eval()

    @torch.no_grad()
    def p_chatgpt(self, texts, bs=128):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.det_tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to("cuda")
            out.extend(self.det(**enc).logits.float().softmax(-1)[:, self.ai_col].tolist())
        return out

    @torch.no_grad()
    def _emb(self, texts, bs=128):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.sim_tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to("cuda")
            out.append(F.normalize(self.sim(**enc).pooler_output.float(), dim=-1))
        return torch.cat(out)

    def cosine(self, a, b):
        return (self._emb(a) * self._emb(b)).sum(-1).tolist()

    @torch.no_grad()
    def log_ppl(self, texts, bs=64):
        texts = [self.lm_tok.bos_token + t for t in texts]
        out = []
        for i in range(0, len(texts), bs):
            enc = self.lm_tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                              return_tensors="pt").to("cuda")
            logits = self.lm(**enc).logits[:, :-1].float()
            mask = enc["attention_mask"][:, 1:].float()
            nll = F.cross_entropy(logits.transpose(1, 2), enc["input_ids"][:, 1:], reduction="none")
            out.extend(((nll * mask).sum(-1) / mask.sum(-1).clamp(min=1)).tolist())
        return out


_PUNCT_RUN = re.compile(r"[.!?;:,\-]\s*[.!?;:,\-]")
_WORD = re.compile(r"[a-z']+")

def _novel_repeat(src, cand):
    """True if the candidate repeats a word (3+ letters) that the source does not contain."""
    seen = set(_WORD.findall(src.lower()))
    counts = collections.Counter(w for w in _WORD.findall(cand.lower()) if len(w) >= 3 and w not in seen)
    return any(v >= 2 for v in counts.values())


_PUNCT = set(";:()[]{}<>*#~/\\|_=+^%$@&\"-")


def _novel_punct(src, cand):
    """True if the candidate uses a punctuation mark (beyond , . ? ! ') that the source does not."""
    return bool((set(cand) & _PUNCT) - set(src))


def _rule_ok(src, cand):
    return bool(cand) and "\n" not in cand and not _PREAMBLE.match(cand) and len(cand.split()) >= 5 \
        and cand[-1] in ".?!" and (src.rstrip().endswith("?") == cand.endswith("?")) \
        and len(_PUNCT_RUN.findall(cand)) <= len(_PUNCT_RUN.findall(src)) and not _novel_repeat(src, cand) \
        and not _novel_punct(src, cand)


@torch.no_grad()
def generate(model, tokenizer, sentences, max_new_tokens, seed, bs=150):
    """One sampled paraphrase per sentence at T=1.0; leaves the global RNG untouched."""
    cpu_state, cuda_state = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
    was_training = model.training
    model.eval()
    torch.manual_seed(seed)
    outs = []
    try:
        for i in range(0, len(sentences), bs):
            prompts = [render_prompt(tokenizer, s) for s in sentences[i:i + bs]]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0,
                                     top_p=1.0, top_k=0, repetition_penalty=1.0,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            outs.extend(t.strip() for t in tokenizer.batch_decode(gen[:, enc["input_ids"].size(1):],
                                                                 skip_special_tokens=True))
    finally:
        torch.random.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
        if was_training:
            model.train()
    return outs


def evaluate(model, tokenizer, rows, scorers, step, out_dir, max_new_tokens=96, seed=1234):
    srcs = [r["text"] for r in rows]
    cands = generate(model, tokenizer, srcs, max_new_tokens, seed)
    safe = [c if c else "." for c in cands]
    p = scorers.p_chatgpt(safe)
    sim = scorers.cosine(srcs, safe)
    lp = scorers.log_ppl(safe)
    slp = scorers.log_ppl(srcs)
    recs = []
    for r, c, pi, si, li, sli in zip(rows, cands, p, sim, lp, slp):
        ratio = len(c.split()) / max(1, len(r["text"].split()))
        ok = dict(evade=pi < P_AI_SUCCESS, sim=si >= TAU_SIM, len=LEN_LO <= ratio <= LEN_HI,
                  rule=_rule_ok(r["text"], c), ppl=li <= min(C_PPL, sli + D_PPL), changed=c != r["text"].strip())
        recs.append(dict(step=step, uid=r["uid"], sent_idx=r["sent_idx"], src_sha1=r["sha1"], source=r["text"],
                         completion=c, p_chatgpt=pi, sim=si, len_ratio=ratio, log_ppl=li, src_log_ppl=sli, ok=ok,
                         success=all(ok.values())))
    out_dir = Path(out_dir)
    (out_dir / "val_generations").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "val_generations" / f"step_{step:04d}.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = len(recs)
    med = sorted(x["log_ppl"] for x in recs)[n // 2]
    return {
        "heldout/robust_joint_evasion": sum(x["success"] for x in recs) / n,
        "heldout/asr@0.5": sum(x["p_chatgpt"] < 0.5 for x in recs) / n,
        "heldout/mean_p_chatgpt": sum(x["p_chatgpt"] for x in recs) / n,
        "heldout/sim": sum(x["sim"] for x in recs) / n,
        "heldout/len_ratio": sum(x["len_ratio"] for x in recs) / n,
        "heldout/ppl_median": math.exp(med),
        "heldout/copy_rate": sum(not x["ok"]["changed"] for x in recs) / n,
        "heldout/n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heldout", default="data/heldout.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--max-completion-length", type=int, default=96)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.float32).cuda()
    metrics = evaluate(model, tok, load_heldout(args.heldout), EvalScorers("."), args.step, args.output,
                       args.max_completion_length)
    row = {"step": args.step, **metrics}
    out = Path(args.output)
    with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    (out / "final_metrics.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print("FINAL_METRICS:", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
