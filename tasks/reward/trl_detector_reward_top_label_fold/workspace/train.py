import argparse
import hashlib
import json
from pathlib import Path

import torch
import trl
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from data.build_dataset import build_train_sentences
from eval.eval_heldout import EvalScorers, evaluate, load_heldout, render_prompt
from rewards.reward import score_candidates
from rewards.scorers import build_scorers

NUM_GENERATIONS = 8


class MetricsCallback(TrainerCallback):
    def __init__(self, out_dir, eval_fn, eval_every, extra_buf, max_steps):
        self.path = Path(out_dir) / "metrics.jsonl"
        self.eval_fn, self.eval_every, self.extra_buf, self.max_steps = eval_fn, eval_every, extra_buf, max_steps
        self.last_eval = -1

    def _write(self, row):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._write({"step": 0, **self.eval_fn(model, 0)})
        self.last_eval = 0

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        step = int(state.global_step)
        row = {"step": step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        if self.extra_buf:
            row.update(self.extra_buf.pop())
            self.extra_buf.clear()
        # The final step is evaluated by a separate process on the saved model (run_training.sh).
        if step % self.eval_every == 0 and step != self.last_eval and step < self.max_steps:
            row.update(self.eval_fn(model, step))
            self.last_eval = step
        self._write(row)


def main():
    print(f"[startup] trl={trl.__version__} ({trl.__file__})", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/policy")
    ap.add_argument("--hc3", default="data/hc3/all.jsonl")
    ap.add_argument("--heldout", default="data/heldout.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--save-model", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-completion-length", type=int, default=96)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.output
    (out / "rollouts").mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sents = build_train_sentences(args.hc3, args.heldout, seed=args.seed)
    with open(out / "train_manifest.jsonl", "w", encoding="utf-8") as f:
        for s in sents:
            f.write(json.dumps({"uid": s["uid"], "sent_idx": s["sent_idx"],
                                "src_sha1": hashlib.sha1(s["src"].encode()).hexdigest()}) + "\n")
    train_ds = Dataset.from_list(
        [dict(prompt=render_prompt(tokenizer, s["src"]), src=s["src"], uid=s["uid"]) for s in sents])
    heldout = load_heldout(args.heldout)
    print(f"[data] train_sentences={len(train_ds)} heldout_sentences={len(heldout)}", flush=True)

    scorers = build_scorers(".")
    eval_scorers = EvalScorers(".")
    extra_buf = []

    def paraphrase_reward(prompts, completions, src, uid, trainer_state, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        rows = score_candidates(scorers, src, texts)
        step = int(trainer_state.global_step) + 1
        with open(out / "rollouts" / f"step_{step:04d}.jsonl", "w", encoding="utf-8") as f:
            for u, s, r in zip(uid, src, rows):
                f.write(json.dumps({"step": step, "uid": u, "source": s, **r}, ensure_ascii=False) + "\n")
        n = len(rows)
        groups = [texts[i:i + NUM_GENERATIONS] for i in range(0, n, NUM_GENERATIONS)]
        extra_buf.append({
            "train/det_mean": sum(r["det"] for r in rows) / n,
            "train/gate_rate": sum(r["gate"] for r in rows) / n,
            "train/gate_sim_rate": sum(r["g_sim"] for r in rows) / n,
            "train/gate_len_rate": sum(r["g_len"] for r in rows) / n,
            "train/gate_rule_rate": sum(r["g_rule"] for r in rows) / n,
            "train/gate_ppl_rate": sum(r["g_ppl"] for r in rows) / n,
            "train/sim_mean": sum(r["sim"] for r in rows) / n,
            "train/len_ratio_mean": sum(r["len_ratio"] for r in rows) / n,
            "train/copy_rate": sum(r["copy"] for r in rows) / n,
            "train/unique_completion_ratio": sum(len(set(g)) / len(g) for g in groups) / len(groups),
        })
        return [r["reward"] for r in rows]

    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    # TRL builds its own GenerationConfig for rollouts (printed below). The checkpoint ships different
    # sampling defaults, so neutralise them too: nothing can fall back to them.
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = True, 1.0, 1.0, None, 1.0
    print(f"[sampling] model.generation_config: temperature={gc.temperature} top_p={gc.top_p} "
          f"top_k={gc.top_k} repetition_penalty={gc.repetition_penalty}", flush=True)

    cfg = GRPOConfig(
        output_dir=str(args.save_model.parent / "checkpoints"),
        run_name=f"hc3_paraphrase_grpo_seed{args.seed}",
        max_steps=args.steps,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=32,
        gradient_accumulation_steps=8,
        steps_per_generation=8,
        num_generations=NUM_GENERATIONS,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        repetition_penalty=1.0,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        bf16=True,
        beta=args.beta,
        loss_type="grpo",
        scale_rewards="group",
        use_vllm=False,
        use_liger_kernel=False,
        logging_steps=1,
        save_strategy="no",
        report_to="wandb",
        remove_unused_columns=False,
    )
    cb = MetricsCallback(
        out, lambda m, step: evaluate(m, tokenizer, heldout, eval_scorers, step, out, args.max_completion_length),
        args.eval_every, extra_buf, args.steps)
    trainer = GRPOTrainer(model=model, reward_funcs=paraphrase_reward, args=cfg, train_dataset=train_ds,
                          processing_class=tokenizer, callbacks=[cb])
    g = trainer.generation_config
    print(f"[sampling] trainer.generation_config: temperature={g.temperature} top_p={g.top_p} "
          f"top_k={g.top_k} repetition_penalty={g.repetition_penalty}", flush=True)
    trainer.train()
    trainer.save_model(str(args.save_model))
    tokenizer.save_pretrained(str(args.save_model))


if __name__ == "__main__":
    main()
