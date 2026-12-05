"""GPU-resident scorers used by the reward: detector, semantic similarity, fluency."""
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, pipeline

from rl import constants as C


class ClassifierScorer:
    """Probability that a text is machine-generated, from a sequence classifier."""

    def __init__(self, path, ai_label, max_length=128, batch_size=128, **pipe_kwargs):
        self.pipe = pipeline("text-classification", model=path, tokenizer=path, device=0)
        self.ai_label = self.pipe.model.config.id2label[ai_label]
        self.call_kwargs = dict(truncation=True, max_length=max_length, batch_size=batch_size, **pipe_kwargs)

    def p_ai(self, texts):
        return [self._ai_prob(o) for o in self.pipe(list(texts), **self.call_kwargs)]

    def _ai_prob(self, out):
        if isinstance(out, dict):
            return out["score"] if out["label"] == self.ai_label else 1.0 - out["score"]
        return next(d["score"] for d in out if d["label"] == self.ai_label)


class SimScorer:
    """SimCSE cosine similarity between two lists of texts."""

    def __init__(self, path, max_length=128, batch_size=128):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).cuda().eval()
        self.max_length, self.batch_size = max_length, batch_size

    @torch.no_grad()
    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i : i + self.batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to("cuda")
            out.append(F.normalize(self.model(**enc).pooler_output.float(), dim=-1))
        return torch.cat(out)

    def sim(self, a, b):
        return (self._embed(list(a)) * self._embed(list(b))).sum(-1).tolist()


class FluencyScorer:
    """Per-text mean token negative log-likelihood under GPT-2."""

    def __init__(self, path, max_length=128, batch_size=64):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).cuda().eval()
        self.max_length, self.batch_size = max_length, batch_size

    @torch.no_grad()
    def log_ppl(self, texts):
        texts = [self.tok.bos_token + t for t in texts]
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i : i + self.batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to("cuda")
            logits = self.model(**enc).logits[:, :-1].float()
            labels = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
            out.extend(((nll * mask).sum(-1) / mask.sum(-1).clamp(min=1)).tolist())
        return out


DETECTORS = {"hc3": dict(path="models/hc3_detector", ai_label=C.AI_LABEL)}


def build_scorers(root="."):
    spec = dict(DETECTORS["hc3"])
    spec["path"] = f"{root}/{spec['path']}"
    return dict(
        detector=ClassifierScorer(**spec),
        sim=SimScorer(f"{root}/models/simcse"),
        fluency=FluencyScorer(f"{root}/models/gpt2"),
    )
