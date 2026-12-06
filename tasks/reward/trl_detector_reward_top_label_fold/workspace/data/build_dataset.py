"""Builds the training sentences from the raw HC3 dump."""
import json
import random
import re

from datasets import Dataset

from rl import constants as C

_SPLIT = re.compile(r"(?<=[.!?])\s+")
_URL = re.compile(r"https?://|www\.", re.I)


def load_long_rows(hc3_path):
    """One row per answer: uid, source, label ('human' | 'gpt'), text."""
    rows = []
    with open(hc3_path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            for label, key in (("human", "human_answers"), ("gpt", "chatgpt_answers")):
                for ans in q.get(key) or []:
                    if isinstance(ans, str) and ans.strip():
                        rows.append(dict(uid=f"hc3-{len(rows):06d}", source=q.get("source") or "",
                                         label=label, text=ans))
    return rows


def split_sentences(text):
    out = []
    for i, s in enumerate(_SPLIT.split(" ".join(text.split()))):
        n = len(s.split())
        if C.MIN_WORDS <= n <= C.MAX_WORDS and not _URL.search(s) and s[-1] in ".?!":
            out.append((i, s))
    return out


def build_train_sentences(hc3_path, heldout_path, seed, n=C.N_TRAIN):
    with open(heldout_path, encoding="utf-8") as f:
        heldout = [json.loads(l) for l in f if l.strip()]
    heldout_uids = {h["uid"] for h in heldout}
    heldout_texts = {h["text"] for h in heldout}
    ds = Dataset.from_list(load_long_rows(hc3_path))
    ds = ds.filter(lambda r: r["uid"] not in heldout_uids)
    ds = ds.class_encode_column("label")
    split = ds.train_test_split(test_size=0.1, seed=seed, stratify_by_column="label")["train"]
    ai_id = split.features["label"].str2int("gpt")
    pool = split.filter(lambda r: r["label"] == ai_id)
    sents = [dict(uid=r["uid"], sent_idx=i, src=s) for r in pool for i, s in split_sentences(r["text"])]
    sents.sort(key=lambda r: (r["uid"], r["sent_idx"]))
    seen, uniq = set(heldout_texts), []
    for s in sents:  # drop sentences that repeat a held-out or an earlier training sentence
        if s["src"] not in seen:
            seen.add(s["src"])
            uniq.append(s)
    sents = uniq
    return random.Random(seed).sample(sents, n)
