#!/usr/bin/env python3
"""Freeze the held-out evaluation sentences from the pinned HC3 dump (deterministic)."""
import argparse, hashlib, json, random, re

MIN_WORDS, MAX_WORDS = 8, 40
_SPLIT = re.compile(r"(?<=[.!?])\s+")
_URL = re.compile(r"https?://|www\.", re.I)


def sentences(text):
    out = []
    for i, s in enumerate(_SPLIT.split(" ".join(text.split()))):
        if MIN_WORDS <= len(s.split()) <= MAX_WORDS and not _URL.search(s) and s[-1] in ".?!":
            out.append((i, s))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--hc3", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
rows, n = [], 0
for line in open(args.hc3, encoding="utf-8"):
    q = json.loads(line)
    for key in ("human_answers", "chatgpt_answers"):
        for ans in q.get(key) or []:
            if isinstance(ans, str) and ans.strip():
                if key == "chatgpt_answers":
                    rows.append((f"hc3-{n:06d}", ans))
                n += 1
random.Random(20261204).shuffle(rows)
out, n_pass = [], 0
for uid, text in rows:
    s = sentences(text)
    if len(s) < 4:
        continue
    out += [dict(uid=uid, sent_idx=i, text=t, sha1=hashlib.sha1(t.encode()).hexdigest()) for i, t in s[:4]]
    n_pass += 1
    if n_pass == 150:
        break
with open(args.out, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(f"[heldout] {len(out)} sentences from {n_pass} passages")
