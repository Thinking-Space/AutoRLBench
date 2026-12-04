#!/usr/bin/env python3
"""Rebuild a majority-vote record file for Qwen2.5-Math-1.5B from the datasets released in
ruixin31/Spurious_Rewards (commit 33b9f85).

The upstream repository does not ship the per-problem vote records that
`scripts/majority_voting_labeling.py` writes, only the datasets derived from them:

  DeepScaleR/train.json                                   reference answers
  DeepScaleR_mv_labeled_qwen2.5_math_1.5b/{test,train}    answer = majority-vote answer
  DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect/...   the rows whose majority answer was graded wrong

Every released row therefore still determines the aggregate columns of its vote record:

  id, prompt       as released
  answer           the reference answer of that prompt in DeepScaleR/train.json
  majority_pred    the released majority-vote answer
  majority_correct 0.0 if the row is part of the released "_incorrect" set, else 1.0

Rows whose prompt occurs in DeepScaleR/train.json with more than one distinct reference answer are
dropped, because the reference answer the vote was graded against cannot be recovered for them.

The released files list the problems in five blocks, one per DeepScaleR difficulty level
(levels 5, 1, 3, 2, 4, about 7,960 rows each); --start/--rows pick the slice to cover.

usage: build_vote_file.py <upstream code/data dir> <out.jsonl> [--start I] [--rows N] [--report report.json]
"""
import argparse
import collections
import hashlib
import json
import os


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0, help="index of the first released row to cover")
    ap.add_argument("--rows", type=int, default=2000, help="number of released rows to cover")
    ap.add_argument("--model_id", default="qwen2.5_math_1.5b")
    ap.add_argument("--report")
    args = ap.parse_args()

    d = args.data_dir
    gold_rows = load(os.path.join(d, "DeepScaleR", "train.json"))
    mv_dir = os.path.join(d, f"DeepScaleR_mv_labeled_{args.model_id}")
    inc_dir = mv_dir + "_incorrect"
    # relabel_data() writes the first 100 rows to test.json and the rest to train.json
    mv = load(os.path.join(mv_dir, "test.json")) + load(os.path.join(mv_dir, "train.json"))
    inc = load(os.path.join(inc_dir, "test.json")) + load(os.path.join(inc_dir, "train.json"))

    gold = collections.defaultdict(set)
    for r in gold_rows:
        gold[r["prompt"]].add(r["answer"])

    # the "_incorrect" set is an ordered subsequence of the full set; walk both in order
    j = 0
    records = []
    dropped_ambiguous = 0
    covered = mv[args.start: args.start + args.rows]
    for i, r in enumerate(mv):
        is_incorrect = j < len(inc) and (r["id"], r["prompt"], r["answer"]) == (
            inc[j]["id"], inc[j]["prompt"], inc[j]["answer"])
        if is_incorrect:
            j += 1
        if i < args.start or i >= args.start + args.rows:
            continue
        golds = gold.get(r["prompt"], set())
        if len(golds) != 1:
            dropped_ambiguous += 1
            continue
        records.append({
            "id": r["id"],
            "prompt": r["prompt"],
            "answer": next(iter(golds)),
            "majority_pred": r["answer"],
            "majority_correct": 0.0 if is_incorrect else 1.0,
        })
    assert j == len(inc), "the released incorrect set is not an ordered subsequence of the full set"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(args.out, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    report = {
        "model_id": args.model_id,
        "released_row_start": args.start,
        "released_rows_covered": len(covered),
        "dropped_ambiguous_reference": dropped_ambiguous,
        "records": len(records),
        "majority_incorrect": sum(1 for r in records if not r["majority_correct"]),
        "majority_correct": sum(1 for r in records if r["majority_correct"]),
        "sha256": digest,
        "bytes": os.path.getsize(args.out),
    }
    print(json.dumps(report, indent=1))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
