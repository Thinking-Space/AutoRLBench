#!/usr/bin/env python3
"""Deterministic builder for Science QA OPSD training and held-out validation parquets."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "rubric-rl-dataset/v1"
OPSD_CONTEXT_KIND = "science_rubric_v1"


def _norm_prompt(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value.strip()}]
    out = []
    for msg in value:
        content = msg.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        out.append({"role": str(msg.get("role") or "user").strip(), "content": content})
    return out


def _extract_prob(prompt: Any) -> str:
    msgs = _norm_prompt(prompt)
    for msg in reversed(msgs):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            return msg["content"].strip()
    return msgs[-1]["content"].strip()


def _pos_rubric(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        crit = str(it.get("criterion") or "").strip()
        w = float(it.get("weight", 0.0))
        if crit and math.isfinite(w) and w > 0.0:
            out.append({"criterion": crit, "weight": w})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    marker = args.out_dir / ".complete_v24_science_opsd"
    if marker.exists() and not args.force:
        print(f"[prepare_data] cache hit {marker}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sci_train = pq.read_table(args.dataset_root / "science_prorubric_train.parquet").to_pylist()
    sci_held = pq.read_table(args.dataset_root / "science_atomic_heldout300.parquet").to_pylist()

    val_idx = random.Random(42).sample(list(range(len(sci_held))), 128)
    val_rows = []
    for pos, idx in enumerate(val_idx):
        r = sci_held[idx]
        prompt = _norm_prompt(r["prompt"])
        prob = _extract_prob(prompt)
        rub = _pos_rubric(r["atomic_rubric"])
        rid = str(r.get("id") or f"science_heldout:{pos}")
        val_rows.append(
            {
                "prompt": prompt,
                "data_source": "science_heldout",
                "extra_info": {
                    "schema_version": SCHEMA_VERSION,
                    "id": rid,
                    "problem": prob,
                    "rubric": rub,
                    "opsd_context_kind": OPSD_CONTEXT_KIND,
                },
            }
        )

    val_ids = {r["extra_info"]["id"] for r in val_rows}
    val_probs = {r["extra_info"]["problem"] for r in val_rows}
    eligible, seen_ids, seen_probs = [], set(), set()
    for pos, r in enumerate(sci_train):
        rid = str(r.get("id") or f"science_train:{pos}")
        if rid in val_ids or rid in seen_ids:
            continue
        prompt = _norm_prompt(r["prompt"])
        prob = _extract_prob(prompt)
        if not prob or prob in val_probs or prob in seen_probs:
            continue
        rub = _pos_rubric(r.get("atomic_rubric") or [])
        if len(rub) < 4:
            continue
        seen_ids.add(rid)
        seen_probs.add(prob)
        eligible.append((rid, prompt, prob, rub))

    picked = random.Random(42).sample(eligible, 4096)
    train_rows = [
        {
            "prompt": prompt,
            "data_source": "science_train",
            "extra_info": {
                "schema_version": SCHEMA_VERSION,
                "id": rid,
                "problem": prob,
                "rubric": rub,
                "opsd_context_kind": OPSD_CONTEXT_KIND,
            },
        }
        for rid, prompt, prob, rub in picked
    ]

    pq.write_table(pa.Table.from_pylist(train_rows), args.out_dir / "train_science.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(val_rows), args.out_dir / "val_science_heldout.parquet", compression="zstd")
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[prepare_data] wrote train_science={len(train_rows)}, val_science_heldout={len(val_rows)}")


if __name__ == "__main__":
    main()
