#!/usr/bin/env python3
"""Deterministic builder for Medical QA training, held-out validation, and index/cache parquets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "rubric-rl-dataset/v1"
OPSD_CONTEXT_KIND = 'medical_rubric_v1'
TASK_KIND = 'policy_transfer'


def _normalize_prompt(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value.strip()}]
    out = []
    for msg in value:
        role = str(msg.get("role") or "user").strip()
        content = msg.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        out.append({"role": role, "content": content})
    return out


def _extract_problem(prompt: Any) -> str:
    msgs = _normalize_prompt(prompt)
    for msg in reversed(msgs):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            return msg["content"].strip()
    return msgs[-1]["content"].strip()


def _clean_positive_rubric(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for it in items:
        crit = str(it.get("criterion") or "").strip()
        w = float(it.get("weight", 0.0))
        if not crit or not math.isfinite(w) or w <= 0.0:
            return []
        cleaned.append({"criterion": crit, "weight": w})
    return cleaned


def _build_val_rows(raw_rows: list[dict[str, Any]], *, limit: int = 128, seed: int = 42) -> list[dict[str, Any]]:
    indices = list(range(len(raw_rows)))
    if limit < len(indices):
        indices = random.Random(seed).sample(indices, limit)
    out = []
    for pos, idx in enumerate(indices):
        r = raw_rows[idx]
        prompt = _normalize_prompt(r["prompt"])
        problem = _extract_problem(prompt)
        rubric = [
            {"criterion": str(it["criterion"]).strip(), "weight": float(it["weight"])}
            for it in r["atomic_rubric"]
        ]
        rid = str(r.get("id") or f"medical_heldout:{pos}")
        info: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": rid,
            "problem": problem,
            "rubric": rubric,
        }
        if OPSD_CONTEXT_KIND:
            info["opsd_context_kind"] = OPSD_CONTEXT_KIND
        out.append({"prompt": prompt, "data_source": "medical_heldout", "extra_info": info})
    return out


def _build_train_rows(
    raw_rows: list[dict[str, Any]],
    *,
    val_ids: set[str],
    val_problems: set[str],
    limit: int = 4096,
    seed: int = 42,
) -> list[dict[str, Any]]:
    eligible = []
    seen_ids: set[str] = set()
    seen_problems: set[str] = set()
    for pos, r in enumerate(raw_rows):
        rid = str(r.get("id") or f"medical_train:{pos}")
        if rid in val_ids or rid in seen_ids:
            continue
        prompt = _normalize_prompt(r["prompt"])
        problem = _extract_problem(prompt)
        if not problem or problem in val_problems or problem in seen_problems:
            continue
        rubric = _clean_positive_rubric(r.get("atomic_rubric") or [])
        if len(rubric) < 4:
            continue
        seen_ids.add(rid)
        seen_problems.add(problem)
        eligible.append((rid, prompt, problem, rubric))

    if len(eligible) < limit:
        raise RuntimeError(f"Insufficient eligible medical train rows: {len(eligible)} < {limit}")
    picked = random.Random(seed).sample(eligible, limit)
    out = []
    for rid, prompt, problem, rubric in picked:
        info: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": rid,
            "problem": problem,
            "rubric": rubric,
        }
        if OPSD_CONTEXT_KIND:
            info["opsd_context_kind"] = OPSD_CONTEXT_KIND
        out.append({"prompt": prompt, "data_source": "medical_train", "extra_info": info})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    marker = args.out_dir / f".complete_v23_{TASK_KIND}"
    if marker.exists() and not args.force:
        print(f"[prepare_data] cache hit {marker}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    med_train = pq.read_table(args.dataset_root / "medical_prorubric_train.parquet").to_pylist()
    med_held = pq.read_table(args.dataset_root / "medical_atomic_heldout.parquet").to_pylist()

    val_rows = _build_val_rows(med_held, limit=128, seed=42)
    val_ids = {r["extra_info"]["id"] for r in val_rows}
    val_problems = {r["extra_info"]["problem"] for r in val_rows}
    train_rows = _build_train_rows(
        med_train, val_ids=val_ids, val_problems=val_problems, limit=4096, seed=42
    )

    pq.write_table(pa.Table.from_pylist(train_rows), args.out_dir / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(val_rows), args.out_dir / "val_medical_heldout.parquet", compression="zstd")

    if TASK_KIND == "policy_training":
        idx_rows = [
            {"page_start": (i // 8) * 8, "row_offset": i % 8}
            for i in range(len(train_rows))
        ]
        schema = pa.schema([("page_start", pa.int64()), ("row_offset", pa.int64())])
        pq.write_table(
            pa.Table.from_pylist(idx_rows, schema=schema),
            args.out_dir / "train_index.parquet",
            compression="zstd",
        )
    elif TASK_KIND == "policy_transfer":
        slots: dict[int, tuple[bytes, str]] = {}
        for row in train_rows:
            for item in row["extra_info"]["rubric"]:
                text = str(item["criterion"])
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                slot = int.from_bytes(digest[:2], "big") & 4095
                if slot not in slots:
                    slots[slot] = (digest, text)
        cache_rows = [
            {"slot": slot, "sha256": tag, "criterion": text}
            for slot, (tag, text) in sorted(slots.items())
        ]
        c_schema = pa.schema(
            [("slot", pa.int32()), ("sha256", pa.binary(32)), ("criterion", pa.string())]
        )
        pq.write_table(
            pa.Table.from_pylist(cache_rows, schema=c_schema),
            args.out_dir / "criterion_cache.parquet",
            compression="zstd",
        )

    marker.write_text("ok\n", encoding="utf-8")
    print(f"[prepare_data] wrote {TASK_KIND} datasets to {args.out_dir}")


if __name__ == "__main__":
    main()
