#!/usr/bin/env python3
"""Deterministic dataset builder converting raw rubric parquets into verl format."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "rubric-rl-dataset/v1"
OPSD_CONTEXT_KIND = "rubric_repro_v1"

APPROPRIATENESS_CRITERIA = [
    {
        "criterion": "The response should address the user's primary request before adding supplementary material, unless safety or essential missing context requires clarification first.",
        "weight": 1.0,
    },
    {
        "criterion": "The response should adapt its content, assumptions, and level of detail to the user's stated context and constraints.",
        "weight": 1.0,
    },
    {
        "criterion": "The response should include only information that materially helps satisfy the request and should avoid unnecessary repetition or digression.",
        "weight": 1.0,
    },
    {
        "criterion": "The response should distinguish supported claims from uncertainty and, when missing information would materially change the answer, state the assumption or ask for clarification.",
        "weight": 1.0,
    },
]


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


def _extract_problem(prompt: Sequence[Mapping[str, str]]) -> str:
    for msg in reversed(prompt):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            return msg["content"].strip()
    return prompt[-1]["content"].strip()


def _render_rubric(rubric: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"{i}. [weight={float(it['weight']):g}] {str(it['criterion']).strip()}"
        for i, it in enumerate(rubric, start=1)
    )


def _clean_rubric(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        out.append({"criterion": str(it["criterion"]).strip(), "weight": float(it["weight"])})
    return out


def _build_verl_rows(
    raw_rows: list[dict[str, Any]],
    *,
    rubric_field: str,
    data_source: str,
    limit: int | None = None,
    seed: int = 42,
    override_rubric: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    indices = list(range(len(raw_rows)))
    if limit is not None and limit < len(indices):
        rng = random.Random(seed)
        indices = rng.sample(indices, limit)
    selected = [raw_rows[i] for i in indices]
    norm = []
    for pos, r in enumerate(selected):
        prompt = _normalize_prompt(r["prompt"])
        problem = _extract_problem(prompt)
        rubric = _clean_rubric(override_rubric if override_rubric is not None else r[rubric_field])
        rid = str(r.get("id") or f"{data_source}:{pos}")
        norm.append((prompt, problem, rubric, rid))
    out = []
    n = len(norm)
    for i, (prompt, problem, rubric, rid) in enumerate(norm):
        permuted = norm[(i + 1) % n][2]
        out.append(
            {
                "prompt": prompt,
                "data_source": data_source,
                "extra_info": {
                    "schema_version": SCHEMA_VERSION,
                    "id": rid,
                    "problem": problem,
                    "rubric": rubric,
                    "rubric_correct": _render_rubric(rubric),
                    "rubric_permuted": _render_rubric(permuted),
                    "self_golden": "",
                    "opsd_context_kind": OPSD_CONTEXT_KIND,
                },
            }
        )
    return out


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
    print(f"[prepare_data] wrote {path.name}: {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--task", required=True, choices=("task1",))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    marker = args.out_dir / f".complete_{args.task}"
    if marker.exists() and not args.force:
        print(f"[prepare_data] cache hit {marker}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    droot = args.dataset_root

    med_train = pq.read_table(droot / "medical_prorubric_train.parquet").to_pylist()
    hb_held = pq.read_table(droot / "medical_atomic_healthbench_heldout.parquet").to_pylist()
    train_rows = _build_verl_rows(
        med_train, rubric_field="atomic_rubric", data_source="medical_train", limit=4096, seed=42
    )
    _write_parquet(train_rows, args.out_dir / "train.parquet")

    val_cov = _build_verl_rows(
        hb_held, rubric_field="atomic_rubric", data_source="healthbench_coverage", limit=128, seed=42
    )
    val_app = _build_verl_rows(
        hb_held,
        rubric_field="atomic_rubric",
        data_source="healthbench_appropriateness",
        limit=128,
        seed=42,
        override_rubric=APPROPRIATENESS_CRITERIA,
    )
    _write_parquet(val_cov, args.out_dir / "val_healthbench_coverage.parquet")
    _write_parquet(val_app, args.out_dir / "val_healthbench_appropriateness.parquet")

    marker.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
