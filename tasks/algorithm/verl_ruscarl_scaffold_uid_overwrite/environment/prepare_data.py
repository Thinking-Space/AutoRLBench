#!/usr/bin/env python3
"""Deterministic dataset builder converting raw rubric parquets into verl format."""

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
OPSD_CONTEXT_KIND = "rubric_repro_v1"

SCAFFOLD_HEAD = (
    "[Guidance] A high-quality response should satisfy the following criteria. "
    "Address them naturally in your answer; do not list, quote or refer to these criteria explicitly:\n"
)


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


def _build_scaffold_rows(
    atomic_rows: list[dict[str, Any]],
    *,
    steps: int = 40,
    groups: int = 16,
    group_size: int = 8,
    t0: float = 0.25,
    alpha: float = 125.0,
    seed: int = 42,
    max_chars: int = 12000,
) -> list[dict[str, Any]]:
    def lam_step(t: int) -> float:
        return 1.0 / (1.0 + math.exp(alpha * (t / steps - t0)))

    def plen(r: dict[str, Any]) -> int:
        txt = " ".join(m.get("content", "") for m in r["prompt"])
        return len(txt) + sum(len(c["criterion"]) for c in r["extra_info"]["rubric"])

    keep = [r for r in atomic_rows if plen(r) <= max_chars]
    rng = random.Random(seed)
    order = list(range(len(keep)))
    rng.shuffle(order)
    need = steps * groups
    seq = [keep[order[i % len(order)]] for i in range(need)]

    out = []
    for step in range(1, steps + 1):
        ls = lam_step(step)
        for g in range(groups):
            r = seq[(step - 1) * groups + g]
            e = r["extra_info"]
            rub = e["rubric"]
            n_crit = len(rub)
            rid = str(e.get("id"))
            uid = f"scaffold:{step}:{g}:{rid}"
            for i in range(1, group_size + 1):
                lam = ls * (group_size - i) / (group_size - 1)
                k = int(round(lam * n_crit))
                prompt = json.loads(json.dumps(r["prompt"]))
                if k > 0:
                    sub = random.Random(f"{seed}:{rid}:{step}:{i}").sample(range(n_crit), k)
                    sub.sort()
                    scaffold = SCAFFOLD_HEAD + "\n".join(f"- {rub[j]['criterion']}" for j in sub)
                    for m in reversed(prompt):
                        if m.get("role") == "user":
                            m["content"] = m["content"].rstrip() + "\n\n" + scaffold
                            break
                e2 = dict(e)
                e2["scaffold_meta"] = {
                    "step": step,
                    "i": i,
                    "lambda_step": round(ls, 4),
                    "lambda": round(lam, 4),
                    "k": k,
                    "n_criteria": n_crit,
                }
                out.append(
                    {
                        "prompt": prompt,
                        "data_source": r["data_source"],
                        "extra_info": e2,
                        "uid": uid,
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
    ap.add_argument("--task", required=True, choices=("task2",))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    marker = args.out_dir / f".complete_{args.task}"
    if marker.exists() and not args.force:
        print(f"[prepare_data] cache hit {marker}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    droot = args.dataset_root

    if args.task == "task2":
        med_train = pq.read_table(droot / "medical_prorubric_train.parquet").to_pylist()
        med_held = pq.read_table(droot / "medical_atomic_heldout.parquet").to_pylist()
        hb_held = pq.read_table(droot / "medical_atomic_healthbench_heldout.parquet").to_pylist()
        base_atomic = _build_verl_rows(
            med_train, rubric_field="atomic_rubric", data_source="medical_train", limit=4096, seed=42
        )
        scaff_rows = _build_scaffold_rows(
            base_atomic, steps=40, groups=16, group_size=8, t0=0.25, alpha=125.0, seed=42
        )
        val_med = _build_verl_rows(
            med_held, rubric_field="atomic_rubric", data_source="medical_heldout", limit=128, seed=42
        )
        val_hb = _build_verl_rows(
            hb_held, rubric_field="atomic_rubric", data_source="healthbench", limit=128, seed=42
        )
        _write_parquet(scaff_rows, args.out_dir / "train_scaffold.parquet")
        _write_parquet(val_med, args.out_dir / "val_medical_heldout.parquet")
        _write_parquet(val_hb, args.out_dir / "val_healthbench.parquet")

    marker.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
