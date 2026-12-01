"""Generate auditable neutral state tasks; no external samples are consumed.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from neutral_tools import canonical_json


SYSTEM_PROMPT = """You operate a numeric record store with lookup and update tools.
Use exactly one tool call per assistant turn. First call lookup for the requested record.
Then calculate its new value and call update. Finally report the result as
<final>{\"item\":\"record_name\",\"value\":123}</final> with the actual name and value.
Use the available function schemas. Keep calls and the final report concise. Do not guess the initial value.
Example lookup call: <tool_call>{\"name\":\"lookup\",\"arguments\":{\"item\":\"record_cedar\"}}</tool_call>
Example update call: <tool_call>{\"name\":\"update\",\"arguments\":{\"item\":\"record_cedar\",\"value\":42}}</tool_call>
"""


def make_rows(split: str, count: int, seed: int, offset: int) -> list[dict]:
    rng = random.Random(seed + offset)
    rows = []
    names = ("record_cedar", "record_maple", "record_birch", "record_oak")
    for index in range(count):
        sample_id = f"numeric-{offset + index:05d}"
        target_item = rng.choice(names)
        initial = {name: rng.randint(20, 400) for name in names}
        delta = rng.choice([value for value in range(-25, 26) if value])
        multiplier = rng.choice((1, 2, 3))
        case_kind = "session_full" if index % 16 == 0 else "turn2_zero_weight" if index % 16 == 1 else "partial_support"
        scenario = {"initial_state": initial, "target_item": target_item, "delta": delta, "multiplier": multiplier}
        expected = (initial[target_item] + delta) * multiplier
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Request {sample_id}: query {target_item}, first add {delta} to its current value "
                f"and then multiply the result by {multiplier}. Write the new integer value, "
                f"and report it in the required final format."
            )},
        ]
        rows.append({
            "data_source": "neutral_state_v1",
            "agent_name": "neutral_tool",
            "prompt": prompt,
            "ability": "tool",
            "reward_model": {"style": "rule", "ground_truth": canonical_json({"item": target_item, "value": expected})},
            "extra_info": {"split": split, "index": offset + index, "sample_id": sample_id,
                           "case_kind": case_kind, "scenario": scenario},
        })
    return rows


def file_record(path: Path) -> dict:
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def generate(out: Path, seed: int = 1729) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset directory: {out}")
    splits = {"train": make_rows("train", 128, seed, 0),
              "heldout": make_rows("heldout", 32, seed, 1000),
              "debug": make_rows("debug", 16, seed, 2000)}
    ids = [row["extra_info"]["sample_id"] for rows in splits.values() for row in rows]
    prompts = [canonical_json(row["prompt"]) for rows in splits.values() for row in rows]
    if len(ids) != len(set(ids)) or len(prompts) != len(set(prompts)):
        raise ValueError("Duplicate sample IDs or exact prompts across splits")
    out.mkdir(parents=True)
    files = {}
    for split, rows in splits.items():
        jsonl = out / f"{split}.jsonl"
        jsonl.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")
        parquet = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), parquet, compression="NONE")
        files[jsonl.name] = file_record(jsonl)
        files[parquet.name] = file_record(parquet)
    manifest = {
        "dataset_id": "neutral_state_v1",
        "schema_version": 1,
        "source": "deterministic original generator; no copied or downloaded samples",
        "seed": seed,
        "split_counts": {split: len(rows) for split, rows in splits.items()},
        "offsets": {"train": 0, "heldout": 1000, "debug": 2000},
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tool_semantics_sha256": hashlib.sha256(Path(__file__).with_name("neutral_tools.py").read_bytes()).hexdigest(),
        "pyarrow_version": pa.__version__,
        "files": files,
        "credit_schedule": {"turn_1": "valid with nonzero weight", "turn_2": "valid, except zero-weight control",
                            "turn_3_report": "unavailable", "session": "valid only for predefined session_full cases"},
        "efficiency_token_cost": 0.002,
        "limitations": "Generated data and metadata are ready; model-generated trajectories and training are not yet validated.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    print(json.dumps(generate(args.out, args.seed), indent=2, sort_keys=True))
