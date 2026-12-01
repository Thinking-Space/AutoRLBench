#!/usr/bin/env python3
"""Compare all saved Qwen3 parameters to the pinned initial HF model on CPU."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-hf", type=Path, required=True)
    parser.add_argument("--saved-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    config = json.loads((args.base_hf / "config.json").read_text())
    index = json.loads((args.base_hf / "model.safetensors.index.json").read_text())
    mapping = dict(index["weight_map"])
    tied_output = config["tie_word_embeddings"] and "lm_head.weight" not in mapping
    if tied_output:
        mapping["lm_head.weight"] = mapping["model.embed_tokens.weight"]
    saved = json.loads(args.saved_audit.read_text())
    tensors = {row["name"]: row for row in saved["tensors"]}
    assert tensors.keys() == mapping.keys(), "Initial/saved tensor names differ"
    by_shard = defaultdict(list)
    for key, shard in mapping.items():
        by_shard[shard].append(key)
    results = []
    for shard, names in by_shard.items():
        with safe_open(args.base_hf / shard, framework="pt", device="cpu") as stream:
            for name in sorted(names):
                initial_name = "model.embed_tokens.weight" if tied_output and name == "lm_head.weight" else name
                tensor = stream.get_tensor(initial_name).contiguous()
                expected = tensors[name]
                assert list(tensor.shape) == expected["shape"] and str(tensor.dtype) == expected["dtype"]
                digest = hashlib.sha256(memoryview(tensor.reshape(-1).view(torch.uint8).numpy())).hexdigest()
                results.append({"name": name, "initial_sha256": digest,
                                "saved_sha256": expected["sha256"], "changed": digest != expected["sha256"]})
    record = {
        "scope": "All actor model tensors versus initial checkpoint; changes alone do not establish learning gains",
        "initial_hf": str(args.base_hf.resolve()), "saved_audit": str(args.saved_audit.resolve()),
        "saved_audit_sha256": hashlib.sha256(args.saved_audit.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tensor_count": len(results), "changed_tensors": sum(row["changed"] for row in results),
        "tied_output_duplicates_embedding": tied_output, "parameters": results,
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key != "parameters"}, indent=2))


if __name__ == "__main__":
    main()
