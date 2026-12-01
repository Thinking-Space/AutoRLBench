#!/usr/bin/env python3
"""Audit trusted local Qwen3 DCP tensors against HF, or export them for diagnostics.

Uses the installed PyTorch DCP reader and the pinned Miles Qwen converter.
Does not load common.pt, optimizer state, or change the source checkpoint.
The HF representation duplicates tied embeddings as lm_head, matching Miles.
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_converter(workspace):
    path = workspace / "miles/backends/megatron_utils/megatron_to_hf/qwen2.py"
    spec = importlib.util.spec_from_file_location("pinned_qwen_converter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.convert_qwen2_to_hf, path


def hf_tensors(name, tensor, config, convert):
    args = SimpleNamespace(
        hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
        num_query_groups=config["num_key_value_heads"], kv_channels=config["head_dim"],
    )
    if name.startswith("decoder.layers."):
        assert tensor.shape[0] == config["num_hidden_layers"]
        named = [(name.replace("decoder.layers.", f"decoder.layers.{i}.", 1), value)
                 for i, value in enumerate(tensor)]
    else:
        named = [(name, tensor)]
    for key, value in named:
        if key in ("embedding.word_embeddings.weight", "output_layer.weight"):
            value = value[:config["vocab_size"]]
        yield from convert(args, "module.module." + key, value)
    if name == "embedding.word_embeddings.weight" and config["tie_word_embeddings"]:
        yield "lm_head.weight", tensor[:config["vocab_size"]]


def audit_group(named, reference, weight_map):
    results = []
    for name, tensor in named:
        tensor = tensor.contiguous()
        row = {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
               "finite": bool(torch.isfinite(tensor).all()),
               "nonzero": int(torch.count_nonzero(tensor)),
               "sha256": hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()}
        if reference is not None:
            with safe_open(reference / weight_map[name], framework="pt", device="cpu") as reader:
                saved = reader.get_tensor(name)
                row["hf_equal"] = tensor.dtype == saved.dtype and torch.equal(tensor, saved)
                if not row["hf_equal"]:
                    row["max_abs_diff"] = float((tensor.float() - saved.float()).abs().max())
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--base-hf", type=Path, required=True)
    parser.add_argument("--reference-hf", type=Path)
    parser.add_argument("--export-hf", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    config = json.loads((args.base_hf / "config.json").read_text())
    assert config["model_type"] == "qwen3"
    convert, converter_path = load_converter(args.workspace)
    reader = dcp.FileSystemReader(args.checkpoint)
    metadata = reader.read_metadata()
    weight_map = (json.loads((args.reference_hf / "model.safetensors.index.json").read_text())["weight_map"]
                  if args.reference_hf else {})
    if args.export_hf:
        args.export_hf.mkdir(parents=True, exist_ok=False)
    results, export_map, total_size = [], {}, 0
    tensor_keys = [key for key, value in metadata.state_dict_metadata.items()
                   if isinstance(value, dcp.metadata.TensorStorageMetadata)
                   and not key.startswith("optimizer") and "_extra_state" not in key]
    assert tensor_keys and all(k.startswith(("embedding.", "decoder.", "output_layer.")) for k in tensor_keys)
    for group_id, key in enumerate(tensor_keys):
        info = metadata.state_dict_metadata[key]
        state = {key: torch.empty(info.size, dtype=info.properties.dtype)}
        dcp.load(state, storage_reader=reader)
        named = list(hf_tensors(key, state[key], config, convert))
        rows = audit_group(named, args.reference_hf, weight_map)
        results.extend(rows)
        print(json.dumps({"dcp_key": key, "hf_tensors": len(rows),
                          "all_equal": all(r["hf_equal"] for r in rows) if args.reference_hf else None,
                          "all_finite": all(r["finite"] for r in rows)}, sort_keys=True), flush=True)
        if args.export_hf:
            shard = f"model-{group_id:05d}.safetensors"
            values = {name: tensor.contiguous().clone() for name, tensor in named}
            save_file(values, args.export_hf / shard)
            export_map.update({name: shard for name in values})
            total_size += sum(v.numel() * v.element_size() for v in values.values())
            del values
        del named, state
    names = [row["name"] for row in results]
    assert len(set(names)) == len(names), "Duplicate converted tensor names"
    exact_coverage = set(names) == set(weight_map) if args.reference_hf else None
    if args.export_hf:
        for path in args.base_hf.iterdir():
            if path.is_file() and path.suffix not in (".safetensors", ".bin", ".pt", ".pth") and not path.name.endswith(".index.json"):
                shutil.copy2(path, args.export_hf / path.name)
        (args.export_hf / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": export_map}, indent=2) + "\n")
    passed = exact_coverage is not False and all(r["finite"] and r.get("hf_equal", True) for r in results)
    status = ("PASS_DCP_HF_EQUAL" if args.reference_hf else "COMPLETED_DCP_EXPORT") if passed else "FAIL"
    record = {"status": status, "scope": "saved DCP conversion/audit; not saved/live equality or functional health",
              "checkpoint": str(args.checkpoint.resolve()), "reference_hf": str(args.reference_hf) if args.reference_hf else None,
              "export_hf": str(args.export_hf) if args.export_hf else None, "torch": torch.__version__,
              "converter_sha256": sha256(converter_path), "script_sha256": sha256(Path(__file__)),
              "dcp_metadata_sha256": sha256(args.checkpoint / ".metadata"),
              "source_shards": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                                for p in sorted(args.checkpoint.glob("*.distcp"))],
              "tensor_count": len(results), "exact_hf_coverage": exact_coverage, "tensors": results}
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": record["status"], "tensor_count": len(results), "exact_hf_coverage": exact_coverage}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
