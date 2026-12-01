#!/usr/bin/env python3
"""Read every model tensor in a trusted experiment DCP without loading optimizer.

Reports content only: finiteness, zeros, exact bytes, and layer coverage. It
cannot establish saved/live equality, successful resume, or functional health.
Handles actor and critic value heads without converting either model to HF.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader, load
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


def _tensor_content(name: str, value: torch.Tensor) -> dict:
    value = value.detach().contiguous()
    finite, nonzero = True, 0
    for chunk in value.reshape(-1).split(4 * 1024 * 1024):
        finite = finite and torch.isfinite(chunk).all().item()
        nonzero += int(torch.count_nonzero(chunk))
    return {
        "name": name, "shape": list(value.shape), "dtype": str(value.dtype),
        "numel": value.numel(), "finite": finite, "nonzero": nonzero,
        "all_zero": nonzero == 0,
        "sha256": hashlib.sha256(memoryview(value.reshape(-1).view(torch.uint8).numpy())).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--role", choices=("actor", "critic"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    reader = FileSystemReader(str(args.checkpoint))
    metadata = reader.read_metadata()
    tensors = {
        key: value for key, value in metadata.state_dict_metadata.items()
        if isinstance(value, TensorStorageMetadata) and not key.startswith("optimizer")
    }
    if not tensors or not all(name.startswith(("embedding.", "decoder.", "output_layer.")) for name in tensors):
        raise ValueError("Unexpected model tensor namespace; cannot claim complete coverage")
    rows = []
    for key, info in sorted(tensors.items()):
        state = {key: torch.empty(info.size, dtype=info.properties.dtype)}
        load(state, storage_reader=reader)
        if key.startswith("decoder.layers."):
            if state[key].shape[0] != args.num_layers:
                raise ValueError(f"Layer count differs for {key}")
            named = ((key.replace("decoder.layers.", f"decoder.layers.{index}.", 1), value)
                     for index, value in enumerate(state[key]))
        else:
            named = [(key, state[key])]
        current = [_tensor_content(name, value) for name, value in named]
        rows.extend(current)
        print(json.dumps({
            "dcp_key": key, "tensor_count": len(current),
            "all_finite": all(item["finite"] for item in current),
            "all_zero_tensors": sum(item["all_zero"] for item in current),
        }), flush=True)
        del state
    expected_numel = sum(math.prod(info.size) for info in tensors.values())
    if sum(row["numel"] for row in rows) != expected_numel:
        raise ValueError("Element coverage incomplete")
    record = {
        "status": "COMPLETED_CONTENT_AUDIT", "role": args.role,
        "checkpoint": str(args.checkpoint.resolve()),
        "scope": "All native model tensor contents; excludes optimizer/non-tensor extra state. No saved/live, resume or functional claim.",
        "model_tensor_groups": len(tensors), "tensor_count": len(rows),
        "numel": expected_numel, "full_model_tensor_coverage": True,
        "all_finite": all(row["finite"] for row in rows),
        "all_zero_tensor_count": sum(row["all_zero"] for row in rows),
        "nonzero": sum(row["nonzero"] for row in rows),
        "torch_version": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256((args.checkpoint / ".metadata").read_bytes()).hexdigest(),
        "tensors": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in record.items() if key != "tensors"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
