#!/usr/bin/env python3
"""Audit completed training artifacts on CPU, without starting Ray or training.

Reads trusted experiment artifacts with the recorded Python/Torch interpreter.
Native metadata and optimizer state use pickle. This audit checks model tensors
and optimizer counters; it does not restore a complete Megatron trainer.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import traceback


EXPECTED = {
    "actor": {"directory": "checkpoints", "iterations": [1, 2], "optimizer_steps": 4},
    "critic": {"directory": "checkpoints_critic", "iterations": [0, 1, 2], "optimizer_steps": 6},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(report: dict, name: str, passed: bool, **details) -> None:
    report["checks"].append({"name": name, "passed": bool(passed), **details})


def finite_json(value):
    """Use valid JSON even when an observed tensor contains NaN or infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def inspect_checkpoint(report: dict, path: Path, *, torch, FileSystemReader) -> dict:
    reader = FileSystemReader(str(path))
    metadata = reader.read_metadata()
    check(report, f"{path.parent.name}/{path.name}: metadata readable", True)
    invalid = []
    files = {}
    for index, storage in metadata.storage_data.items():
        relative = Path(storage.relative_path)
        target = (path / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(path.resolve()):
            invalid.append({"index": str(index), "reason": "storage path escapes checkpoint"})
            continue
        size = target.stat().st_size if target.is_file() else None
        files[str(relative)] = size
        if (size is None or storage.offset < 0 or storage.length <= 0
                or storage.offset + storage.length > size):
            invalid.append({"index": str(index), "file": str(relative),
                            "offset": storage.offset, "length": storage.length, "size": size})
    check(report, f"{path.parent.name}/{path.name}: storage references in file bounds",
          bool(metadata.storage_data) and not invalid, invalid_references=invalid)
    sidecar = json.loads((path / "metadata.json").read_text())
    check(report, f"{path.parent.name}/{path.name}: torch_dist format",
          sidecar.get("sharded_backend") == "torch_dist", metadata=sidecar)
    return {
        "path": str(path), "metadata_sha256": sha256(path / ".metadata"),
        "metadata_entries": len(metadata.state_dict_metadata),
        "storage_references": len(metadata.storage_data), "referenced_file_sizes": files,
    }


def inspect_final(report: dict, path: Path, role: str, expected_steps: int,
                  *, torch, FileSystemReader, load, TensorStorageMetadata) -> dict:
    reader = FileSystemReader(str(path))
    metadata = reader.read_metadata()
    optimizer_keys = sorted(key for key in metadata.state_dict_metadata
                            if key.startswith("optimizer.") and ".optimizer/shard_" in key)
    check(report, f"{role}: optimizer state objects present", bool(optimizer_keys), keys=optimizer_keys)
    state = {key: None for key in optimizer_keys}
    candidates = (
        "decoder.final_layernorm.weight",
        "decoder.layers.self_attention.q_layernorm.weight",
        "decoder.layers.self_attention.k_layernorm.weight",
        "output_layer.weight", "output_layer.bias",
    )
    selected = []
    skipped = []
    for key in candidates:
        meta = metadata.state_dict_metadata.get(key)
        if not isinstance(meta, TensorStorageMetadata):
            continue
        if math.prod(meta.size) > 1_000_000:
            skipped.append({"key": key, "reason": "larger than CPU sample limit", "shape": list(meta.size)})
            continue
        state[key] = torch.empty(meta.size, dtype=meta.properties.dtype, device="cpu")
        selected.append(key)
    check(report, f"{role}: small model tensors available", bool(selected), keys=selected)
    # Partial single-process load: no process group and no GPU initialization.
    load(state, storage_reader=reader, no_dist=True)
    optimizer_groups = []
    for key in optimizer_keys:
        objects = state[key] if isinstance(state[key], list) else [state[key]]
        key_groups = []
        for obj_index, obj in enumerate(objects):
            for group_index, group in enumerate(obj.get("param_groups", [])):
                step = group.get("step")
                if isinstance(step, torch.Tensor):
                    step = step.item()
                key_groups.append({"key": key, "object_index": obj_index,
                                   "group_index": group_index, "step": finite_json(step),
                                   "lr": finite_json(group.get("lr"))})
        check(report, f"{role}: {key} optimizer steps",
              bool(key_groups) and all(group["step"] == expected_steps for group in key_groups),
              expected=expected_steps, observed=key_groups)
        optimizer_groups.extend(key_groups)
    samples = []
    for key in selected:
        tensor = state[key]
        nonzero = torch.count_nonzero(tensor).item()
        samples.append({
            "key": key, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "numel": tensor.numel(), "nonzero": nonzero, "all_zero": nonzero == 0,
            "all_finite": bool(torch.isfinite(tensor).all().item()),
            "l2_norm": finite_json(tensor.double().norm().item()),
            "abs_max": finite_json(tensor.double().abs().max().item()),
        })
    return {"optimizer_param_groups": optimizer_groups, "tensor_observations": samples,
            "skipped_sample_tensors": skipped,
            "tensor_observation_affects_basic_completion_status": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing audit: {output}; use --output for a new result")
    inherited_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    report = {
        "schema": "miles-platform-basic-completion-audit-v1", "run": str(run),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()), "script_sha256": sha256(Path(__file__)),
        "argv": sys.argv, "checks": [], "checkpoint_roles": {},
        "reader": {"python_executable": sys.executable, "python_version": sys.version,
                   "hostname": socket.gethostname(), "cuda_visible_devices": "",
                   "inherited_cuda_visible_devices": inherited_visible_devices,
                   "kind": "CPU artifact reader in the recorded interpreter; does not restore a Megatron trainer"},
        "scope": {
            "official_image_loader_acceptance": "DCP tensor reading uses the recorded torch runtime; full Megatron resume not performed",
            "resume_or_fresh_load_inference": "not performed",
            "saved_versus_live_parameter_comparison": "not performed",
            "whole_checkpoint_tensor_read_or_content_hash": "not performed",
            "basic_completion": "wrapper exit status, checkpoint inventory, storage bounds, saved optimizer counters",
            "tensor_samples": "observations only; tensor values do not determine basic completion",
        },
    }
    try:
        finished_path = run / "runtime_finished.json"
        if not finished_path.is_file():
            check(report, "training wrapper finalized", False, reason="runtime_finished.json is absent")
        else:
            finished = json.loads(finished_path.read_text())
            report["runtime_finished"] = finished
            report["runtime_finished_sha256"] = sha256(finished_path)
            check(report, "training wrapper completed successfully",
                  finished.get("exit_status") == 0 and finished.get("status") == "recipe_returned",
                  exit_status=finished.get("exit_status"), status=finished.get("status"))
            import torch
            from torch.distributed.checkpoint import FileSystemReader, load
            from torch.distributed.checkpoint.metadata import TensorStorageMetadata

            report["reader"].update({"torch_version": torch.__version__, "torch_path": torch.__file__,
                                     "torch_build_cuda": torch.version.cuda,
                                     "cuda_initialized_before": torch.cuda.is_initialized()})
            torch.set_num_threads(2)
            for role, expected in EXPECTED.items():
                root = run / expected["directory"]
                role_report = {"root": str(root), "checkpoints": []}
                report["checkpoint_roles"][role] = role_report
                try:
                    tracker = (root / "latest_checkpointed_iteration.txt").read_text().strip()
                    check(report, f"{role}: final tracker", tracker == "2", expected="2", observed=tracker)
                    actual = sorted(path.name for path in root.glob("iter_*") if path.is_dir())
                    wanted = [f"iter_{iteration:07d}" for iteration in expected["iterations"]]
                    check(report, f"{role}: checkpoint inventory", actual == wanted,
                          expected=wanted, observed=actual)
                    for name in wanted:
                        role_report["checkpoints"].append(inspect_checkpoint(
                            report, root / name, torch=torch, FileSystemReader=FileSystemReader))
                    role_report["final"] = inspect_final(
                        report, root / "iter_0000002", role, expected["optimizer_steps"],
                        torch=torch, FileSystemReader=FileSystemReader,
                        load=load, TensorStorageMetadata=TensorStorageMetadata)
                except Exception:
                    check(report, f"{role}: artifact inspection completed", False, error=traceback.format_exc())
            report["reader"]["cuda_initialized_after"] = torch.cuda.is_initialized()
            check(report, "reader never initialized CUDA", not torch.cuda.is_initialized())
    except Exception:
        check(report, "audit execution completed", False, error=traceback.format_exc())
    passed = bool(report["checks"]) and all(item["passed"] for item in report["checks"])
    report["status"] = "PASS_BASIC_COMPLETION" if passed else "INCOMPLETE_OR_FAILED_CHECK"
    report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "audit": str(output),
                      "failed_checks": [row["name"] for row in report["checks"] if not row["passed"]]}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
