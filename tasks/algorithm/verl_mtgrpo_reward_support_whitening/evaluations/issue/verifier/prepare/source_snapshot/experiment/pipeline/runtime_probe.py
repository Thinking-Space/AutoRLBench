"""Check the existing image and read-only model before any GPU training.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

COMPILED = {"torch": "2.8.0", "vllm": "0.11.0", "flash-attn": "2.8.3"}
REQUIRED = ("ray", "tensordict", "transformers", "hydra-core", "numpy", "pyarrow", "pandas",
            "datasets", "accelerate", "peft", "torchdata", "codetiming", "dill", "wandb",
            "packaging", "pydantic", "regex")
IMAGE_PYTHON_BASELINES = {"ray": "2.56.0", "transformers": "4.57.6", "tensordict": "0.10.0"}
MODEL_FILES = {"LICENSE", "README.md", "config.json", "generation_config.json",
               "merges.txt", "model-00001-of-00002.safetensors",
               "model-00002-of-00002.safetensors", "model.safetensors.index.json",
               "tokenizer.json", "tokenizer_config.json", "vocab.json"}


def verify_model_files(model: Path, manifest_path: Path | None = None) -> dict:
    """Read every Worker-visible asset and compare it with the public model pin."""
    manifest_path = manifest_path or Path(__file__).with_name("model_manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema_version") != 1
            or manifest.get("model_id") != "Qwen/Qwen3-1.7B"
            or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("revision", ""))
            or manifest.get("all_files_public_revision_verified") is not True
            or set(manifest.get("files", {})) != MODEL_FILES):
        raise ValueError("model asset manifest does not freeze the complete public Qwen3-1.7B revision")
    model_root = model.resolve(strict=True)
    if not model_root.is_dir():
        raise ValueError("model root is not a readable directory")
    files = {}
    started = time.monotonic()
    for filename, expected in sorted(manifest["files"].items()):
        if (expected.get("public_revision_content_verified") is not True
                or not isinstance(expected.get("bytes"), int)
                or expected["bytes"] < 0
                or not re.fullmatch(r"[0-9a-f]{64}", expected.get("sha256", ""))):
            raise ValueError(f"model asset lacks a public hash/size verification: {filename}")
        path = (model_root / filename).resolve(strict=True)
        if not path.is_relative_to(model_root) or not path.is_file():
            raise ValueError(f"missing/unsafe model asset: {filename}")
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            if before.st_size != expected["bytes"]:
                raise ValueError(f"model asset size differs from public revision: {filename}")
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                count += len(chunk)
            after = os.fstat(handle.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"model asset changed during read-only verification: {filename}")
        actual = digest.hexdigest()
        if count != expected["bytes"] or actual != expected["sha256"]:
            raise ValueError(f"model asset SHA-256 differs from public revision: {filename}")
        files[filename] = {"bytes": count, "sha256": actual, "readable": True,
                           "full_sha256_verified": True}
    return {"status": "all_worker_visible_files_match_public_revision",
            "model_id": manifest["model_id"], "public_revision": manifest["revision"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "verified_file_count": len(files), "verified_bytes": sum(v["bytes"] for v in files.values()),
            "elapsed_seconds": time.monotonic() - started, "files": files,
            "verification_scope": "this probe process read the actual model directory",
            "model_writes": False, "model_loaded_on_gpu": False}


def verify_data(directory: Path) -> dict:
    from source_manifest import record

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["files"].items():
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or record(path) != expected:
            raise ValueError(f"dataset file hash mismatch: {filename}")
    pipeline = Path(__file__).parent
    if record(pipeline / "generate_data.py")["sha256"] != manifest["generator_sha256"]:
        raise ValueError("dataset generator differs from the recorded manifest")
    if record(pipeline / "neutral_tools.py")["sha256"] != manifest["tool_semantics_sha256"]:
        raise ValueError("dataset tool semantics differ from the recorded manifest")
    return {"dataset_id": manifest["dataset_id"], "split_counts": manifest["split_counts"],
            "verified_files": len(manifest["files"])}


def probe(model: Path, dataset: Path, report: Path) -> dict:
    versions = {}
    failures = []
    for name in (*COMPILED, *REQUIRED):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            failures.append(f"missing package: {name}")
    for name, expected in COMPILED.items():
        # Official wheels can retain a post/local build suffix (e.g. .post1).
        # Preserve the full actual version; do not reject that suffix alone.
        base = versions[name].split("+")[0].split(".post")[0] if versions[name] else None
        if versions[name] and base != expected:
            failures.append(f"fixed image mismatch: {name}={versions[name]}, expected {expected}")
    for name, expected in IMAGE_PYTHON_BASELINES.items():
        if versions[name] and versions[name] != expected:
            failures.append(f"official image baseline differs: {name}={versions[name]}, expected {expected}")
    if platform.python_version_tuple()[:2] != ("3", "12"):
        failures.append("fixed image requires Python 3.12")
    result = {"status": "preflight_not_training", "python": platform.python_version(),
              "packages": versions, "failures": failures, "dataset": verify_data(dataset),
              "expected_compiled_base_versions": COMPILED,
              "official_image_python_baselines": IMAGE_PYTHON_BASELINES,
              "version_scope": "compiled base family checked; exact post/local versions preserved; image digest verified separately",
              "model_path": str(model), "model_writes": False,
              "model_asset": {"status": "not_checked_in_this_probe"},
              "ray_tmpdir": os.environ.get("RAY_TMPDIR"), "gpu_training_validated": False}
    # Always preserve the dependency failure before importing the heavy stack.
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError("; ".join(failures))
    try:
        result["model_asset"] = verify_model_files(model)
    except Exception as exc:
        result["model_asset"] = {"status": "verification_failed", "error": f"{type(exc).__name__}: {exc}",
                                 "model_writes": False, "model_loaded_on_gpu": False}
        report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    # Preserve actual Worker asset hashes even if CUDA/tokenizer checks then fail.
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from neutral_tools import TOOL_SCHEMAS

    if not torch.cuda.is_available() or torch.cuda.device_count() < int(os.environ.get("N_GPUS", "1")):
        raise RuntimeError("allocated CUDA GPUs are not visible")
    if torch.version.cuda != "12.8":
        raise RuntimeError(f"fixed torch CUDA mismatch: {torch.version.cuda}")
    result["cuda"] = torch.version.cuda
    result["gpus"] = [{"name": torch.cuda.get_device_name(i),
                       "total_memory": torch.cuda.get_device_properties(i).total_memory}
                      for i in range(torch.cuda.device_count())]
    model_config = AutoConfig.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    result["model_type"] = model_config.model_type
    result["model_config"] = model_config.to_dict()
    index_path = model / "model.safetensors.index.json"
    weight_index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(weight_index["weight_map"].values()))
    result["weight_shards"] = {}
    for shard in shards:
        if shard not in result["model_asset"]["files"]:
            raise ValueError(f"weight index references a shard outside the public asset pin: {shard}")
        result["weight_shards"][shard] = dict(result["model_asset"]["files"][shard])
    lengths = {}
    for split in ("train", "heldout", "debug"):
        rows = [json.loads(line) for line in (dataset / f"{split}.jsonl").read_text().splitlines()]
        counts = [len(tokenizer.apply_chat_template(row["prompt"], tools=TOOL_SCHEMAS,
                    enable_thinking=False, add_generation_prompt=True, tokenize=True)) for row in rows]
        lengths[split] = {"min": min(counts), "max": max(counts), "count": len(counts)}
        if max(counts) > int(os.environ.get("MAX_PROMPT_LENGTH", "1024")):
            raise ValueError(f"{split} tool-aware prompt exceeds configured token budget")
    result["prompt_lengths"] = lengths
    try:
        result["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
            text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        result["nvidia_smi_error"] = type(exc).__name__
    result["status"] = "runtime_and_model_hashes_passed_not_training"
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "gpu_count": len(result["gpus"]),
                      "prompt_lengths": lengths, "public_revision": result["model_asset"]["public_revision"],
                      "model_verified_files": result["model_asset"]["verified_file_count"],
                      "gpu_training_validated": False}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    if args.data_only:
        print(json.dumps(verify_data(args.dataset)))
    else:
        if args.model is None or args.report is None:
            parser.error("--model and --report are required for the GPU runtime probe")
        probe(args.model.resolve(), args.dataset.resolve(), args.report.resolve())
