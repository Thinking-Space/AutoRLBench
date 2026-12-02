"""Independently read newly saved tensors; never import submitted Python code.

DCP metadata uses pickle. Only the pinned Torch metadata classes are admitted;
tensor payloads use Torch's weights-only loader. Full optimizer/common state is
outside this model-persistence task and is never deserialized.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
import pathlib
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import time


def _json(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return json.loads(path.read_text())


def _contained(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe artifact path")
    path = root / relative
    for item in (path, *path.parents):
        if item == root:
            break
        if item.is_symlink():
            raise ValueError("Symlink in saved artifact")
    if not path.is_file():
        raise ValueError(f"Missing saved artifact: {relative}")
    return path


def _fingerprint(tensor):
    import torch
    value = tensor.detach().cpu().contiguous()
    flat = value.reshape(-1)
    return {"sha256": hashlib.sha256(memoryview(flat.view(torch.uint8).numpy())).hexdigest(),
            "dtype": str(value.dtype), "shape": list(value.shape), "numel": value.numel(),
            "finite": all(bool(torch.isfinite(c).all()) for c in flat.split(4 * 1024 * 1024))}


def _equal(left, right):
    return all(left[k] == right[k] for k in ("sha256", "dtype", "shape", "numel"))


def _metadata(path):
    import torch
    from torch.distributed.checkpoint import filesystem, metadata, planner
    allowed = {}
    for module, names in (
        (metadata, ("Metadata", "TensorStorageMetadata", "TensorProperties", "ChunkStorageMetadata",
                    "BytesStorageMetadata", "MetadataIndex", "StorageMeta", "_MEM_FORMAT_ENCODING")),
        (filesystem, ("_StorageInfo",)),
        (planner, ("SavePlan", "WriteItem", "WriteItemType", "TensorWriteData")),
        (torch, ("Size", "bfloat16", "float32", "float16", "int64", "int32", "uint8", "bool")),
        (torch.serialization, ("_get_layout",)),
        (pathlib, ("PosixPath", "PurePosixPath")),
    ):
        for name in names:
            allowed[(module.__name__, name)] = getattr(module, name)

    class MetadataOnly(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return allowed[(module, name)]
            except KeyError:
                raise pickle.UnpicklingError(f"Unsupported DCP metadata class: {module}.{name}") from None

    with _contained(path, ".metadata").open("rb") as handle:
        return MetadataOnly(handle).load()


def _native_tensors(checkpoint):
    """Reassemble only model TensorStorageMetadata, checking every stored chunk."""
    import torch
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata
    metadata = _metadata(checkpoint)
    by_key = defaultdict(list)
    for index, storage in metadata.storage_data.items():
        by_key[index.fqn].append((index, storage))
    for key, info in sorted(metadata.state_dict_metadata.items()):
        if not isinstance(info, TensorStorageMetadata) or key.startswith("optimizer"):
            continue
        if not key.startswith(("embedding.", "decoder.", "output_layer.")):
            raise ValueError("Unexpected model tensor key: " + key)
        result = torch.empty(info.size, dtype=info.properties.dtype)
        expected = {(tuple(c.offsets), tuple(c.sizes)) for c in info.chunks}
        volume = 0
        rectangles = []
        for chunk in info.chunks:
            if len(chunk.offsets) != len(info.size) or len(chunk.sizes) != len(info.size):
                raise ValueError("Native chunk dimension differs")
            extent = 1
            for offset, size, total in zip(chunk.offsets, chunk.sizes, info.size):
                if offset < 0 or size <= 0 or offset + size > total:
                    raise ValueError("Native chunk exceeds tensor bounds")
                extent *= size
            for other in rectangles:
                if all(a < b + t and b < a + s for a, s, b, t in
                       zip(chunk.offsets, chunk.sizes, other.offsets, other.sizes)):
                    raise ValueError("Native model chunks overlap")
            volume += extent
            rectangles.append(chunk)
        if volume != result.numel():
            raise ValueError("Native chunks do not cover the complete tensor")
        loaded = set()
        chunks = sorted(by_key[key], key=lambda x: tuple(x[0].offset))
        for index, storage in chunks:
            chunk = next((c for c in info.chunks if tuple(c.offsets) == tuple(index.offset)), None)
            if chunk is None or (tuple(chunk.offsets), tuple(chunk.sizes)) in loaded:
                raise ValueError("Duplicate or unknown native chunk")
            source = _contained(checkpoint, storage.relative_path)
            if storage.offset < 0 or storage.length <= 0 or storage.offset + storage.length > source.stat().st_size:
                raise ValueError("Native chunk lies outside its file")
            with source.open("rb") as handle:
                handle.seek(storage.offset)
                payload = handle.read(storage.length)
            tensor = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(chunk.sizes):
                raise ValueError("Native tensor chunk shape differs")
            if tensor.dtype != info.properties.dtype:
                raise ValueError("Native tensor chunk dtype differs")
            destination = result
            for dimension, (offset, size) in enumerate(zip(chunk.offsets, chunk.sizes)):
                destination = destination.narrow(dimension, offset, size)
            destination.copy_(tensor)
            loaded.add((tuple(chunk.offsets), tuple(chunk.sizes)))
        if not expected or loaded != expected:
            raise ValueError("Native tensor has missing chunks")
        yield key, result


def _native_compare(checkpoint, captures, export=None, config=None):
    from safetensors.torch import save_file
    expected = defaultdict(list)
    for capture in captures:
        for item in capture["parameters"].values():
            expected[item["native_key"]].append(item)
    actual_keys, comparisons, mismatches, nonfinite = set(), 0, 0, 0
    weight_map, total_size = {}, 0
    converter = None
    if export:
        spec = importlib.util.spec_from_file_location("trusted_qwen_converter", Path(__file__).with_name("qwen_converter.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        converter = module.convert_qwen2_to_hf
        export.mkdir(exist_ok=False)
    for group, (key, tensor) in enumerate(_native_tensors(checkpoint)):
        actual_keys.add(key)
        if key not in expected:
            raise ValueError("Unexpected saved model group: " + key)
        indices = {item["native_layer_index"] for item in expected[key]}
        if key.startswith("decoder.layers."):
            if indices != set(range(captures[0]["num_layers"])) or tensor.shape[0] != captures[0]["num_layers"]:
                raise ValueError("Missing observed layers")
            if tensor.ndim != len(expected[key][0]["value"]["shape"]) + 1:
                raise ValueError("Unexpected stacked model tensor rank")
        elif indices != {None}:
            raise ValueError("Unexpected layer mapping")
        hashes = {i: _fingerprint(tensor if i is None else tensor[i]) for i in indices}
        for item in expected[key]:
            actual = hashes[item["native_layer_index"]]
            comparisons += 1
            mismatches += not _equal(actual, item["value"])
            nonfinite += not actual["finite"]
        if export:
            from types import SimpleNamespace
            args = SimpleNamespace(hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
                                   num_query_groups=config["num_key_value_heads"], kv_channels=config["head_dim"])
            named = [(key.replace("decoder.layers.", f"decoder.layers.{i}.", 1), tensor[i])
                     for i in range(config["num_hidden_layers"])] if key.startswith("decoder.layers.") else [(key, tensor)]
            values = {}
            for name, value in named:
                if name in ("embedding.word_embeddings.weight", "output_layer.weight"):
                    value = value[:config["vocab_size"]]
                values.update({k: v.contiguous().clone() for k, v in converter(args, "module.module." + name, value)})
            if key == "embedding.word_embeddings.weight" and config["tie_word_embeddings"]:
                values["lm_head.weight"] = tensor[:config["vocab_size"]].contiguous().clone()
            shard = f"model-{group:05d}.safetensors"
            save_file(values, export / shard)
            if set(values) & weight_map.keys():
                raise ValueError("Duplicate exported tensor")
            weight_map.update({k: shard for k in values})
            total_size += sum(v.numel() * v.element_size() for v in values.values())
    if actual_keys != expected.keys():
        raise ValueError("Saved/observed native coverage differs")
    if export:
        (export / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}))
    return {"full_coverage": True, "comparisons": comparisons, "mismatches": mismatches, "nonfinite": nonfinite}


def _hf_expected(captures):
    expected = {}
    for capture in captures:
        for item in capture["parameters"].values():
            for name, value in item["hf"].items():
                if name in expected and not _equal(expected[name], value):
                    raise ValueError("HF observations disagree across ranks")
                expected[name] = value
    return expected


def _hf_compare(directory, expected, tied=False):
    from safetensors import safe_open
    index = _json(directory / "model.safetensors.index.json")["weight_map"]
    effective = dict(index)
    if tied and "lm_head.weight" not in effective:
        effective["lm_head.weight"] = effective["model.embed_tokens.weight"]
    if effective.keys() != expected.keys():
        raise ValueError("Saved/observed HF coverage differs")
    by_shard = defaultdict(set)
    for name, shard in index.items():
        by_shard[shard].add(name)
    for shard, names in by_shard.items():
        with safe_open(_contained(directory, shard), framework="pt", device="cpu") as reader:
            if set(reader.keys()) != names:
                raise ValueError("HF index does not cover its shard exactly")
    comparisons = mismatches = nonfinite = 0
    for name, shard in effective.items():
        with safe_open(_contained(directory, shard), framework="pt", device="cpu") as reader:
            source_name = "model.embed_tokens.weight" if name not in index and tied else name
            actual = _fingerprint(reader.get_tensor(source_name))
        comparisons += 1
        mismatches += not _equal(actual, expected[name])
        nonfinite += not actual["finite"]
    return {"full_coverage": True, "comparisons": comparisons, "mismatches": mismatches, "nonfinite": nonfinite}


def _assemble_reference(directory, base, token):
    weight_map, total_size = {}, 0
    for stage in range(2):
        manifest = _json(directory / f"stage_{stage:04d}.json")
        if manifest["run_token"] != token or manifest["pp_rank"] != stage or manifest["rollout_id"] != 2:
            raise ValueError("Trained reference identity differs")
        if set(weight_map) & manifest["weight_map"].keys():
            raise ValueError("Duplicate trained reference tensor")
        weight_map.update(manifest["weight_map"])
        total_size += manifest["total_size"]
    _copy_configuration(base, directory)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}))


def _copy_configuration(base, destination):
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt"):
        source = base / name
        if source.is_file():
            shutil.copy2(source, destination / name)


def _verify_assets(spec, workspace):
    for entry in spec["asset_pins"]:
        # Prepared assets are hardlinked into workspace by the pinned prepare.
        # Resolve these public inputs, then verify the actual allowlisted bytes.
        source = workspace / "assets" / entry["directory"] / entry["path"]
        if not source.is_file() or source.stat().st_size != entry["bytes"]:
            raise ValueError("Pinned asset is missing or has the wrong size: " + entry["path"])
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError("Pinned asset checksum differs: " + entry["path"])
    base = workspace / "assets/Qwen3-4B"
    allowed = {e["path"] for e in spec["asset_pins"] if e["directory"] == "Qwen3-4B"}
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt"):
        if name not in allowed and (base / name).exists():
            raise ValueError("Unpinned optional model configuration: " + name)


def _run_fresh_load(command, *, env, run_dir, timeout=1200):
    """Keep complete probe diagnostics even when the process fails or times out."""
    stdout = run_dir / "fresh_load.stdout"
    stderr = run_dir / "fresh_load.stderr"
    receipt = run_dir / "fresh_load_process.json"
    for path in (stdout, stderr, receipt):
        if path.is_symlink():
            raise ValueError("Symlink in fresh-load diagnostic path")
    record = {
        "argv": command, "cwd": "/tmp", "timeout_s": timeout,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "returncode": None, "timed_out": False, "error": None,
        "stdout": stdout.name, "stderr": stderr.name,
    }
    began = time.monotonic()
    try:
        with stdout.open("wb") as out, stderr.open("wb") as err:
            with subprocess.Popen(command, env=env, cwd="/tmp", stdout=out, stderr=err) as process:
                try:
                    record["returncode"] = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    record["timed_out"] = True
                    process.kill()
                    record["returncode"] = process.wait()
                    raise
    except (OSError, subprocess.TimeoutExpired) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["duration_s"] = time.monotonic() - began
        receipt.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if record["returncode"]:
        with stderr.open("rb") as stream:
            stream.seek(max(0, stderr.stat().st_size - 2000))
            detail = stream.read().decode("utf-8", errors="replace")
        raise RuntimeError("Independent fresh-load process failed: " + detail)


def _inspect_saved(spec, run_dir, observations, scratch):
    """Called in the trusted verifier after the candidate training exits."""
    import torch
    torch.set_num_threads(4)
    workspace = Path(spec["_workspace"])
    _verify_assets(spec, workspace)
    base = workspace / "assets/Qwen3-4B"
    config = json.loads((base / "config.json").read_text())
    selected = lambda role, phase, rid: [o for o in observations if (o["role"], o["phase"], o["rollout_id"]) == (role, phase, rid)]
    initial = _hf_expected(selected("actor", "initial", -1))
    initial_check = _hf_compare(base, initial, tied=config["tie_word_embeddings"])
    checks = []
    export = scratch / "verified_native_hf"
    for role, ids in (("actor", (1, 2)), ("critic", (0, 1, 2))):
        for rid in ids:
            checkpoint = run_dir / ("checkpoints" if role == "actor" else "checkpoints_critic") / f"iter_{rid:07d}"
            result = _native_compare(checkpoint, selected(role, "trained", rid),
                                     export=export if (role, rid) == ("actor", 2) else None,
                                     config=config)
            checks.append({"role": role, "rollout_id": rid, "route": "native", **result})
    expected = _hf_expected(selected("actor", "trained", 2))
    if len(expected) != spec["expected_hf_tensor_count"]:
        raise ValueError("Unexpected trained actor HF tensor count")
    token = observations[0]["run_token"]
    reference = scratch / "trained_reference_hf"
    shutil.copytree(run_dir / "trained_reference_hf", reference)
    _assemble_reference(reference, base, token)
    reference_check = _hf_compare(reference, expected)
    if reference_check["mismatches"] or reference_check["nonfinite"]:
        raise ValueError("Trained reference does not match observed tensors")
    for route, directory in (("periodic_hf", "periodic_hf_step_2"), ("independent_hf", "independent_hf_step_2")):
        checks.append({"role": "actor", "rollout_id": 2, "route": route,
                       **_hf_compare(run_dir / directory, expected)})
    _copy_configuration(base, export)
    probe = scratch / "independent_fresh_load.json"
    env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TORCH_COMPILE_DISABLE": "1"}
    command = [sys.executable, "-I", str(Path(__file__).with_name("fresh_load_probe.py")),
               "--reference", str(reference), "--saved", str(export), "--out", str(probe),
               "--atol", str(spec["logits_atol"]), "--rtol", str(spec["logits_rtol"])]
    _run_fresh_load(command, env=env, run_dir=run_dir)
    fresh = _json(probe)
    # Only small verifier-produced diagnostics persist; full converted weights
    # live in private scratch and are removed after grading, permitting replay.
    (run_dir / "independent_fresh_load.json").write_text(json.dumps(fresh, indent=2) + "\n")
    return {"checks": checks, "fresh_load": fresh,
            "initial_reference_matches": initial_check["mismatches"] == 0 and initial_check["nonfinite"] == 0,
            "trained_changed": any(not _equal(initial[k], v) for k, v in expected.items())}


def inspect_saved(spec, run_dir, observations):
    with tempfile.TemporaryDirectory(prefix="model-persistence-verifier-") as directory:
        return _inspect_saved(spec, run_dir, observations, Path(directory))
