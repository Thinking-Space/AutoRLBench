"""CPU-only multimodal preparation contracts; no Ray, MPU or CUDA state.

This is a placement optimization, not a different processor or training
objective. The existing bridge materializer remains the reference function.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import torch

LAZY_KEY = "__slime_lazy_multimodal_v1__"
ESTIMATE_KEY = "cpu_preprocess_v1"
ENV_KEYS = (
    "SLIME_BRIDGE_PROCESSOR_MODEL",
    "SLIME_BRIDGE_MM_PRODUCER_MODE",
    "SLIME_BRIDGE_OV2_PREPROCESS_RESIZE",
    "SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE",
    "SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS",
    "SGLANG_MIN_PIXELS",
    "SGLANG_MAX_PIXELS",
)


def enabled(args):
    return getattr(args, "mm_preprocess_mode", "actor") == "node-prefetch"


def validate_options(args):
    identity_check = getattr(args, "mm_preprocess_identity_check", "digest")
    if identity_check not in {"digest", "exact"}:
        raise ValueError(f"unknown mm preprocessing identity check: {identity_check!r}")
    window = getattr(args, "mm_preprocess_early_window", None)
    if window is not None and (math.isnan(window) or window <= 0):
        raise ValueError("mm preprocessing early window must be positive (inf: until the next generate)")
    chunks = getattr(args, "mm_preprocess_chunks_per_rank", 1)
    if type(chunks) is not int or chunks < 1:
        raise ValueError("mm preprocessing chunks per rank must be a positive integer")
    worker_cpus = getattr(args, "mm_preprocess_worker_num_cpus", None)
    if worker_cpus is not None and (not math.isfinite(worker_cpus) or worker_cpus <= 0):
        raise ValueError("mm preprocessing worker CPU request must be finite and positive")
    if getattr(args, "mm_preprocess_early_next_batch", False):
        truth = lambda x: str(x).lower() in {"true", "1", "yes", "on"}
        if (not enabled(args) or not truth(getattr(args, "polar_allow_mixed_policy_episode", False))
                or not truth(getattr(args, "frontier_sampling_enabled", False))
                or not getattr(args, "rollout_global_dataset", False)
                or getattr(args, "update_weights_interval", None) != 1
                or getattr(args, "custom_convert_samples_to_train_data_path", None)
                or getattr(args, "load_debug_rollout_data", None)
                or getattr(args, "debug_train_only", False)):
            raise ValueError("early-next pixels require mixed-policy Frontier, node-prefetch, update=1 and normal conversion")
    if not enabled(args):
        return
    if getattr(args, "rollout_data_transport", "object-store") != "object-store":
        raise ValueError("node-prefetch currently requires object-store transport")
    for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"node-prefetch requires {name}=1")
    if any(getattr(args, k, False) for k in ("use_critic", "release_train", "debug_rollout_only")):
        raise ValueError("node-prefetch v1 does not support critic/release_train/debug_rollout_only")
    if getattr(args, "mm_preprocess_max_bytes_per_node", 0) <= 0:
        raise ValueError("node-prefetch needs an explicit positive per-node byte budget")
    if getattr(args, "mm_preprocess_prefetch_depth", 1) != 1:
        raise ValueError("node-prefetch v1 supports exactly one future batch")
    if getattr(args, "mm_preprocess_workers_per_node", 2) <= 0:
        raise ValueError("mm preprocessing worker count must be positive")
    timeout = getattr(args, "mm_preprocess_timeout", 600)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("mm preprocessing timeout must be finite and positive")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=8)
def _spec_for_env(env_items):
    env = dict(env_items)
    if env["SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS"] != "1":
        raise ValueError("node-prefetch requires compact lazy multimodal transport, not eager pixels")
    root = Path(env["SLIME_BRIDGE_PROCESSOR_MODEL"])
    if not root.is_dir():
        raise ValueError("node-prefetch requires a local, pinned processor directory")
    if env["SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE"].lower() not in {"bf16", "bfloat16"}:
        raise ValueError("node-prefetch v1 requires BF16 multimodal output")
    files = {}
    for pattern in ("*.json", "*.jinja", "*.jinja2", "*.py", "*.model", "merges.txt", "vocab.txt"):
        for p in sorted(root.glob(pattern)):
            if p.name.endswith(".index.json"):
                continue  # model shard indexes are not processor artifacts
            if p.stat().st_size > 64 * 1024**2:
                raise ValueError(f"Unexpected large processor artifact: {p.name}")
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    if not files or "preprocessor_config.json" not in files:
        raise ValueError("processor fingerprint requires preprocessor_config.json")
    from slime_bridge import adapter
    from slime.utils import processing_utils

    processor = adapter._load_processor(str(root))
    code = {}
    for obj in (processor, processor.image_processor, processor.tokenizer):
        for cls in type(obj).__mro__:
            if cls is object:
                continue
            source = Path(inspect.getfile(cls))
            code[f"{cls.__module__}.{cls.__qualname__}"] = hashlib.sha256(source.read_bytes()).hexdigest()

    from slime_bridge import outcome, mm_geometry
    from transformers import image_transforms, image_utils
    mode = env["SLIME_BRIDGE_MM_PRODUCER_MODE"]
    if mode not in {"full", "geometry"}:
        raise ValueError(f"unsupported multimodal producer mode: {mode}")
    if mode == "geometry":
        mm_geometry.validate_processor(processor)
    content = {
        "schema": 1,
        "env": env,
        "files": files,
        "adapter_sha256": hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
        "mm_preprocess_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image_helper_sha256": {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                                for module in (image_transforms, image_utils)},
        "mm_geometry_sha256": hashlib.sha256(Path(mm_geometry.__file__).read_bytes()).hexdigest(),
        "outcome_sha256": hashlib.sha256(Path(outcome.__file__).read_bytes()).hexdigest(),
        "processing_utils_sha256": hashlib.sha256(Path(processing_utils.__file__).read_bytes()).hexdigest(),
        "processor_kwargs": adapter._processor_kwargs({"images": [], "videos": None}),
        "processor_code": code,
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "Pillow", "torchvision", "tokenizers", "numpy")
        },
    }
    return {**content, "digest": _digest(content)}


def capture_spec():
    defaults = {"SGLANG_MIN_PIXELS": "100352", "SGLANG_MAX_PIXELS": "4000000",
                "SLIME_BRIDGE_MM_PRODUCER_MODE": "full"}
    return _spec_for_env(tuple((k, os.environ.get(k, defaults.get(k, ""))) for k in ENV_KEYS))


def verify_spec(expected):
    if capture_spec() != expected:
        raise ValueError("multimodal preprocessing specification differs from training actors")


def tensor_specs(inputs, *, target_bf16=False):
    result = {}
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError(f"Unsupported non-CPU multimodal field: {key}")
        dtype = torch.bfloat16 if target_bf16 and value.is_floating_point() else value.dtype
        element_size = torch.empty((), dtype=dtype).element_size()
        result[key] = {"shape": list(value.shape), "dtype": str(dtype), "bytes": value.numel() * element_size}
    return result


def make_budget_metadata(processor_output, payload):
    """Use already-computed producer output; never expand images for estimating."""
    inputs = {k: v for k, v in processor_output.items() if k not in {"input_ids", "attention_mask"}}
    output = tensor_specs(inputs, target_bf16=True)
    original = tensor_specs(inputs)
    ids = processor_output["input_ids"]
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if len(ids) != 1:
        raise ValueError("producer requires exactly one prompt")
    return make_budget_metadata_from_specs(ids[0], payload, output, original)


def make_budget_metadata_from_specs(prompt_ids, payload, output, original):
    """Shared metadata schema for measured tensors and guarded exact geometry."""
    extra = {}
    if os.environ.get("SLIME_BRIDGE_MM_PRODUCER_MODE", "full") == "geometry":
        from slime_bridge.mm_geometry import image_resource_contract
        extra["image_resources"] = image_resource_contract(payload["images"])
    return {
        **extra,
        "spec_digest": capture_spec()["digest"],
        "tensors": output,
        "output_bytes": sum(x["bytes"] for x in output.values()),
        "source_tensor_bytes": sum(x["bytes"] for x in original.values()),
        "image_hashes": [hashlib.sha256(x.encode()).hexdigest() for x in payload["images"]],
        "prompt_text_digest": _digest(payload["prompt_text"]),
        "prompt_ids_digest": _digest(prompt_ids),
    }


def shard_key(run_id, rollout_id, dp_rank, shard):
    key = {
        "run_id": run_id,
        "rollout_id": int(rollout_id),
        "dp_rank": int(dp_rank),
        "partition_digest": _digest(shard["partition"]),
        "sample_count": len(shard["tokens"]),
    }
    if "_pixel_chunk" in shard:
        # Sub-shard of one DP rank; bound so a chunk can't be replayed at another offset.
        key["chunk"] = dict(shard["_pixel_chunk"])
    if "_pixel_contract" in shard:
        from slime.utils.early_mm import input_digest, input_fingerprint
        key["pixel_contract"] = dict(shard["_pixel_contract"])
        if key["pixel_contract"].get("identity_check") == "exact":
            # Exact commits compare against the retained snapshot; the worker
            # binding names images by producer hashes that estimate_shard re-verifies.
            key["pixel_input_fingerprint"] = input_fingerprint(shard)
        else:
            key["pixel_input_digest"] = input_digest(shard)
    return key


def chunk_weights(shard):
    """Per-sample CPU cost proxy: producer output bytes, else equal weights."""
    values = shard.get("multimodal_train_inputs")
    if not values:
        return [1] * len(shard["tokens"])
    weights = []
    for value in values:
        if value is None or value == {}:
            weights.append(0)
            continue
        payload = value.get(LAZY_KEY) if isinstance(value, dict) else None
        meta = payload.get(ESTIMATE_KEY) if isinstance(payload, dict) else None
        size = meta.get("output_bytes") if isinstance(meta, dict) else None
        if type(size) is not int or size <= 0:
            return [1] * len(values)
        weights.append(size)
    return weights


def chunk_bounds(weights, chunks):
    """At most ``chunks`` contiguous, non-empty ``[start, end)`` ranges tiling ``range(len(weights))``.

    Cuts are placed at the prefix sums closest to equal weight. Pure integer
    arithmetic, so it's deterministic; order is preserved, so merging the
    chunks in index order reproduces the unsplit shard exactly.
    """
    n = len(weights)
    count = max(1, min(int(chunks), n))
    if n == 0:
        return [(0, 0)]
    if any(type(w) is not int or w < 0 for w in weights) or not sum(weights):
        weights = [1] * n
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)
    total, bounds, start = prefix[-1], [], 0
    for j in range(1, count):
        lo, hi = start + 1, n - (count - j)  # leave at least one sample per remaining chunk
        end = lo
        while end < hi and prefix[end] * count < total * j:
            end += 1
        if end > lo and abs(prefix[end - 1] * count - total * j) <= abs(prefix[end] * count - total * j):
            end -= 1
        bounds.append((start, end))
        start = end
    bounds.append((start, n))
    return bounds


def estimate_shard(shard, spec):
    """Conservative reservation, including result copies, input and peak scratch.

    Missing estimates in legacy dumps fall back before any image expansion.
    Invalid supplied estimates/config/hash bindings are errors, never fallback.
    """
    values = shard.get("multimodal_train_inputs", [])
    if not values:
        return {"reason": "no_lazy_inputs", "reservation_bytes": 0, "output_bytes": 0}
    if len(values) != len(shard["tokens"]) or len(values) != len(shard["response_lengths"]):
        raise ValueError("multimodal shard lengths differ")
    output_bytes = raw_bytes = scratch = 0
    missing = False
    lazy_count = 0
    for value, tokens, response_length in zip(values, shard["tokens"], shard["response_lengths"], strict=True):
        if value is None or value == {}:
            continue
        if not isinstance(value, dict) or LAZY_KEY not in value:
            raise ValueError("node-prefetch does not accept pre-expanded multimodal tensors")
        lazy_count += 1
        payload = value[LAZY_KEY]
        if not isinstance(payload, dict):
            raise ValueError("invalid lazy payload")
        images = payload.get("images")
        if not isinstance(images, list) or not images or any(not isinstance(x, str) or not x for x in images):
            raise ValueError("invalid compressed image list")
        raw_bytes += sum(len(x.encode()) for x in images)
        if ESTIMATE_KEY not in payload:
            missing = True
            continue
        meta = payload[ESTIMATE_KEY]
        if not isinstance(meta, dict):
            raise ValueError("invalid present preprocessing estimate")
        if not isinstance(payload.get("prompt_text"), str) or not payload["prompt_text"]:
            raise ValueError("invalid estimated prompt text")
        for name in ("output_bytes", "source_tensor_bytes"):
            if type(meta.get(name)) is not int or meta[name] <= 0:
                raise ValueError(f"invalid preprocessing byte estimate: {name}")
        if not isinstance(meta.get("tensors"), dict) or not meta["tensors"]:
            raise ValueError("invalid preprocessing tensor estimates")
        if meta["spec_digest"] != spec["digest"]:
            raise ValueError("producer/consumer preprocessing fingerprints differ")
        if meta["image_hashes"] != [hashlib.sha256(x.encode()).hexdigest() for x in images]:
            raise ValueError("image content does not match preprocessing estimate")
        if isinstance(tokens, torch.Tensor):
            if tokens.device.type != "cpu" or tokens.ndim != 1:
                raise ValueError("preprocessing tokens must be a CPU vector")
            tokens = tokens.tolist()
        if not 0 <= response_length < len(tokens):
            raise ValueError("invalid prompt/response lengths")
        if meta["prompt_text_digest"] != _digest(payload["prompt_text"]):
            raise ValueError("prompt text differs from producer metadata")
        if meta["prompt_ids_digest"] != _digest(tokens[: len(tokens) - response_length]):
            raise ValueError("prompt ids differ from producer metadata")
        count = 0
        for desc in meta["tensors"].values():
            if (not isinstance(desc, dict) or not isinstance(desc.get("dtype"), str)
                    or not isinstance(desc.get("shape"), list) or type(desc.get("bytes")) is not int):
                raise ValueError("invalid tensor estimate")
            dtype = getattr(torch, desc["dtype"].removeprefix("torch."), None)
            if not isinstance(dtype, torch.dtype) or any(type(x) is not int or x < 0 for x in desc["shape"]):
                raise ValueError("invalid tensor estimate")
            n = math.prod(desc["shape"]) * torch.empty((), dtype=dtype).element_size()
            if n != desc["bytes"]:
                raise ValueError("inconsistent tensor byte estimate")
            count += n
        if count != meta["output_bytes"] or count <= 0 or meta["source_tensor_bytes"] < count:
            raise ValueError("invalid materialization size estimate")
        raster_scratch = 0
        if spec.get("env", {}).get("SLIME_BRIDGE_MM_PRODUCER_MODE") == "geometry":
            from slime_bridge.mm_geometry import image_resource_contract
            expected_resources = image_resource_contract(images)
            if meta.get("image_resources") != expected_resources:
                raise ValueError("source image resource bound mismatch")
            if (meta["tensors"] != expected_resources["tensors"]
                    or meta["source_tensor_bytes"] != expected_resources["source_tensor_bytes"]):
                raise ValueError("image geometry and supplied tensor byte estimates differ")
            raster_scratch = expected_resources["raster_scratch_bytes"]
        output_bytes += count
        scratch = max(scratch, raster_scratch + 4 * meta["source_tensor_bytes"] + 2 * sum(len(x) for x in images))
    # Includes worker accumulation + serialization/object-store + retained view.
    reservation = 3 * output_bytes + 2 * raw_bytes + scratch
    return {
        "reason": "missing_estimate" if missing else (None if lazy_count else "no_lazy_inputs"),
        "reservation_bytes": reservation,
        "output_bytes": output_bytes,
        "raw_image_bytes": raw_bytes,
        "scratch_bytes": scratch,
    }


def materialize_shard(shard, spec):
    """Only replace multimodal values, preserving global metadata and DP order."""
    verify_spec(spec)
    from slime_bridge.adapter import materialize_lazy_multimodal_train_inputs

    result = dict(shard)
    prepared = []
    for value, tokens, length in zip(
        shard["multimodal_train_inputs"], shard["tokens"], shard["response_lengths"], strict=True
    ):
        if isinstance(tokens, torch.Tensor) and tokens.device.type != "cpu":
            raise ValueError("CPU preprocessing received device tokens")
        item = materialize_lazy_multimodal_train_inputs(value, expected_tokens=tokens, response_length=int(length))
        if item is not None:
            actual = tensor_specs(item)
            if isinstance(value, dict) and LAZY_KEY in value:
                expected = value[LAZY_KEY][ESTIMATE_KEY]["tensors"]
                if actual != expected:
                    raise ValueError("materialized tensors differ from producer shape/dtype/byte estimate")
        prepared.append(item)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preprocessing unexpectedly initialized CUDA")
    result["multimodal_train_inputs"] = prepared
    return result


def collectively_prepare_data(prepare, group):
    """All ranks finish local fetch/lazy fallback before ANY model collective.

    Covers ordinary preprocessing exceptions, including legacy metadata fallback.
    A dead/stuck process still relies on the process group's configured timeout.
    No pixels or input text are exchanged, only small error descriptions.
    """
    import torch.distributed as dist

    result, error = None, None
    try:
        result = prepare()
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
    reports = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(reports, error, group=group)
    failures = {rank: message for rank, message in enumerate(reports) if message is not None}
    if failures:
        raise RuntimeError(f"Multimodal preprocessing failed before model collectives: {failures}")
    return result


class ByteLedger:
    """Nonblocking per-node credits, independent of worker execution queues."""

    def __init__(self, limit):
        if limit <= 0:
            raise ValueError("byte limit must be positive")
        self.limit = int(limit)
        self.leases = {}

    def reserve(self, lease, amount, rollout_id):
        if lease in self.leases:
            raise ValueError("duplicate preprocessing lease")
        if amount <= 0:
            raise ValueError("invalid reservation")
        batches = {x[1] for x in self.leases.values()} | {rollout_id}
        if len(batches) > 2 or sum(x[0] for x in self.leases.values()) + amount > self.limit:
            return False
        self.leases[lease] = (amount, rollout_id)
        return True

    def release(self, lease):
        return self.leases.pop(lease, None) is not None

    def stats(self):
        return {"limit": self.limit, "reserved": sum(x[0] for x in self.leases.values()), "leases": len(self.leases)}
