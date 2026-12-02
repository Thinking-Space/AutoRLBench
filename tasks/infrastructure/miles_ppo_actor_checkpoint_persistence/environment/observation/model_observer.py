"""Observe completed training values without changing model storage or RNG state.

The observer copies parameters to CPU immediately after the training method
returns, before the caller can offload them. No restore or collective is added.
"""

import json
import os
import re
from pathlib import Path

import torch.distributed as dist

from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.named_weights import named_params_and_buffers
from miles.backends.training_utils.parallel import get_parallel_state

from qwen_converter import convert_qwen2_to_hf
from tensor_fingerprints import fingerprint, native_location


def _run_identity() -> tuple[Path, str]:
    token = os.environ["MODEL_OBSERVATION_TOKEN"]
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("MODEL_OBSERVATION_TOKEN must contain 32 lowercase hexadecimal characters")
    directory = Path(os.environ["MODEL_OBSERVATION_RUN_DIR"]).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    return directory, token


def _write_json(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _validate_model(actor) -> dict:
    args = actor.args
    parallel = get_parallel_state()
    conditions = {
        "supported_role": actor.role in {"actor", "critic"},
        "dense_qwen3": actor.hf_config.model_type == "qwen3" and not args.num_experts,
        "raw_conversion": args.megatron_to_hf_mode == "raw",
        "tensor_parallel_1": args.tensor_model_parallel_size == 1 and parallel.tp.size == 1,
        "pipeline_parallel_2": parallel.pp.size == 2,
        "context_parallel_2": parallel.cp.size == 2,
        "world_size_4": dist.get_world_size() == 4,
        "single_model_chunk": len(actor.model) == 1,
        "no_lora": not getattr(args, "lora_rank", 0),
        "no_quantization": not getattr(actor.hf_config, "quantization_config", None),
    }
    if actor.role == "actor":
        conditions.update({
            "ordinary_host_backup": type(actor.weights_backuper).__name__ == "_TensorBackuperNormal",
            "actor_backup_exists": "actor" in actor.weights_backuper.backup_tags,
        })
    if not all(conditions.values()):
        raise RuntimeError(f"Unsupported model observation configuration: {conditions}")

    pairs = list(named_params_and_buffers(args, actor.model, convert_to_global_name=True))
    live = dict(pairs)
    expected_count = sum(
        not getattr(value, "_is_witness_param", False)
        for _, value in actor.model[0].named_parameters()
    )
    if len(pairs) != len(live) or len(live) != expected_count or not live:
        raise RuntimeError("Global parameter enumeration does not cover each model parameter exactly once")
    return live


def _metadata(actor, token: str, *, phase: str, rollout_id: int, outcome) -> dict:
    parallel = get_parallel_state()
    return {
        "schema": "autorlbench-model-observation-v1",
        "run_token": token,
        "role": actor.role,
        "phase": phase,
        "rollout_id": rollout_id,
        "outcome": outcome,
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "pp_rank": parallel.pp.rank,
        "pp_size": parallel.pp.size,
        "cp_rank": parallel.cp.rank,
        "cp_size": parallel.cp.size,
        "tp_size": parallel.tp.size,
        "num_layers": actor.args.num_layers,
        "tied_embeddings": actor.role == "actor" and not actor.args.untie_embeddings_and_output_weights,
    }


def _hf_values(actor, name, value) -> dict:
    if name.endswith(("embedding.word_embeddings.weight", "output_layer.weight")):
        value = value[:actor.args.vocab_size]
    pairs = convert_qwen2_to_hf(actor.args, name, value)
    converted = dict(pairs)
    if not converted or len(converted) != len(pairs):
        raise RuntimeError(f"Invalid HF conversion coverage for {name}")
    return converted


def _capture(actor, *, phase: str, rollout_id: int, outcome=None) -> None:
    directory, token = _run_identity()
    live = _validate_model(actor)
    record = _metadata(actor, token, phase=phase, rollout_id=rollout_id, outcome=outcome)
    initial = phase == "initial"
    if initial:
        if actor.role != "actor":
            raise RuntimeError("Initial model observation requires an actor")
        source = actor.weights_backuper.get("actor")
        if source.keys() != live.keys():
            raise RuntimeError("Initial actor backup and model parameter name sets differ")
        for name in live:
            if source[name].shape != live[name].shape or source[name].dtype != live[name].dtype:
                raise RuntimeError(f"Initial actor backup metadata differs: {name}")
    else:
        source = live

    parallel = get_parallel_state()
    write_reference = actor.role == "actor" and not initial and rollout_id == 2 and parallel.cp.rank == 0
    reference = directory / "trained_reference_hf"
    weight_map = {}
    total_size = 0
    if write_reference:
        from safetensors.torch import save

        reference.mkdir(exist_ok=True)

    records = {}
    for index, name in enumerate(sorted(source)):
        tensor = source[name]
        expected_device = "cpu" if initial else "cuda"
        if tensor.device.type != expected_device:
            raise RuntimeError(f"Expected an actual {expected_device} parameter for {name}, got {tensor.device}")
        value = tensor.detach().to(device="cpu").contiguous()
        native_key, layer_index = native_location(
            name, tied_embeddings=actor.role == "actor" and not actor.args.untie_embeddings_and_output_weights
        )
        hf = _hf_values(actor, name, value) if actor.role == "actor" else {}
        records[name] = {
            "native_key": native_key,
            "native_layer_index": layer_index,
            "value": fingerprint(value),
            "hf": {key: fingerprint(item) for key, item in hf.items()},
        }
        if write_reference:
            converted = {key: item.contiguous().clone() for key, item in hf.items()}
            shard = f"stage-{parallel.pp.rank:04d}-tensor-{index:04d}.safetensors"
            for key, item in converted.items():
                if key in weight_map:
                    raise RuntimeError(f"Duplicate reference HF parameter: {key}")
                weight_map[key] = shard
                total_size += item.numel() * item.element_size()
            with (reference / shard).open("xb") as stream:
                stream.write(save(converted))
            del converted
        del hf, value

    record["parameters"] = records
    observations = directory / "observations"
    observations.mkdir(exist_ok=True)
    path = observations / f"{actor.role}.{phase}.rollout_{rollout_id}.rank_{dist.get_rank():04d}.json"
    _write_json(path, record)
    if write_reference:
        manifest = {key: value for key, value in record.items() if key != "parameters"}
        manifest.update({
            "schema": "autorlbench-live-hf-reference-v1",
            "weight_map": weight_map,
            "total_size": total_size,
        })
        _write_json(reference / f"stage_{parallel.pp.rank:04d}.json", manifest)
    print(f"MODEL_OBSERVATION {path} parameters={len(records)}", flush=True)


class ObservedMegatronTrainRayActor(MegatronTrainRayActor):
    """Delegate training and record its completed model values."""

    def train_actor(self, rollout_id, rollout_data, external_data=None, *, witness_info, attempt):
        if not getattr(self, "_model_observation_initial_recorded", False):
            _capture(self, phase="initial", rollout_id=-1)
            self._model_observation_initial_recorded = True
        result = super().train_actor(
            rollout_id, rollout_data, external_data=external_data,
            witness_info=witness_info, attempt=attempt,
        )
        if rollout_id in {1, 2}:
            _capture(self, phase="trained", rollout_id=rollout_id, outcome=result.outcome.name)
        return result

    def train_critic(self, rollout_id, rollout_data):
        result = super().train_critic(rollout_id, rollout_data)
        if rollout_id in {0, 1, 2}:
            _capture(self, phase="trained", rollout_id=rollout_id, outcome=result.outcome.name)
        return result
