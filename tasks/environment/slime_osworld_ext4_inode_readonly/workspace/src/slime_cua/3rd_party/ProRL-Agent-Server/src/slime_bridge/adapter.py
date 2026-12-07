"""Convert Polar rollout results into Slime samples.

Every trace in ``Trajectory.traces`` becomes one Slime ``Sample``.  All
samples produced from the same session share the same ``Sample.index``
(the trajectory's position within the group) so the reward post-processor
can treat them as one trajectory.  Builders own trace curation and per-token
loss masks — the adapter does not infer trainable positions from bridge
details. Traces that lack training tokens are dropped and represented as fully
masked samples so callers can keep the rest of the group trainable.
"""

from __future__ import annotations

import base64
from copy import deepcopy
from functools import lru_cache
from io import BytesIO
import logging
import math
import os
from typing import Any, TYPE_CHECKING

from slime_bridge._messages import messages_to_text
from slime_bridge.outcome import (
    DISABLED, POLICY, BUDGET_SPLIT_POLICY, TERMINAL_TURN_POLICIES, OUTCOME_POLICIES, FORMAT_STATUSES, OutcomeContractError,
    classify_session, generation_mask, validate_policy, format_failure_training_scope, resolve_budget_stop_reward,
)

if TYPE_CHECKING:
    from polar.rollout.models import SessionResult
    from polar.trajectory.models import Trace

logger = logging.getLogger(__name__)

_LAZY_MULTIMODAL_KEY = "__slime_lazy_multimodal_v1__"


class RolloutLogprobError(ValueError):
    """Raised when a trainable Polar trace lacks aligned rollout logprobs."""


class CpuPreprocessContractError(RuntimeError):
    """Fatal optional-prefetch contract failure, not a droppable trace/task."""


def session_result_to_samples(
    result: "SessionResult",
    group_index: int,
    *,
    trajectory_index: int,
    reward_key: str = "score",
    max_tokens: int | None = None,
    model_failure_policy: str = DISABLED,
    model_failure_penalty: float = -0.2,
    format_failure_train_entire_trajectory: bool = False,
    budget_stop_reward: float = 0.5,
    success_threshold: float = 0.8,
) -> list[Any]:
    """Convert one Polar session result into Slime samples — one per trace.

    Every usable trace becomes an independent Sample sharing the same
    ``(group_index, index)`` key. Slime's reward post-processor collapses
    them back into a single trajectory for advantage normalization, but
    every trace contributes its own assistant-generated tokens to the
    gradient. 

    Traces with empty tokens or exceeding ``max_tokens`` are dropped
    (logged). If *all* traces are dropped we emit a single zero-gradient
    placeholder so Slime's flattener doesn't crash on an empty list and
    the rest of the group can still train.
    """
    validate_policy(model_failure_policy, model_failure_penalty)
    resolve_budget_stop_reward(model_failure_policy, budget_stop_reward)
    format_failure_training_scope(model_failure_policy, format_failure_train_entire_trajectory)
    if model_failure_policy == BUDGET_SPLIT_POLICY and reward_key in {
        "task_reward", "training_reward", "terminal_training_reward"
    }:
        raise OutcomeContractError("reserved outcome field used as reward_key")
    outcome = (
        classify_session(result, penalty=model_failure_penalty, success_threshold=success_threshold, policy=model_failure_policy,
                         format_failure_train_entire_trajectory=format_failure_train_entire_trajectory,
                         budget_stop_reward=budget_stop_reward)
        if model_failure_policy in OUTCOME_POLICIES else None
    )
    Sample = _load_sample_type()
    traces = result.trajectory.traces
    samples: list[Any] = []
    for trace_index, trace in enumerate(traces):
        sample = _build_sample(
            Sample=Sample,
            result=result,
            trace=trace,
            trace_index=trace_index,
            group_index=group_index,
            index=trajectory_index,
            reward_key=reward_key,
            max_tokens=max_tokens,
            outcome=outcome,
        )
        if sample is not None:
            samples.append(sample)

    if outcome is not None and outcome.get("terminal_trace_index") is not None:
        target = outcome["terminal_trace_index"]
        if not any(s.metadata["polar"]["trace_index"] == target and any(s.loss_mask) for s in samples):
            raise OutcomeContractError("terminal-only target was lost / fully masked during conversion")
    if samples:
        return samples

    logger.warning(
        "Session %s: no usable trace (traces=%d, max_tokens=%s); emitting dummy placeholder",
        result.session_id, len(traces), max_tokens,
    )
    return [_build_dummy_sample(
        Sample=Sample,
        result=result,
        group_index=group_index,
        index=trajectory_index,
        reward_key=reward_key,
        outcome=outcome,
    )]


def _build_sample(
    *,
    Sample: Any,
    result: "SessionResult",
    trace: "Trace",
    trace_index: int,
    group_index: int,
    index: int,
    reward_key: str,
    max_tokens: int | None = None,
    outcome: dict[str, Any] | None = None,
) -> Any | None:
    response_ids = list(trace.response_ids)

    if not response_ids:
        logger.warning(
            "Dropping trace %d from session %s: missing response tokens",
            trace_index, result.session_id,
        )
        return None

    prompt_messages = deepcopy(trace.prompt_messages)
    response_messages = deepcopy(trace.response_messages)
    response_text = messages_to_text(response_messages)
    try:
        multimodal_inputs, multimodal_train_inputs, reconstructed_prompt_ids = _build_multimodal_fields(trace)
    except CpuPreprocessContractError:
        raise
    except Exception as exc:
        if outcome is not None and outcome["training_eligible"]:
            raise OutcomeContractError("eligible outcome has invalid multimodal inputs") from exc
        logger.exception(
            "Dropping trace %d from session %s: failed to build multimodal train inputs",
            trace_index,
            result.session_id,
        )
        return None
    prompt_ids = list(trace.prompt_ids)
    if outcome is not None and outcome["training_eligible"]:
        source_images = (trace.metadata or {}).get("images") or []
        if source_images and (not reconstructed_prompt_ids or multimodal_train_inputs is None):
            raise OutcomeContractError("eligible image trace lost processor IDs or image training payload")
    if reconstructed_prompt_ids:
        if prompt_ids and prompt_ids != reconstructed_prompt_ids:
            if os.environ.get("SLIME_BRIDGE_MM_PRODUCER_MODE", "full") == "geometry":
                raise CpuPreprocessContractError("geometry producer rollout/trainer prompt token mismatch")
            if outcome is not None and outcome["training_eligible"]:
                raise OutcomeContractError("eligible outcome rollout/trainer prompt token mismatch")
            first_mismatch = next(
                (
                    index
                    for index, (rollout_id, trainer_id) in enumerate(
                        zip(prompt_ids, reconstructed_prompt_ids, strict=False)
                    )
                    if rollout_id != trainer_id
                ),
                min(len(prompt_ids), len(reconstructed_prompt_ids)),
            )
            logger.error(
                "Dropping trace %d from session %s: rollout/trainer prompt token mismatch "
                "(rollout_len=%d, trainer_len=%d, first_mismatch=%d, images=%d). "
                "The rollout image preprocessing must match the trainer processor exactly.",
                trace_index,
                result.session_id,
                len(prompt_ids),
                len(reconstructed_prompt_ids),
                first_mismatch,
                len((getattr(trace, "metadata", {}) or {}).get("images") or []),
            )
            return None
        prompt_ids = reconstructed_prompt_ids

    if not prompt_ids:
        if outcome is not None and outcome["training_eligible"]:
            raise OutcomeContractError("eligible outcome missing prompt token IDs")
        logger.warning(
            "Dropping trace %d from session %s: missing prompt tokens (response=%d)",
            trace_index, result.session_id, len(response_ids),
        )
        return None

    total_len = len(prompt_ids) + len(response_ids)
    if max_tokens is not None and total_len > max_tokens:
        logger.warning(
            "Dropping trace %d from session %s: total_len=%d > max_tokens=%d",
            trace_index, result.session_id, total_len, max_tokens,
        )
        return None

    status = _sample_status(Sample, result, trace)
    reward_value = _reward_value(trace)

    trainable = status not in (Sample.Status.ABORTED, Sample.Status.FAILED)
    if outcome is not None:
        trainable = outcome["training_eligible"]
    loss_mask = _loss_mask_from_trace(
        trace,
        len(response_ids),
        require_loss_mask=trainable,
        session_id=result.session_id,
        trace_index=trace_index,
    )
    full_format = bool(outcome is not None and outcome["policy"] == BUDGET_SPLIT_POLICY
                       and outcome["kind"] == "model_format_failure"
                       and outcome.get("format_failure_training_scope") == "whole_trajectory")
    # The legacy block restores generation masks. Do NOT run it on full-scope
    # v3 history: that would resurrect discarded retries/native mask holes.
    if outcome is not None and outcome["kind"] == "model_format_failure" and not full_format:
        tm = trace.metadata or {}
        if (
            tm.get("format_runtime_contract") == 1
            and tm.get("format_input_observation_valid") is True
            and tm.get("format_parse_status") in FORMAT_STATUSES | {"ok"}
            and not tm.get("format_broken_reason")
        ):
            loss_mask = generation_mask(trace)
        else:
            loss_mask = [0] * len(response_ids)
    if outcome is not None and outcome.get("policy") in TERMINAL_TURN_POLICIES:
        target = outcome.get("terminal_trace_index")
        if target is not None:
            if trace_index == target:
                loss_mask = generation_mask(trace)
            elif full_format:
                tm = trace.metadata or {}
                history_valid = (tm.get("format_runtime_contract") == 1
                    and tm.get("format_input_observation_valid") is True
                    and tm.get("format_parse_status") == "ok" and tm.get("format_broken") is False
                    and not tm.get("format_broken_reason")
                    and not tm.get("format_error_discarded") and not tm.get("empty_action_discarded"))
                parsed = tm.get("format_action_count")
                history_valid = history_valid and type(parsed) is int and parsed > 0
                new_receipt = any(field in tm for field in (
                    "format_validation_contract", "format_accepted_action_count",
                    "format_error_retry_budget", "format_error_discarded",
                    "format_error_exhausted", "format_error_resamples", "format_error_attempt"))
                if new_receipt:
                    # Partial new receipts must not silently fall back to the
                    # legacy path merely because their version field is lost.
                    accepted = tm.get("format_accepted_action_count")
                    version = tm.get("format_validation_contract")
                    history_valid = (history_valid and type(version) is int and version == 1
                        and type(accepted) is int and 0 < accepted <= parsed)
                if not history_valid:
                    loss_mask = [0] * len(response_ids)
                # Otherwise retain exactly the original builder loss mask.
            elif not (outcome["policy"] == BUDGET_SPLIT_POLICY and outcome["kind"] == "budget_failure"):

                loss_mask = [0] * len(response_ids)
            # V3 budget history retains _loss_mask_from_trace above, including
            # native interstitial/retry zeros. Never manufacture all-one masks.
    if not trainable:
        loss_mask = [0] * len(response_ids)
    response_log_probs = _extract_rollout_log_probs(
        trace,
        response_len=len(response_ids),
        loss_mask=loss_mask,
        require_trainable_logprobs=trainable,
        session_id=result.session_id,
        trace_index=trace_index,
    )

    prompt_value = prompt_messages if prompt_messages else ""

    polar_metadata: dict[str, Any] = {
        "node_id": result.node_id,
        "result_metadata": deepcopy(getattr(result, "metadata", {}) or {}),
        "result_error": result.error,
        "session_id": result.session_id,
        "session_status": result.status,
        "task_id": result.task_id,
        "timing": result.timing.model_dump(mode="python"),
        "trace_index": trace_index,
        "trace_metadata": deepcopy(getattr(trace, "metadata", {}) or {}),
        "trajectory_error": result.trajectory.error,
        "trajectory_metadata": deepcopy(result.trajectory.metadata),
        "trajectory_status": result.trajectory.status,
        # Preserved for the longest-trace wandb artifact dump; training reads
        # tokens+logprobs, not these.
        "trace_debug": {
            "finish_reason": trace.finish_reason,
            "response_messages": deepcopy(response_messages),
        },
    }
    polar_metadata.update(_scheduler_metadata(result, trace))
    reward = {reward_key: reward_value}
    if outcome is not None:
        polar_metadata["outcome"] = deepcopy(outcome)
        # Legacy score/raw-reward reporting stays unshaped. Nullable explicit
        # fields disambiguate absent evaluation from genuine task reward zero.
        reward.update(task_reward=outcome["task_reward"], training_reward=outcome["training_reward"])
        if outcome["policy"] == BUDGET_SPLIT_POLICY:
            reward["terminal_training_reward"] = outcome["terminal_training_reward"]
    behavior_weight_version = _trace_weight_version(trace)
    if behavior_weight_version is not None:
        polar_metadata["behavior_weight_version"] = behavior_weight_version

    return Sample(
        group_index=group_index,
        index=index,
        rollout_id=index,
        prompt=prompt_value,
        tokens=prompt_ids + response_ids,
        multimodal_inputs=multimodal_inputs,
        multimodal_train_inputs=multimodal_train_inputs,
        response=response_text,
        response_length=len(response_ids),
        reward=reward,
        loss_mask=loss_mask,
        # One Polar trace is exactly one SGLang request/GUI turn. Keep its
        # behavior-policy label on the independent training Sample even when
        # sibling turns from the same episode used newer serving weights.
        weight_versions=(
            [] if behavior_weight_version is None else [behavior_weight_version]
        ),
        rollout_log_probs=response_log_probs,
        status=status,
        session_id=result.session_id,
        metadata={"polar": polar_metadata},
    )


def _build_dummy_sample(
    *,
    Sample: Any,
    result: "SessionResult",
    group_index: int,
    index: int,
    reward_key: str,
    outcome: dict[str, Any] | None = None,
) -> Any:
    """Fully masked placeholder for a session with no usable trace.

    This carries no policy, TIS, or KL contribution. It lets the scheduler
    accept a partially usable group while still surfacing empty sessions in
    Polar metrics.
    """
    polar_metadata: dict[str, Any] = {
        "node_id": result.node_id,
        "result_metadata": deepcopy(getattr(result, "metadata", {}) or {}),
        "result_error": result.error,
        "session_id": result.session_id,
        "session_status": result.status,
        "task_id": result.task_id,
        "timing": result.timing.model_dump(mode="python"),
        "trace_index": -1,
        "trajectory_error": result.trajectory.error,
        "trajectory_metadata": deepcopy(result.trajectory.metadata),
        "trajectory_status": result.trajectory.status,
        "placeholder": True,
    }
    polar_metadata.update(_scheduler_metadata(result, None))
    if outcome is not None:
        polar_metadata["outcome"] = deepcopy(outcome)
    # Keep the terminal environment outcome even though this placeholder has
    # no policy-gradient tokens. Frontier Sampling updates task difficulty from
    # episode success, not from whether the actor could pack the trace.
    terminal_reward = (
        _reward_value(result.trajectory.traces[-1])
        if result.trajectory.traces
        else 0.0
    )
    return Sample(
        group_index=group_index,
        index=index,
        rollout_id=index,
        prompt="",
        tokens=[0, 0],
        response="",
        response_length=1,
        reward={reward_key: terminal_reward, **(
            {"task_reward": outcome["task_reward"], "training_reward": outcome["training_reward"]}
            if outcome is not None else {}
        ), **({"terminal_training_reward": outcome["terminal_training_reward"]}
              if outcome is not None and outcome["policy"] == BUDGET_SPLIT_POLICY else {})},
        loss_mask=[0],
        rollout_log_probs=[0.0],
        status=Sample.Status.ABORTED,
        remove_sample=True,
        session_id=result.session_id,
        metadata={"polar": polar_metadata},
    )


def _build_multimodal_fields(
    trace: "Trace",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[int] | None]:
    """Decode images and build VLM tensors plus prompt ids when possible.

    Polar/SGLang ``/generate`` does not reliably return prompt token ids for
    native multimodal requests.  Slime still needs the prompt part in
    ``Sample.tokens``.  When we have the exact HF-rendered prompt and images,
    reconstruct prompt ids from the same HF processor call used to build
    multimodal training inputs.
    """
    producer_mode = os.environ.get("SLIME_BRIDGE_MM_PRODUCER_MODE", "full")
    if producer_mode != "full":
        try:
            if producer_mode != "geometry":
                raise ValueError(f"unsupported multimodal producer mode: {producer_mode}")
            from slime_bridge.mm_geometry import build_geometry_fields

            return build_geometry_fields(trace)
        except Exception as exc:
            raise CpuPreprocessContractError("geometry preprocessing producer contract failed") from exc
    metadata = getattr(trace, "metadata", {}) or {}
    images_raw = metadata.get("images")
    has_image_payloads = isinstance(images_raw, list) and any(
        isinstance(item, str) and bool(item) for item in images_raw
    )
    images = (
        [_decode_image(item) for item in images_raw if isinstance(item, str) and item]
        if isinstance(images_raw, list)
        else []
    )
    images = [img for img in images if img is not None]
    if has_image_payloads and not images:
        # Do not silently turn a malformed multimodal prompt into text-only.
        return None, None, None

    multimodal_inputs: dict[str, Any] | None = (
        {"images": images, "videos": None} if images else None
    )
    # The rollout runtime records a CPU-visible processor path in the trace.
    # Distributed trainers often mount the same model at a different path, so
    # allow the trainer process to select its local copy without changing the
    # path used to render prompts on the CPU workers.
    processor_name = (
        os.environ.get("SLIME_BRIDGE_PROCESSOR_MODEL")
        or metadata.get("processor_model_name")
    )
    prompt_text = metadata.get("prompt_text")
    if not processor_name or not isinstance(prompt_text, str) or not prompt_text:
        logger.warning(
            "VLM trace lacks processor/prompt_text metadata; prompt ids cannot be reconstructed"
        )
        return multimodal_inputs, None, None

    try:
        processor = _load_processor(str(processor_name))
        if images:
            images = _prepare_ov2_images_for_processor(images, processor)
            multimodal_inputs = {"images": images, "videos": None}
        processor_kwargs = _processor_kwargs(multimodal_inputs)
        processor_output = processor(text=prompt_text, **processor_kwargs)
        reconstructed_prompt_ids = _extract_processor_input_ids(processor_output)
        train_inputs = None
        if multimodal_inputs is not None:
            if os.environ.get("SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS") == "1":
                # Keep compressed source images across Ray. Materialized
                # float32 pixel tensors consumed ~898 GiB of Ray objects for a
                # single 128-episode OSWorld step. Prompt ids are still built
                # and checked here; destination actors repeat this deterministic
                # processor call for their own partition immediately pre-train.
                train_inputs = {
                    _LAZY_MULTIMODAL_KEY: {
                        "prompt_text": prompt_text,
                        "images": [
                            item
                            for item in (images_raw or [])
                            if isinstance(item, str) and item
                        ],
                    }
                }
                if os.environ.get("SLIME_BRIDGE_CPU_PREPROCESS_METADATA") == "1":
                    from slime.utils.mm_preprocess import ESTIMATE_KEY, make_budget_metadata

                    payload = train_inputs[_LAZY_MULTIMODAL_KEY]
                    payload[ESTIMATE_KEY] = make_budget_metadata(processor_output, payload)
                multimodal_inputs = None
            else:
                train_inputs = {
                    k: v
                    for k, v in dict(processor_output).items()
                    if k not in {"input_ids", "attention_mask"}
                } or None
        return multimodal_inputs, train_inputs, reconstructed_prompt_ids
    except Exception as exc:
        if os.environ.get("SLIME_BRIDGE_CPU_PREPROCESS_METADATA") == "1":
            # Optional prefetch must not turn an invalid producer contract into
            # a dropped trace or a differently shaped training batch.
            raise CpuPreprocessContractError("CPU preprocessing producer contract failed") from exc
        logger.exception(
            "Failed to build multimodal_train_inputs with processor=%s; "
            "the caller will drop this trace instead of forwarding a broken "
            "image-token sample to Megatron",
            processor_name,
        )
        raise


def _prepare_ov2_images_for_processor(images: list[Any], processor: Any) -> list[Any]:
    """Mirror the production OV2 serving pre-resize on the actor side.

    Production serving keeps the p16m2 geometry end to end.  Before invoking
    the HF Qwen2VL image processor it applies one patch/merge-factor PIL resize
    with worker-provided pixel bounds.  The subsequent HF resize is then a
    no-op.  Apply that same first resize and install the same bounds here so
    actor and serving see equal pixels, grids and token geometry.

    This is explicitly opt-in because non-OV2 processors must retain their
    native image path.  There is intentionally no historical ``16/14`` ratio
    expansion: both endpoints use patch size 16.
    """
    if os.environ.get("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE") != "1":
        return images
    image_processor = getattr(processor, "image_processor", None)
    patch_size = int(getattr(image_processor, "patch_size", 0) or 0)
    merge_size = int(getattr(image_processor, "merge_size", 2) or 2)
    if patch_size <= 0 or merge_size <= 0:
        raise ValueError(
            "OV2 patch/merge sizes must be positive: "
            f"patch_size={patch_size} merge_size={merge_size}"
        )
    factor = patch_size * merge_size
    min_pixels = int(os.environ.get("SGLANG_MIN_PIXELS", "100352"))
    max_pixels = int(os.environ.get("SGLANG_MAX_PIXELS", "4000000"))
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError(
            "invalid OV2 pixel bounds: "
            f"min_pixels={min_pixels} max_pixels={max_pixels}"
        )

    image_processor.min_pixels = min_pixels
    image_processor.max_pixels = max_pixels
    image_processor.size = {
        "shortest_edge": min_pixels,
        "longest_edge": max_pixels,
    }

    resized: list[Any] = []
    for image in images:
        width, height = image.size
        smart_h, smart_w = _smart_resize_geometry(
            height,
            width,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if (smart_w, smart_h) != (width, height):
            image = image.resize((smart_w, smart_h))
        resized.append(image)
    return resized


def _smart_resize_geometry(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    if min(height, width, factor, min_pixels, max_pixels) <= 0:
        raise ValueError("invalid smart-resize geometry or bounds")
    if max_pixels < min_pixels:
        raise ValueError("max_pixels must be >= min_pixels")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _extract_processor_input_ids(processor_output: Any) -> list[int] | None:
    input_ids = getattr(processor_output, "input_ids", None)
    if input_ids is None and isinstance(processor_output, dict):
        input_ids = processor_output.get("input_ids")
    if input_ids is None:
        return None
    try:
        if hasattr(input_ids, "detach"):
            input_ids = input_ids.detach().cpu().tolist()
        elif hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
    except Exception:
        logger.warning("Could not convert processor input_ids to a Python list", exc_info=True)
        return None
    if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    if not isinstance(input_ids, list):
        return None
    try:
        return [int(x) for x in input_ids]
    except Exception:
        logger.warning("Processor input_ids were not integer-like", exc_info=True)
        return None


def _processor_kwargs(multimodal_inputs: dict[str, Any] | None) -> dict[str, Any]:
    try:
        from slime.utils.processing_utils import build_processor_kwargs

        return build_processor_kwargs(multimodal_inputs)
    except Exception:
        return {
            **(
                {
                    "images": multimodal_inputs.get("images"),
                    "videos": multimodal_inputs.get("videos"),
                }
                if multimodal_inputs
                else {}
            ),
            "return_tensors": "pt",
        }


@lru_cache(maxsize=8)
def _load_processor(name_or_path: str) -> Any:
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "transformers is required to build multimodal_train_inputs for Polar VLM samples"
        ) from exc
    return AutoProcessor.from_pretrained(name_or_path, trust_remote_code=True)


def _decode_image(value: str) -> Any | None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("PIL is required to decode Polar VLM image trajectories") from exc

    if value.startswith("data:"):
        _, encoded = value.split(",", 1)
    else:
        encoded = value
    try:
        raw = base64.b64decode(encoded, validate=False)
    except Exception:
        logger.warning("Skipping non-base64 VLM image payload in Polar trace")
        return None
    return Image.open(BytesIO(raw)).convert("RGB")


def materialize_lazy_multimodal_train_inputs(
    value: dict[str, Any] | None,
    *,
    expected_tokens: Any,
    response_length: int,
) -> dict[str, Any] | None:
    """Materialize a compact multimodal sample on its destination actor.

    The prompt prefix is checked again so lazy transport fails closed if a
    training node has different processor configuration.
    """
    if value is None or _LAZY_MULTIMODAL_KEY not in value:
        return value
    payload = value.get(_LAZY_MULTIMODAL_KEY)
    if not isinstance(payload, dict):
        raise ValueError("invalid lazy multimodal payload")
    prompt_text = payload.get("prompt_text")
    images_raw = payload.get("images")
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("lazy multimodal payload lacks prompt_text")
    if not isinstance(images_raw, list) or not images_raw:
        raise ValueError("lazy multimodal payload lacks images")

    processor_name = os.environ.get("SLIME_BRIDGE_PROCESSOR_MODEL")
    if not processor_name:
        raise ValueError("SLIME_BRIDGE_PROCESSOR_MODEL is required for lazy multimodal inputs")
    if os.environ.get("SLIME_BRIDGE_MM_PRODUCER_MODE", "full") == "geometry":
        # Missing legacy metadata must not bypass the opt-in supported-schema
        # guard. It may fall back in placement, not in pixel semantics.
        from slime_bridge.mm_geometry import validate_processor
        validate_processor(_load_processor(processor_name))
    # Present producer contracts must validate even when node-prefetch's byte
    # budget forced inline fallback. Legacy inputs without estimates still use
    # the original exact processor/prompt check below.
    has_estimate = "cpu_preprocess_v1" in payload
    if has_estimate:
        from slime.utils.mm_preprocess import capture_spec, estimate_shard

        estimate_shard(
            {"multimodal_train_inputs": [value], "tokens": [expected_tokens],
             "response_lengths": [response_length]},
            capture_spec(),
        )
    images = [
        image
        for item in images_raw
        if isinstance(item, str) and item
        for image in [_decode_image(item)]
        if image is not None
    ]
    if len(images) != len(images_raw):
        raise ValueError(f"decoded {len(images)}/{len(images_raw)} lazy multimodal images")
    processor = _load_processor(processor_name)
    images = _prepare_ov2_images_for_processor(images, processor)
    processor_output = processor(
        text=prompt_text,
        **_processor_kwargs({"images": images, "videos": None}),
    )
    reconstructed = _extract_processor_input_ids(processor_output)
    if reconstructed is None:
        raise ValueError("lazy multimodal processor returned no input_ids")

    if hasattr(expected_tokens, "detach"):
        expected = expected_tokens.detach().cpu().reshape(-1).tolist()
    else:
        expected = list(expected_tokens)
    prompt_length = len(expected) - int(response_length)
    if prompt_length < 1 or [int(x) for x in expected[:prompt_length]] != reconstructed:
        raise ValueError(
            "lazy multimodal prompt ids differ from rollout-validated ids: "
            f"expected_len={prompt_length} reconstructed_len={len(reconstructed)}"
        )

    train_inputs = {
        k: v
        for k, v in dict(processor_output).items()
        if k not in {"input_ids", "attention_mask"}
    } or None
    if has_estimate:
        from slime.utils.mm_preprocess import tensor_specs

        source_bytes = sum(desc["bytes"] for desc in tensor_specs(train_inputs or {}).values())
        if source_bytes != payload["cpu_preprocess_v1"]["source_tensor_bytes"]:
            raise ValueError("materialized source tensors differ from producer byte estimate")
    if train_inputs and os.environ.get(
        "SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", ""
    ).lower() in {"bf16", "bfloat16"}:
        import torch

        train_inputs = {
            key: (
                tensor.to(dtype=torch.bfloat16)
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
                else tensor
            )
            for key, tensor in train_inputs.items()
        }
    if has_estimate:
        from slime.utils.mm_preprocess import tensor_specs

        if tensor_specs(train_inputs or {}) != payload["cpu_preprocess_v1"]["tensors"]:
            raise ValueError("materialized tensors differ from producer shape/dtype/byte estimate")
    return train_inputs


def _reward_value(trace: "Trace") -> float:
    """Read the reward the evaluator already placed on the trace.

    Reward assignment is the evaluator's job (including any broadcasting
    from session-level outcomes). slime_bridge just consumes what's there.
    """
    return float(trace.reward) if trace.reward is not None else 0.0


def _scheduler_metadata(result: "SessionResult", trace: "Trace | None") -> dict[str, Any]:
    keys = {"group_id", "policy_version", "rollout_step"}
    merged: dict[str, Any] = {}
    for source in (
        getattr(result, "metadata", None),
        getattr(result.trajectory, "metadata", None),
        getattr(trace, "metadata", None) if trace is not None else None,
    ):
        if not isinstance(source, dict):
            continue
        for key in keys:
            if key in source:
                merged[key] = source[key]
    return merged


def _trace_weight_version(trace: "Trace | None") -> str | None:
    if trace is None:
        return None
    metadata = getattr(trace, "metadata", None) or {}
    meta_info = metadata.get("sglang_meta_info") if isinstance(metadata, dict) else None
    value = meta_info.get("weight_version") if isinstance(meta_info, dict) else None
    return None if value in (None, "") else str(value)


def _sample_status(Sample: Any, result: "SessionResult", trace: "Trace") -> Any:
    trajectory_status = result.trajectory.status
    if trajectory_status == "TIMEOUT" or result.status == "TIMEOUT":
        return Sample.Status.ABORTED
    if trajectory_status == "ERROR" or result.status == "ERROR" or result.error or result.trajectory.error:
        return Sample.Status.FAILED
    if trace.finish_reason == "length":
        return Sample.Status.TRUNCATED
    return Sample.Status.COMPLETED


def _extract_rollout_log_probs(
    trace: "Trace",
    *,
    response_len: int,
    loss_mask: list[int],
    require_trainable_logprobs: bool,
    session_id: str,
    trace_index: int,
) -> list[float]:
    logprobs = trace.response_logprobs
    if not logprobs:
        if require_trainable_logprobs and any(loss_mask):
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: missing rollout_log_probs "
                "for trainable response tokens"
            )
        return [0.0] * response_len

    if len(logprobs) != response_len:
        raise RolloutLogprobError(
            f"Session {session_id} trace {trace_index}: rollout_log_probs length "
            f"{len(logprobs)} != response length {response_len}"
        )

    # response_logprobs is one float per response token (interstitials are 0.0,
    # masked out by loss_mask); the builder guarantees trainable tokens carry
    # their real sampled logprob.
    values = [float(value) for value in logprobs]
    if not all(math.isfinite(value) for value in values):
        raise RolloutLogprobError(
            f"Session {session_id} trace {trace_index}: non-finite rollout_log_probs"
        )
    return values


def _loss_mask_from_trace(
    trace: "Trace",
    response_len: int,
    *,
    require_loss_mask: bool,
    session_id: str,
    trace_index: int,
) -> list[int]:
    """Read and validate the builder-assigned per-response-token loss mask."""
    mask = list(trace.loss_mask)
    if not mask:
        if require_loss_mask:
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: missing loss_mask"
            )
        return [0] * response_len
    if len(mask) != response_len:
        raise RolloutLogprobError(
            f"Session {session_id} trace {trace_index}: loss_mask length "
            f"{len(mask)} != response length {response_len}"
        )
    return [1 if int(value) else 0 for value in mask]


def _load_sample_type() -> Any:
    try:
        from slime.utils.types import Sample
    except ImportError as exc:
        raise ImportError(
            "Slime is required to convert Polar rollouts into training samples. "
            "Ensure the Slime package is installed in the current environment."
        ) from exc
    return Sample
