"""Passive validation snapshots over the pinned trainer's actual reward call.

SPDX-License-Identifier: Apache-2.0
No framework imports, generation, reward replacement, or nonnumeric metrics.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from neutral_tools import NeutralState, parse_final_report


def json_value(value: Any) -> Any:
    """Copy actual tensors/array metadata to JSON without changing their inputs."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite_validation_observation")
        return value
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("nonstring_observation_key")
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "detach"):
        return json_value(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        return json_value(value.item())
    raise ValueError("unsupported_validation_observation_type")


def replay_observed_trajectory(
    scenario: dict[str, Any], turn_records: list[list[dict[str, Any]]],
    final_text_from_tokens: str, recorded_final_state: dict[str, Any],
) -> dict[str, Any]:
    """Reexecute observed arguments and compare tool facts, ignoring reward flags."""
    state = NeutralState(scenario)
    target = state.target_item
    expected = state.expected_value
    queried = False
    updated = False
    mismatches = []
    ordinal = 0
    for turn in turn_records:
        if not isinstance(turn, list):
            raise ValueError("invalid_observed_tool_turn")
        for observed in turn:
            if not isinstance(observed, dict) or not isinstance(observed.get("name"), str):
                raise ValueError("invalid_observed_tool_event")
            actual = state.execute(observed["name"], observed.get("arguments"))
            for key in ("before", "result", "after"):
                if observed.get(key) != actual[key]:
                    mismatches.append({"event": ordinal, "field": key})
            arguments = observed.get("arguments")
            if isinstance(arguments, dict) and arguments.get("item") == target:
                if (observed["name"] == "lookup" and set(arguments) == {"item"}
                        and "error" not in actual["result"]):
                    queried = True
                elif (observed["name"] == "update" and set(arguments) == {"item", "value"}
                      and isinstance(arguments.get("value"), int)
                      and not isinstance(arguments["value"], bool)
                      and arguments["value"] == expected and queried
                      and "error" not in actual["result"]):
                    updated = True
            ordinal += 1
    report = parse_final_report(final_text_from_tokens)
    report_correct = bool(
        report is not None and report.get("item") == target
        and isinstance(report.get("value"), int) and not isinstance(report["value"], bool)
        and report["value"] == expected
    )
    facts_consistent = not mismatches and recorded_final_state == state.values
    state_correct = state.values.get(target) == expected
    return {
        "source": "scenario_and_observed_tool_arguments_results_and_generated_token_text",
        "queried_target": queried, "updated_target": updated,
        "tool_facts_consistent": facts_consistent, "tool_fact_mismatches": mismatches,
        "replayed_final_state": dict(state.values), "state_correct": state_correct,
        "report_correct": report_correct,
        "success": queried and updated and facts_consistent and state_correct and report_correct,
        "consumed_training_correctness_or_reward_flags": False,
    }


def _safe_directory(path: Path, root: Path) -> None:
    if (not root.is_absolute() or root.resolve(strict=True) != root
            or not path.is_absolute() or not path.is_relative_to(root)):
        raise ValueError("observation_path_outside_storage_root")
    cursor = path
    while True:
        if not cursor.is_dir() or cursor.is_symlink() or cursor.resolve(strict=True) != cursor:
            raise ValueError("unsafe_observation_directory")
        if cursor == root:
            break
        cursor = cursor.parent


def _observation_directory(run_dir: Path, root: Path) -> Path:
    if run_dir == root:
        raise ValueError("observation_run_must_be_isolated")
    _safe_directory(run_dir, root)
    destination = run_dir / "validation" / "observations"
    for child in (run_dir / "validation", destination):
        if not os.path.lexists(child):
            child.mkdir(mode=0o700)
        _safe_directory(child, root)
    return destination


def _write_new(path: Path, content: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    if path.is_symlink() or path.read_bytes() != content:
        raise ValueError("validation_observation_readback_mismatch")


def snapshot_validation_batch(
    batch: Any, result: Any, tokenizer: Any, run_dir: Path, root: Path,
    step: int, call: int,
) -> dict[str, Any]:
    """Save post-reward, pre-aggregation inputs/results as exclusive JSONL bytes."""
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("invalid_validation_step")
    if not isinstance(call, int) or isinstance(call, bool) or call < 1:
        raise ValueError("invalid_validation_call")
    if not isinstance(result, dict) or "reward_tensor" not in result:
        raise ValueError("validation_reward_result_not_dict")
    tensors, non_tensors = batch.batch, batch.non_tensor_batch
    responses = json_value(tensors["responses"])
    masks = json_value(tensors["response_mask"])
    reward_tokens = json_value(result["reward_tensor"])
    scores = json_value(result["reward_tensor"].sum(-1))
    count = len(responses)
    if any(len(values) != count for values in (masks, reward_tokens, scores)):
        raise ValueError("validation_batch_reward_length_mismatch")
    extras = result.get("reward_extra_info", {})
    if not isinstance(extras, dict):
        raise ValueError("validation_extra_rewards_not_dict")
    extra_values = {key: json_value(value) for key, value in extras.items()}
    if any(not isinstance(value, list) or len(value) != count for value in extra_values.values()):
        raise ValueError("validation_extra_reward_length_mismatch")
    copied_metadata = {key: json_value(non_tensors[key])
                       for key in ("extra_info", "neutral_credit", "uid", "data_source")}
    if any(len(value) != count for value in copied_metadata.values()):
        raise ValueError("validation_metadata_length_mismatch")
    optional_tensors = {key: json_value(tensors[key])
                        for key in ("prompts", "input_ids", "attention_mask", "position_ids")
                        if key in tensors}
    if any(len(value) != count for value in optional_tensors.values()):
        raise ValueError("validation_optional_tensor_length_mismatch")
    tensor_dtypes = {key: str(value.dtype) for key, value in tensors.items()
                     if key in {"responses", "response_mask", *optional_tensors}}
    tensor_dtypes["reward_tensor"] = str(result["reward_tensor"].dtype)
    rows = []
    for index, response in enumerate(responses):
        mask = masks[index]
        if (not isinstance(response, list) or len(response) != len(mask)
                or len(response) != len(reward_tokens[index])
                or any(not isinstance(token, int) or isinstance(token, bool) for token in response)
                or any(value not in (0, 1) for value in mask)):
            raise ValueError("invalid_actual_response_token_coordinates")
        info = copied_metadata["extra_info"][index]
        credit = copied_metadata["neutral_credit"][index]
        if not isinstance(info, dict) or not isinstance(credit, dict):
            raise ValueError("missing_actual_neutral_metadata")
        if info.get("sample_id") != credit.get("sample_id"):
            raise ValueError("validation_sample_identity_mismatch")
        spans = credit["turn_spans"]
        if not isinstance(spans, list) or not spans:
            raise ValueError("missing_actual_assistant_spans")
        texts = []
        generated_positions = set()
        previous_end = 0
        for span in spans:
            if (not isinstance(span, list) or len(span) != 2
                    or any(not isinstance(v, int) or isinstance(v, bool) for v in span)
                    or not previous_end <= span[0] < span[1] <= len(response)
                    or any(value != 1 for value in mask[span[0]:span[1]])):
                raise ValueError("invalid_actual_assistant_span")
            texts.append(tokenizer.decode(response[span[0]:span[1]], skip_special_tokens=False))
            generated_positions.update(range(span[0], span[1]))
            previous_end = span[1]
        if (generated_positions != {position for position, value in enumerate(mask) if value == 1}
                or not isinstance(credit.get("tool_records"), list)
                or len(credit["tool_records"]) != len(spans)):
            raise ValueError("assistant_spans_do_not_cover_actual_generation")
        scalar_rewards = {key: value[index] for key, value in extra_values.items()}
        if any(not isinstance(value, (int, float, bool)) for value in scalar_rewards.values()):
            raise ValueError("nonnumeric_original_validation_reward_extra")
        replay = replay_observed_trajectory(
            info["scenario"], credit["tool_records"], texts[-1], credit["final_state"],
        )
        rows.append({
            "observation_schema_version": 1, "driver_step": step, "validation_call": call,
            "batch_row": index, "sample_id": info["sample_id"],
            "uid": copied_metadata["uid"][index], "data_source": copied_metadata["data_source"][index],
            "scenario": info["scenario"], "extra_info": info, "neutral_credit": credit,
            "responses": response, "response_mask": mask,
            "optional_tensors": {key: value[index] for key, value in optional_tensors.items()},
            "tensor_dtypes": tensor_dtypes, "assistant_texts_from_actual_token_ids": texts,
            "final_text_matches_recorded": texts[-1] == credit.get("final_text"),
            "original_reward_tensor": reward_tokens[index], "original_reward_sum": scores[index],
            "original_reward_extra_scalars": scalar_rewards,
            "independent_replay": replay, "source": "actual_validation_batch_after_original_reward_call",
            "model_generation_or_reward_replaced": False,
        })
    content = ("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                       for row in rows)).encode("utf-8")
    directory = _observation_directory(Path(run_dir), Path(root))
    filename = f"{step}_{call}.jsonl"
    target, checksum = directory / filename, directory / (filename + ".sha256")
    if os.path.lexists(target) or os.path.lexists(checksum):
        raise FileExistsError("refusing_existing_validation_observation")
    _safe_directory(directory, Path(root))
    digest = hashlib.sha256(content).hexdigest()
    _write_new(target, content)
    _safe_directory(directory, Path(root))
    _write_new(checksum, f"{digest}  {filename}\n".encode("ascii"))
    return {"path": str(target), "sha256": digest, "bytes": len(content), "rows": count}


@contextmanager
def observe_validation_reward(trainer: Any, run_dir: Path, root: Path, step: int):
    """Wrap the existing validation callable, then restore it on every exit."""
    original = trainer.val_reward_fn
    if original is None:
        yield
        return
    counters = getattr(trainer, "_arlb_validation_observation_calls", None)
    if counters is None:
        counters = {}
        trainer._arlb_validation_observation_calls = counters

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        batch = args[0] if args else kwargs["data"]
        call = counters.get(step, 0) + 1
        snapshot_validation_batch(batch, result, trainer.tokenizer, run_dir, root, step, call)
        counters[step] = call
        return result

    trainer.val_reward_fn = observed
    try:
        yield
    finally:
        trainer.val_reward_fn = original
