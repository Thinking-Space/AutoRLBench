"""Versioned, opt-in terminal-format failure learning contract.

Session status is never rewritten. Evaluation, training, and sampler outcomes
are separate: an infrastructure/unknown error is not a task reward of zero.
Only structured runtime evidence is used, never exception/model text matching.
"""
from __future__ import annotations

import math
import os
from slime_bridge.terminal_protocol import failure_declaration
from slime_bridge._messages import flatten_content
from slime_bridge.evaluation_gate import validate_evaluation_metadata, valid_failure_receipt
from typing import Any

POLICY = "format_terminal_v1"
TERMINAL_TURN_POLICY = "terminal_turn_budget_v2"
BUDGET_SPLIT_POLICY = "budget_split_grpo_v3"
TERMINAL_TURN_POLICIES = frozenset({TERMINAL_TURN_POLICY, BUDGET_SPLIT_POLICY})
OUTCOME_POLICIES = frozenset({POLICY, *TERMINAL_TURN_POLICIES})
BUDGET_STEP = 50
BUDGET_STOP_REWARD = 0.5
EXPECTED_BUDGET_REWARD_ENV = "SLIME_CUA_EXPECTED_BUDGET_STOP_REWARD"
DISABLED = "disabled"
EXPECTED_FORMAT_SCOPE_ENV = "SLIME_CUA_EXPECTED_FORMAT_FAILURE_TRAINING_SCOPE"
FORMAT_STATUSES = frozenset({
    "empty_response", "bad_think_tags", "missing_action_line", "no_tool_call",
    "malformed_tool_call_tags", "too_many_tool_calls", "bad_tool_call_json",
    "invalid_tool_call_args", "mixed_tool_families", "action_parse_error",
    "parser_empty_actions",  # historical captures / other agent families
})


class OutcomeContractError(ValueError):
    """Fatal provenance/schema failure; must not be retried as a bad task."""


def resolve_budget_stop_reward(policy: str, value: Any = BUDGET_STOP_REWARD) -> float:
    """Only V3 may override the terminal score; V2 retains its fixed contract."""
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise OutcomeContractError("budget stop reward must be a finite numeric value in [0, 1]")
    if policy != BUDGET_SPLIT_POLICY and value != BUDGET_STOP_REWARD:
        raise OutcomeContractError("custom budget stop reward requires budget_split_grpo_v3")
    return float(value)


def validate_budget_reward_migration(policy: str, spec: Any) -> None:
    if spec is None:
        return
    if policy != BUDGET_SPLIT_POLICY or type(spec) is not dict or set(spec) != {"from", "to", "checkpoint_rollout_id"}:
        raise OutcomeContractError("invalid explicit budget reward migration")
    old = resolve_budget_stop_reward(policy, spec["from"])
    new = resolve_budget_stop_reward(policy, spec["to"])
    if old == new or type(spec["checkpoint_rollout_id"]) is not int or spec["checkpoint_rollout_id"] < 0:
        raise OutcomeContractError("budget reward migration requires distinct rewards and an exact checkpoint label")


def restore_budget_reward_contract(args: Any, saved: dict, rollout_id: int | None) -> list:
    """Validate before loading sampler state; missing legacy V3 contract means .5."""
    policy = getattr(args, "polar_model_failure_policy", DISABLED)
    requested = resolve_budget_stop_reward(policy, getattr(args, "polar_budget_stop_reward", BUDGET_STOP_REWARD))
    spec = getattr(args, "polar_budget_stop_reward_migration", None)
    validate_budget_reward_migration(policy, spec)
    if policy != BUDGET_SPLIT_POLICY:
        return []
    keys = {"budget_reward_contract", "budget_stop_reward"}
    present = keys.intersection(saved)
    if present and (present != keys or type(saved["budget_reward_contract"]) is not int or saved["budget_reward_contract"] != 1):
        raise OutcomeContractError("partial or unknown checkpoint budget reward contract")
    previous = resolve_budget_stop_reward(policy, saved.get("budget_stop_reward", BUDGET_STOP_REWARD))
    history = saved.get("budget_reward_migrations", [])
    if type(history) is not list:
        raise OutcomeContractError("invalid checkpoint budget reward migration history")
    if previous != requested:
        if spec is None or spec["from"] != previous or spec["to"] != requested or type(rollout_id) is not int or spec["checkpoint_rollout_id"] != rollout_id:
            raise OutcomeContractError("budget reward changed without matching checkpoint-specific migration")
        history = [*history, {"from": previous, "to": requested, "checkpoint_rollout_id": rollout_id,
                             "legacy_checkpoint": not present, "historical_ema_recomputed": False}]
    return history


def validate_policy(policy: str, penalty: float) -> None:
    if policy not in {DISABLED, *OUTCOME_POLICIES}:
        raise ValueError(f"unknown polar_model_failure_policy: {policy!r}")
    if isinstance(penalty, bool) or not math.isfinite(float(penalty)) or float(penalty) >= 0:
        raise ValueError("polar_model_failure_penalty must be finite and negative")


def format_failure_training_scope(policy: str, enabled: Any = False) -> str:
    """Strict shared config/direct-adapter reader; never bool("false")."""
    if type(enabled) is bool:
        value = enabled
    elif type(enabled) is int and enabled in (0, 1):
        value = bool(enabled)
    elif isinstance(enabled, str) and enabled.strip().lower() in {"true", "1", "yes", "on", "false", "0", "no", "off"}:
        value = enabled.strip().lower() in {"true", "1", "yes", "on"}
    else:
        raise OutcomeContractError("invalid boolean polar_format_failure_train_entire_trajectory")
    if value and policy != BUDGET_SPLIT_POLICY:
        raise OutcomeContractError("polar_format_failure_train_entire_trajectory requires budget_split_grpo_v3")
    return "whole_trajectory" if value else "terminal_only"


def validate_learning_options(args: Any) -> None:
    from slime_bridge.budget_terminal import validate_runtime_options
    validate_runtime_options(args)
    from slime_bridge.reward_options import configured_options
    configured_options(vars(args))
    policy = getattr(args, "polar_model_failure_policy", DISABLED)
    reward = resolve_budget_stop_reward(policy, getattr(args, "polar_budget_stop_reward", BUDGET_STOP_REWARD))
    validate_budget_reward_migration(policy, getattr(args, "polar_budget_stop_reward_migration", None))
    expected_reward = os.environ.get(EXPECTED_BUDGET_REWARD_ENV)
    if expected_reward is not None:
        try:
            expected = resolve_budget_stop_reward(policy, float(expected_reward))
        except (TypeError, ValueError) as exc:
            raise OutcomeContractError("invalid launcher budget reward pin") from exc
        if reward != expected:
            raise OutcomeContractError("final args budget stop reward differs from launcher-approved reward")
    scope = format_failure_training_scope(getattr(args, "polar_model_failure_policy", DISABLED),
                                          getattr(args, "polar_format_failure_train_entire_trajectory", False))
    expected_scope = os.environ.get(EXPECTED_FORMAT_SCOPE_ENV)
    if expected_scope is not None:
        if expected_scope not in {"terminal_only", "whole_trajectory"}:
            raise OutcomeContractError("invalid launcher format-failure scope pin")
        if scope != expected_scope:
            raise OutcomeContractError(
                f"final args format-failure scope {scope!r} differs from launcher-approved {expected_scope!r}"
            )
    if getattr(args, "polar_model_failure_policy", DISABLED) not in OUTCOME_POLICIES:
        return
    def flag(name: str, default: bool) -> bool:
        value = getattr(args, name, default)
        if str(value).lower() in {"true", "1", "yes", "on"}:
            return True
        if str(value).lower() in {"false", "0", "no", "off"}:
            return False
        raise ValueError(f"invalid boolean {name}")
    if not flag("rewards_normalization", True) or flag("normalize_advantages", False):
        raise OutcomeContractError("format_terminal_v1 requires group reward normalization and no second advantage whitening")
    if getattr(args, "advantage_estimator", "grpo") != "grpo":
        raise OutcomeContractError("format_terminal_v1 recipe requires GRPO")
    if getattr(args, "polar_model_failure_policy", DISABLED) == BUDGET_SPLIT_POLICY:
        if not flag("grpo_std_normalization", False):
            raise OutcomeContractError("budget_split_grpo_v3 requires sample-std GRPO normalization")
        reader_key = getattr(args, "reward_key", None)
        producer_key = getattr(args, "polar_reward_key", None) or reader_key or "score"
        reserved = {"task_reward", "training_reward", "terminal_training_reward"}
        if reader_key in reserved or producer_key in reserved:
            raise OutcomeContractError("reserved outcome field used as reward_key")
        if not isinstance(reader_key, str) or not reader_key or reader_key != producer_key:
            raise OutcomeContractError("split-budget raw reward reader/producer keys must match")


def _status(value: Any) -> str:
    return str(getattr(value, "value", value) or "").rsplit(".", 1)[-1].upper()


def generation_mask(trace: Any) -> list[int]:
    """Recover only the builder's pre-format mask, never manufacture all-ones."""
    meta = trace.metadata or {}
    mask = meta.get("generation_loss_mask")
    if meta.get("generation_mask_contract") != 1 or not isinstance(mask, list):
        raise OutcomeContractError("missing generation-mask provenance; deploy matching OSWorld builder")
    if len(mask) != len(trace.response_ids) or any(type(x) is not int or x not in (0, 1) for x in mask):
        raise OutcomeContractError("invalid generation loss mask")
    if any(type(x) is not int or x < 0 for x in trace.response_ids):
        raise OutcomeContractError("invalid generated token ids")
    return list(mask)


def classify_session(result: Any, *, penalty: float, success_threshold: float, policy: str = POLICY,
                     format_failure_train_entire_trajectory: bool = False,
                     budget_stop_reward: float = BUDGET_STOP_REWARD) -> dict[str, Any]:
    """Classify once per raw SessionResult, before token drops/packing."""
    validate_policy(policy, penalty)
    budget_reward = resolve_budget_stop_reward(policy, budget_stop_reward)
    scope = format_failure_training_scope(policy, format_failure_train_entire_trajectory)
    if policy not in OUTCOME_POLICIES:
        raise OutcomeContractError("classification requires an enabled outcome policy")
    if not math.isfinite(float(success_threshold)) or not 0 <= success_threshold <= 1:
        raise ValueError("outcome success threshold must be in [0, 1]")
    trajectory = result.trajectory
    meta = trajectory.metadata or {}
    evaluation = meta.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        raise OutcomeContractError("invalid evaluation metadata")
    try:
        evaluation_gate = validate_evaluation_metadata(evaluation)
    except ValueError as exc:
        raise OutcomeContractError(str(exc)) from exc
    details = [meta, result.metadata or {}]
    eval_bad = any(d.get("evaluation_error") or d.get("evaluation_missing_reason") for d in details)
    eval_bad = eval_bad or bool(evaluation.get("error") or evaluation.get("skipped"))
    raw = evaluation.get("outcome_reward")
    task_reward = None
    if raw is not None and not eval_bad:
        if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or not 0 <= float(raw) <= 1:
            raise OutcomeContractError("OSWorld task reward must be finite in [0, 1]")
        task_reward = float(raw)
        for trace in trajectory.traces:
            if trace.reward is None or not math.isclose(float(trace.reward), task_reward, rel_tol=0, abs_tol=1e-6):
                raise OutcomeContractError("episode evaluator reward differs from per-turn reward")
    end = str(meta.get("end_reason") or "")
    status, tstatus = _status(result.status), _status(trajectory.status)
    timeout = status in {"TIMEOUT", "CANCELLED", "CANCELED"} or tstatus == "TIMEOUT"
    timeout = timeout or any(d.get("timeout_source") for d in details)
    generation_incomplete = False
    for trace in trajectory.traces:
        tm = trace.metadata or {}
        if policy in TERMINAL_TURN_POLICIES and tm.get("terminal_turn_contract") == 2 and tm.get("terminal_response_received") is False:
            # Gateway captured a response not accepted/parsed by the runtime.
            # Keep budget metrics, exclude this mixed/unknown episode; never
            # train on an action the environment did not actually observe.
            generation_incomplete = True
        sm = tm.get("sglang_meta_info") or {}
        native_finish = sm.get("finish_reason")
        if isinstance(native_finish, dict):
            native_finish = native_finish.get("type")
        # HTTP 200 can still carry a server-aborted partial generation. Its
        # malformed/truncated text is NOT evidence of model responsibility.
        if trace.finish_reason not in {"stop", "length"} or (
            native_finish is not None and native_finish not in {"stop", "length"}
        ):
            generation_incomplete = True
    if (
        task_reward is not None and not eval_bad and not timeout and not generation_incomplete
        and (status == "COMPLETED" or end in {"format_error", "empty_actions"})
        and not meta.get("best_effort_result")
    ):
        for trace in trajectory.traces:
            if not trace.response_ids:
                continue
            tm = trace.metadata or {}
            if tm.get("format_runtime_contract") != 1 or tm.get("generation_mask_contract") != 1:
                raise OutcomeContractError("producer version mismatch: require matching runtime and builder contracts v1")
    if eval_bad:
        kind, reason = "unknown_error", "evaluation_error_or_missing"
    elif timeout:
        kind, reason = "system_error", "timeout_or_cancelled"
    elif generation_incomplete:
        kind, reason = "unknown_error", "generation_aborted_or_unknown_finish"
    elif end == "observation_error":
        kind, reason = "system_error", "observation_error"
    elif task_reward is None:
        kind, reason = "unknown_error", "no_valid_evaluation"
    elif (
        status == tstatus == "COMPLETED" and not result.error and not trajectory.error
        and end not in {"format_error", "empty_actions", "exception", "agent_timeout", "eval_error", "exec_failed"}
    ):
        kind = "completed"
        reason = ("success_termination_gate_zero" if evaluation_gate.get("evaluation_skipped")
                  else "evaluated_completion")
    elif status == tstatus == "ERROR" and end in {"format_error", "empty_actions"} and trajectory.traces:
        last = trajectory.traces[-1]
        tm = last.metadata or {}
        terminal = (
            tm.get("format_runtime_contract") == 1
            and tm.get("format_input_observation_valid") is True
            and _verified_format_exhaustion(tm, end)
            and tm.get("format_parse_status") in FORMAT_STATUSES
            and tm.get("format_broken") is True
            and not tm.get("format_broken_reason")
            and bool(last.response_ids)
        )
        if terminal:
            if not any(generation_mask(last)):
                raise OutcomeContractError("terminal model failure has no actual generated tokens")
            kind, reason = "model_format_failure", "format_error_retries_exhausted"
        else:
            kind, reason = "unknown_error", "unverified_format_error"
    else:
        kind, reason = "unknown_error", "unclassified_terminal_error"
    budget = None
    terminal_index = None
    if policy in TERMINAL_TURN_POLICIES:
        budget = _budget_evidence(trajectory.traces)
        if kind == "completed" and budget["legal_terminal"]:
            # Gateway forwards end_reason only for abnormal executions. A
            # normal completed FAIL usually has no episode-level end_reason;
            # the identity-ACKed FAIL+done trace receipt is authoritative.
            if end not in {"", "model_done"}:
                raise OutcomeContractError("completed FAIL receipt contradicts episode end_reason")
            kind, reason = "budget_failure", "step_budget_failure_termination"
        if kind in {"model_format_failure", "budget_failure"}:
            terminal_index = len(trajectory.traces) - 1
            if terminal_index < 0 or not any(generation_mask(trajectory.traces[terminal_index])):
                raise OutcomeContractError("terminal-only outcome requires real terminal generation tokens")
    eligible = kind in {"completed", "model_format_failure", "budget_failure"}
    training_reward = (float(penalty) if kind == "model_format_failure" else task_reward) if eligible else None
    if kind == "budget_failure":
        # V3 keeps the task baseline at failure=0. Its independent terminal
        # baseline uses the configured terminal score before normalization.
        training_reward = 0.0 if policy == BUDGET_SPLIT_POLICY else BUDGET_STOP_REWARD
    # Budget shaping must not redefine task success / Frontier outcomes.
    frontier_success = (0.0 if kind == "model_format_failure" else float(task_reward > success_threshold)) if eligible else None
    extra = ({} if policy == POLICY else {
        "terminal_trace_index": terminal_index, "budget_stop_reward": budget_reward,
        "budget_step": BUDGET_STEP, "budget_evidence": budget,
    })
    if policy == BUDGET_SPLIT_POLICY:
        extra["terminal_training_reward"] = budget_reward if kind == "budget_failure" else None
        extra["budget_reward_contract"] = 1
        extra["format_failure_training_scope"] = scope
        # Optional producer extension: historical captures remain usable when
        # the independent final-zero option is off. Enabling it requires proof.
        final = trajectory.traces[-1] if trajectory.traces else None
        tm = (final.metadata or {}) if final else {}
        if "final_response_contract" in tm:
            if (type(tm["final_response_contract"]) is not int or tm["final_response_contract"] != 1
                    or type(tm.get("runtime_response_executed")) is not bool):
                raise OutcomeContractError("invalid final response execution receipt")
            failure = tm.get("runtime_failure_termination")
            if failure is not None and (not valid_failure_receipt(failure)
                    or failure["step"] != tm.get("format_step_index", -1) + 1
                    or tm["runtime_response_executed"] is not True
                    or tm.get("terminal_response_received") is not True
                    or tm.get("terminal_fail_executed") is not True
                    or tm.get("terminal_failure_declared") is not True):
                raise OutcomeContractError("invalid legitimate failure termination receipt")
            if (kind == "completed" and tm.get("terminal_fail_executed") is True
                    and "runtime_failure_termination" not in tm):
                raise OutcomeContractError("executed failure requires updated legitimate failure receipt")
            extra["final_response_contract"] = 1
            extra["final_failure_termination"] = failure
            actual_final_50 = bool(kind == "completed" and final
                and tm.get("format_step_index") == BUDGET_STEP - 1
                and tm.get("terminal_response_received") is True
                and tm["runtime_response_executed"] is True
                and failure is None
                and tm.get("format_parse_status") == "ok" and tm.get("format_broken") is False
                and tm.get("format_input_observation_valid") is True
                and tm.get("format_accepted_action_count", tm.get("format_action_count", 0)) > 0
                and not tm.get("format_error_discarded") and not tm.get("empty_action_discarded")
                and not tm.get("format_error_exhausted") and bool(final.response_ids))
            extra["step50_final_trace_index"] = len(trajectory.traces) - 1 if actual_final_50 else None
    return {
        **extra, **evaluation_gate, "policy": policy, "kind": kind, "reason": reason,
        "task_reward": task_reward, "training_reward": training_reward,
        "training_eligible": eligible, "frontier_eligible": eligible,
        "frontier_success": frontier_success, "success_threshold": float(success_threshold),
        "penalty": float(penalty),
        "attempt_metrics": _attempt_metrics(trajectory.traces),
    }


def _verified_format_exhaustion(tm: dict, end: str) -> bool:
    """Read the new acceptance receipt or the strict historical zero-action one.

    Parsed actions may be positive in the new protocol. They must not have been
    admitted. Never rewrite their count to zero to satisfy the legacy contract.
    """
    if end == "empty_actions":
        return ("format_validation_contract" not in tm
                and tm.get("empty_action_exhausted") is True
                and tm.get("format_action_count") == 0)
    budget, attempt = tm.get("format_error_retry_budget"), tm.get("format_attempt_index")
    parsed, accepted = tm.get("format_action_count"), tm.get("format_accepted_action_count")
    return (type(tm.get("format_validation_contract")) is int and tm["format_validation_contract"] == 1
            and tm.get("agent_type") == "mage_hybrid"
            and tm.get("format_error_exhausted") is True
            and tm.get("format_error_discarded") is False
            and type(budget) is int and budget >= 0 and type(attempt) is int and attempt == budget
            and type(parsed) is int and parsed >= 0 and type(accepted) is int and accepted == 0
            and tm.get("terminal_fail_executed") is False)


def _attempt_metrics(traces: list[Any]) -> dict[str, int]:
    """Compact full-capture counters computed BEFORE adapter token drops."""
    first_total = first_broken = 0
    normal_count = normal_broken = 0
    retried, recovered = set(), set()
    for trace in traces:
        tm = trace.metadata or {}
        if tm.get("format_runtime_contract") != 1:
            continue
        native_finish = (tm.get("sglang_meta_info") or {}).get("finish_reason")
        if isinstance(native_finish, dict):
            native_finish = native_finish.get("type")
        if trace.finish_reason in {"stop", "length"} and native_finish in {None, "stop", "length"}:
            normal_count += 1
            normal_broken += int(tm.get("format_broken") is True)
        if tm.get("format_attempt_index") == 0:
            first_total += 1
            first_broken += int(tm.get("format_broken") is True)
        step = tm.get("format_step_index")
        if tm.get("format_validation_contract") == 1:
            if tm.get("format_error_discarded") is True:
                retried.add(step)
            if (tm.get("format_error_resamples", 0) > 0
                    and tm.get("format_broken") is False and tm.get("format_parse_status") == "ok"
                    and tm.get("format_accepted_action_count", 0) > 0
                    and tm.get("format_error_discarded") is False):
                recovered.add(step)
        else:  # Historical captures and other agents: retain their reader.
            if tm.get("empty_action_discarded") is True:
                retried.add(step)
            if tm.get("empty_action_resamples", 0) > 0 and tm.get("format_action_count", 0) > 0:
                recovered.add(step)
    return {"first_attempt_count": first_total, "first_attempt_broken_count": first_broken,
        "retried_step_count": len(retried), "recovered_step_count": len(retried & recovered),
        "raw_capture_attempt_count": len(traces), "normal_generation_attempt_count": normal_count,
        "normal_generation_broken_count": normal_broken}


def sample_outcome(sample: Any, *, required: bool = False) -> dict[str, Any] | None:
    polar = (getattr(sample, "metadata", None) or {}).get("polar", {})
    outcome = polar.get("outcome")
    if outcome is None and not required:
        return None
    if not isinstance(outcome, dict) or outcome.get("policy") not in OUTCOME_POLICIES:
        raise OutcomeContractError("missing or incompatible sample outcome contract")
    if outcome.get("kind") not in {"completed", "model_format_failure", "budget_failure", "system_error", "unknown_error"}:
        raise OutcomeContractError("unrecognized outcome category")
    try:
        validate_policy(outcome["policy"], outcome["penalty"])
        threshold = outcome["success_threshold"]
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("invalid success threshold")
        task_reward = outcome["task_reward"]
        if task_reward is not None and (not math.isfinite(task_reward) or not 0 <= task_reward <= 1):
            raise ValueError("invalid task reward")
    except (KeyError, TypeError, ValueError) as exc:
        raise OutcomeContractError("invalid outcome reward contract") from exc
    eligible = outcome.get("kind") in {"completed", "model_format_failure", "budget_failure"}
    if outcome.get("training_eligible") is not eligible or outcome.get("frontier_eligible") is not eligible:
        raise OutcomeContractError("inconsistent outcome eligibility")
    reward, success = outcome.get("training_reward"), outcome.get("frontier_success")
    if eligible:
        if task_reward is None:
            raise OutcomeContractError("eligible outcome requires a clean evaluation")
        if not isinstance(reward, (float, int)) or not math.isfinite(float(reward)) or success not in (0.0, 1.0):
            raise OutcomeContractError("invalid eligible training reward / frontier success")
        if outcome["kind"] == "model_format_failure" and (reward != outcome.get("penalty") or success != 0):
            raise OutcomeContractError("model format failure contract changed")
        if outcome["kind"] == "completed" and (task_reward is None or reward != task_reward or success != float(task_reward > threshold)):
            raise OutcomeContractError("completed outcome task/training/frontier values differ")
    elif reward is not None or success is not None:
        raise OutcomeContractError("excluded error must not invent a training/frontier outcome")
    if outcome["policy"] in TERMINAL_TURN_POLICIES:
        budget_reward = resolve_budget_stop_reward(outcome["policy"], outcome.get("budget_stop_reward"))
        version = outcome.get("budget_reward_contract")
        if outcome["policy"] == BUDGET_SPLIT_POLICY and (
            (version is not None and (type(version) is not int or version != 1))
            or (version is None and ("budget_reward_contract" in outcome or budget_reward != BUDGET_STOP_REWARD))
        ):
            raise OutcomeContractError("missing or unknown sample budget reward contract")
        if outcome.get("budget_step") != BUDGET_STEP:
            raise OutcomeContractError("terminal-turn budget reward contract mismatch")
        budget = outcome.get("budget_evidence")
        if not isinstance(budget, dict) or any(type(budget.get(k)) is not bool for k in ["reached", "failure_output", "legal_terminal"]):
            raise OutcomeContractError("invalid budget metric evidence")
        if budget["failure_output"] and not budget["reached"] or budget["legal_terminal"] and not budget["failure_output"]:
            raise OutcomeContractError("inconsistent budget metric evidence")
        target = outcome.get("terminal_trace_index")
        if outcome["kind"] in {"model_format_failure", "budget_failure"}:
            if type(target) is not int or target < 0:
                raise OutcomeContractError("terminal-only outcome missing target trace")
        elif target is not None:
            raise OutcomeContractError("ordinary outcome must not mask prior turns")
        budget_task_score = 0.0 if outcome["policy"] == BUDGET_SPLIT_POLICY else BUDGET_STOP_REWARD
        if outcome["kind"] == "budget_failure" and (not budget["legal_terminal"] or reward != budget_task_score or success != float(task_reward > threshold)):
            raise OutcomeContractError("budget failure training/frontier contract changed")
    elif outcome["kind"] == "budget_failure":
        raise OutcomeContractError("budget outcome requires terminal-turn policy")
    if outcome["policy"] == BUDGET_SPLIT_POLICY:
        scope = outcome.get("format_failure_training_scope", "terminal_only")
        if not isinstance(scope, str) or scope not in {"terminal_only", "whole_trajectory"}:
            raise OutcomeContractError("invalid format_failure_training_scope")
        if eligible and type(reward) not in (int, float):
            raise OutcomeContractError("split-budget task reward must be numeric, not boolean")
        if "terminal_training_reward" not in outcome:
            raise OutcomeContractError("split-budget outcome missing terminal reward")
        expected = budget_reward if outcome["kind"] == "budget_failure" else None
        if (expected is not None and type(outcome["terminal_training_reward"]) not in (int, float)) or outcome["terminal_training_reward"] != expected:
            raise OutcomeContractError("split-budget terminal reward contract changed")
    if "final_response_contract" in outcome:
        target = outcome.get("step50_final_trace_index")
        failure = outcome.get("final_failure_termination")
        if failure is not None and (not valid_failure_receipt(failure) or target is not None):
            raise OutcomeContractError("invalid failure exemption in final-response outcome")
        if (type(outcome["final_response_contract"]) is not int or outcome["final_response_contract"] != 1
                or "step50_final_trace_index" not in outcome
                or (target is not None and (type(target) is not int or target < 0
                    or outcome["kind"] != "completed" or not outcome["budget_evidence"]["reached"]
                    or outcome["budget_evidence"]["legal_terminal"]))):
            raise OutcomeContractError("invalid step50 final-response outcome")
    return outcome


def configured_outcome(sample: Any, *, penalty: float, success_threshold: float, policy: str = POLICY,
                       format_failure_train_entire_trajectory: bool = False,
                       budget_stop_reward: float = BUDGET_STOP_REWARD) -> dict[str, Any]:
    requested_reward = resolve_budget_stop_reward(policy, budget_stop_reward)
    scope = format_failure_training_scope(policy, format_failure_train_entire_trajectory)
    outcome = sample_outcome(sample, required=True)
    if outcome["policy"] != policy:
        raise OutcomeContractError("sample outcome policy differs from requested policy")
    if policy == BUDGET_SPLIT_POLICY and outcome["budget_stop_reward"] != requested_reward:
        raise OutcomeContractError("sample budget stop reward differs from requested reward")
    if policy == BUDGET_SPLIT_POLICY and outcome.get("format_failure_training_scope", "terminal_only") != scope:
        raise OutcomeContractError("sample format failure training scope differs from requested scope")
    if outcome["penalty"] != float(penalty) or outcome["success_threshold"] != float(success_threshold):
        raise OutcomeContractError("sample outcome differs from requested penalty/success threshold")
    return outcome


def outcome_metrics(samples: list[Any]) -> dict[str, float]:
    """Episode-deduplicated scalar metrics, forwarded by existing W&B logging."""
    episodes: dict[tuple, dict] = {}
    trainable: set[tuple] = set()
    token_counts: dict[str, int] = {}
    for sample in samples:
        outcome = sample_outcome(sample)
        if outcome is None:
            continue
        polar = sample.metadata["polar"]
        key = (sample.group_index, sample.index, polar["session_id"])
        if key in episodes and episodes[key] != outcome:
            raise OutcomeContractError("inconsistent outcome across episode turns")
        episodes[key] = outcome
        tokens = 0 if getattr(sample, "remove_sample", False) else sum(sample.loss_mask or [])
        if tokens:
            trainable.add(key)
        token_counts[outcome["kind"]] = token_counts.get(outcome["kind"], 0) + tokens
    if not episodes:
        return {}
    out: dict[str, float] = {}
    n = len(episodes)
    for kind in {o["kind"] for o in episodes.values()}:
        count = sum(o["kind"] == kind for o in episodes.values())
        out[f"polar/outcome/{kind}/episodes"] = float(count)
        out[f"polar/outcome/{kind}/fraction"] = count / n
        out[f"polar/outcome/{kind}/trainable_tokens"] = float(token_counts[kind])
    evaluated = [o["task_reward"] for o in episodes.values() if o["task_reward"] is not None]
    training = [o["training_reward"] for o in episodes.values() if o["training_eligible"]]
    frontier = [o["frontier_success"] for o in episodes.values() if o["frontier_eligible"]]
    out["polar/outcome/episode_count"] = float(n)
    out["polar/outcome/task_reward_missing_count"] = float(n - len(evaluated))
    out["polar/outcome/trainable_episode_fraction"] = len(trainable) / n
    # Gate zeros are real protocol scores, but not failed artifact evaluations.
    # Keep historical score metrics unchanged and expose invocation separately.
    gate_receipts = [o for o in episodes.values() if "evaluation_gate_contract" in o]
    if gate_receipts:
        out["polar/evaluation/receipt_episodes"] = float(len(gate_receipts))
        for name, key in (("gate_enabled", "require_success_termination_for_eval"),
                          ("skipped", "evaluation_skipped"), ("invoked", "evaluator_invoked")):
            count = sum(o[key] for o in gate_receipts)
            out[f"polar/evaluation/{name}_episodes"] = float(count)
            out[f"polar/evaluation/{name}_fraction"] = count / n
        invoked_scores = [o["task_reward"] for o in gate_receipts
                          if o["evaluator_invoked"] and o["task_reward"] is not None]
        discount_receipts = [o for o in gate_receipts if "termination_discount_contract" in o]
        if discount_receipts:
            before = [o["pre_discount_evaluator_score"] for o in discount_receipts
                      if o["pre_discount_evaluator_score"] is not None]
            out["polar/evaluation/non_success_discount_episodes"] = float(sum(o["non_success_discount_applied"] for o in discount_receipts))
            if before:
                out["polar/evaluation/pre_discount_evaluator_score_mean"] = sum(before) / len(before)
        if invoked_scores:
            out["polar/evaluation/invoked_task_reward_mean"] = sum(invoked_scores) / len(invoked_scores)
    if evaluated:
        out["polar/outcome/task_reward_mean_evaluated"] = sum(evaluated) / len(evaluated)
    if training:
        out["polar/outcome/training_reward_mean_eligible"] = sum(training) / len(training)
    out["polar/outcome/frontier_eligible_count"] = float(len(frontier))
    out["polar/outcome/frontier_excluded_count"] = float(n - len(frontier))
    for reason in {o["reason"] for o in episodes.values() if not o["frontier_eligible"]}:
        out[f"polar/outcome/excluded_reason/{reason}"] = float(sum(o["reason"] == reason for o in episodes.values()))
    # Explicit denominator: missing/invalid evaluator outcomes are NOT removed.
    out["polar/outcome/observed_task_success_rate_all_episodes"] = sum(
        o["task_reward"] is not None and o["task_reward"] > o["success_threshold"]
        for o in episodes.values()
    ) / n
    out["polar/outcome/protocol_success_rate_all_episodes"] = sum(frontier) / n
    by_group: dict[Any, list[float]] = {}
    for key, o in episodes.items():
        if key in trainable and o["training_eligible"]:
            by_group.setdefault(key[0], []).append(o["training_reward"])
    all_groups = {key[0] for key in episodes}
    out["polar/outcome/varying_training_reward_group_fraction"] = sum(
        len(set(values)) > 1 for values in by_group.values()
    ) / len(all_groups)
    split_episodes = {key: o for key, o in episodes.items() if o["policy"] == BUDGET_SPLIT_POLICY}
    if split_episodes:
        terminal_by_group: dict[Any, list[float]] = {}
        for key, o in split_episodes.items():
            if key in trainable and o["training_eligible"]:
                score = o["terminal_training_reward"] if o["kind"] == "budget_failure" else o["training_reward"]
                terminal_by_group.setdefault(key[0], []).append(score)
        out["polar/outcome/varying_terminal_reward_group_fraction"] = sum(
            len(set(values)) > 1 for values in terminal_by_group.values()
        ) / len({key[0] for key in split_episodes})
    budget_episodes = [o for o in episodes.values() if o["policy"] in TERMINAL_TURN_POLICIES]
    if budget_episodes:
        reached = sum(o["budget_evidence"]["reached"] for o in budget_episodes)
        failure = sum(o["budget_evidence"]["failure_output"] for o in budget_episodes)
        legal = sum(o["budget_evidence"]["legal_terminal"] for o in budget_episodes)
        rewarded = sum(o["kind"] == "budget_failure" for o in budget_episodes)
        out.update({"polar/step_budget/reached_50_episodes": float(reached),
            "polar/step_budget/failure_output_episodes": float(failure),
            "polar/step_budget/legal_failure_episodes": float(legal),
            "polar/step_budget/rewarded_episodes": float(rewarded),
            "polar/step_budget/infeasible_rate_defined": float(reached > 0)})
        # No denominator is not a measured zero rate. Omit the ratio, log counts.
        if reached:
            out["polar/step_budget/infeasible_rate"] = failure / reached
            out["polar/step_budget/legal_failure_rate"] = legal / reached
    first_total = sum(o["attempt_metrics"]["first_attempt_count"] for o in episodes.values())
    first_broken = sum(o["attempt_metrics"]["first_attempt_broken_count"] for o in episodes.values())
    retried = sum(o["attempt_metrics"]["retried_step_count"] for o in episodes.values())
    recovered = sum(o["attempt_metrics"]["recovered_step_count"] for o in episodes.values())
    normal_count = sum(o["attempt_metrics"]["normal_generation_attempt_count"] for o in episodes.values())
    normal_broken = sum(o["attempt_metrics"]["normal_generation_broken_count"] for o in episodes.values())
    out["polar/format/raw_capture_attempt_count"] = float(sum(o["attempt_metrics"]["raw_capture_attempt_count"] for o in episodes.values()))
    out["polar/format/normal_generation_attempt_count"] = float(normal_count)
    out["polar/format/normal_generation_broken_count"] = float(normal_broken)
    if normal_count:
        out["polar/format/normal_generation_broken_fraction"] = normal_broken / normal_count
    if first_total:
        out["polar/format/first_attempt_broken_fraction"] = first_broken / first_total
        out["polar/format/first_attempt_count"] = float(first_total)
    out["polar/format/retried_step_count"] = float(retried)
    out["polar/format/recovered_step_count"] = float(recovered)
    if retried:
        out["polar/format/recovery_fraction"] = recovered / retried
    return out


def _budget_evidence(traces: list[Any]) -> dict[str, bool]:
    """Runtime-attested episode counters, BEFORE adapter drops / eligibility.

    failure_output deliberately counts a structured failure even if format or
    evaluation later fails. The reward gate is separately stricter.
    """
    reached = failure = False
    for trace in traces:
        tm = trace.metadata or {}
        if tm.get("terminal_turn_contract") != 2:
            if trace.finish_reason not in {"stop", "length"}:
                # An interrupted generation may never reach runtime parsing;
                # its enclosing episode is already excluded from training.
                continue
            raise OutcomeContractError("terminal-turn policy requires runtime contract 2 on all captures")
        step = tm.get("format_step_index")
        entered = tm.get("runtime_reached_step")
        maximum = tm.get("runtime_max_steps")
        if any(type(x) is not int for x in (step, entered, maximum)) or not 0 <= step < maximum or not step + 1 <= entered <= maximum:
            raise OutcomeContractError("invalid runtime budget step provenance")
        for k in ("terminal_failure_declared", "terminal_failure_single_valid", "terminal_fail_executed", "terminal_response_received"):
            if type(tm.get(k)) is not bool:
                raise OutcomeContractError("missing terminal action evidence")
        if tm["terminal_failure_single_valid"] and not tm["terminal_failure_declared"]:
            raise OutcomeContractError("inconsistent terminal declaration")
        reached |= entered >= BUDGET_STEP
        if step == BUDGET_STEP - 1:
            # Gateway may retain a generated response the agent never received
            # (deadline/network/LP validation). It still counts as model output,
            # but cannot earn reward without the separate execution receipt.
            response = "\n".join(flatten_content(m.get("content")) for m in (trace.response_messages or []) if isinstance(m, dict) and m.get("role", "assistant") == "assistant")
            declared = failure_declaration(response)[0] if response else tm["terminal_failure_declared"]
            failure |= declared
    last = traces[-1] if traces else None
    tm = (last.metadata or {}) if last else {}
    if (last and tm.get("terminal_failure_single_valid") is True
            and tm.get("terminal_fail_executed") is True and not last.response_ids):
        raise OutcomeContractError("executed terminal response lost its generation tokens")
    legal = bool(last and tm.get("format_step_index") == BUDGET_STEP - 1
        and tm.get("runtime_max_steps") == BUDGET_STEP
        and tm.get("terminal_failure_single_valid") is True
        and tm.get("terminal_fail_executed") is True
        and tm.get("format_parse_status") == "ok" and tm.get("format_broken") is False
        and tm.get("format_input_observation_valid") is True
        and tm.get("format_action_count") == 1 and not tm.get("format_broken_reason")
        and not tm.get("format_error_discarded") and not tm.get("empty_action_discarded")
        and bool(last.response_ids))
    return {"reached": bool(reached), "failure_output": bool(failure), "legal_terminal": legal}
