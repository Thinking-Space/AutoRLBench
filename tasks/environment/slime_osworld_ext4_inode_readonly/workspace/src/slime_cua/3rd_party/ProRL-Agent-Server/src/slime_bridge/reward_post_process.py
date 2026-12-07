"""Trajectory-aware reward post-processor for Slime.

Registered via Slime's ``--custom-reward-post-process-path`` hook.  Treats
every sample whose ``(group_index, index)`` pair matches as belonging to
the same trajectory and keeps exactly one reward per trajectory, then
normalizes across trajectories inside each group. Except for budget_split_grpo_v3,
the normalized value is broadcast back to every sample of the trajectory.
V3 defaults to separate task/terminal baselines. Its explicit frozen-task mode
reuses task statistics with a capped auxiliary advantage. Both select that
terminal advantage only for the verified final budget-failure response.

Adapter contract:
    All Slime samples produced from the same Polar ``SessionResult`` share
    the same ``Sample.index`` (the trajectory's position within the group).
    Samples from different sessions in the same group get distinct indices.

In legacy mode, FAILED/ABORTED trajectories (agent ERROR or TIMEOUT) are excluded from the
group baseline: they don't contribute to mean/std, and their own normalized
reward is forced to 0.  This prevents agent-side failures — which are
semantically "no outcome" rather than "outcome = 0" — from biasing the
advantage of the surviving samples in the group.

With format_terminal_v1, explicit verified outcome eligibility overrides this
status-only exclusion: model-format failures remain FAILED but participate with
negative training reward. Unknown/system errors and placeholders stay excluded.

Degenerate case (one trace per trajectory) collapses to plain GRPO
group-normalization — no special-casing needed.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from slime_bridge.budget_terminal import FROZEN, EPSILON, ADVANTAGE_CAP, TERMINAL_REWARD, configured_mode, contract as terminal_contract
from slime_bridge.data_source import record_frontier_outcomes
from slime_bridge.outcome import DISABLED, POLICY, BUDGET_SPLIT_POLICY, OUTCOME_POLICIES, OutcomeContractError, sample_outcome, configured_outcome, validate_learning_options

logger = logging.getLogger(__name__)


def post_process_rewards(
    args: Any,
    samples: list[Any],
) -> tuple[list[float], list[float]]:
    """Slime reward-post-process hook. Returns (raw_rewards, rewards)."""
    policy = getattr(args, "polar_model_failure_policy", DISABLED)
    validate_learning_options(args)
    raw_rewards = [float(sample.get_reward_value(args)) for sample in samples]
    learning_rewards = list(raw_rewards)
    outcomes: list[dict[str, Any]] = []
    if policy in OUTCOME_POLICIES:
        for i, sample in enumerate(samples):
            outcome = configured_outcome(sample, policy=policy,
                penalty=getattr(args, "polar_model_failure_penalty", -0.2),
                success_threshold=getattr(args, "frontier_success_threshold", 0.8),
                format_failure_train_entire_trajectory=getattr(args, "polar_format_failure_train_entire_trajectory", False),
                budget_stop_reward=getattr(args, "polar_budget_stop_reward", 0.5))
            from slime_bridge.reward_options import validate_sample_options
            validate_sample_options(args, outcome)
            learning_rewards[i] = outcome["training_reward"] if outcome["training_eligible"] else 0.0
            outcomes.append(outcome)
    elif any(sample_outcome(sample) is not None for sample in samples):
        raise OutcomeContractError("versioned outcome samples consumed with disabled policy")
    else:
        from slime_bridge.reward_options import validate_unversioned_sample_options
        for sample, raw in zip(samples, raw_rewards, strict=True):
            validate_unversioned_sample_options(args, sample, raw)

    if policy == BUDGET_SPLIT_POLICY:
        return _post_process_budget_split(args, samples, raw_rewards, learning_rewards, outcomes)

    # Frontier Sampling consumes terminal outcomes, not normalized advantages.
    # The data source collapses per-turn records into unique trajectories and
    # applies one EMA update per task group after validating group completeness.
    record_frontier_outcomes(args, samples, raw_rewards)

    if not getattr(args, "rewards_normalization", True):
        return raw_rewards, learning_rewards

    estimator = getattr(args, "advantage_estimator", None)
    if estimator not in ("grpo", "gspo", "reinforce_plus_plus_baseline"):
        return raw_rewards, learning_rewards

    std_norm = estimator in ("grpo", "gspo") and bool(
        getattr(args, "grpo_std_normalization", False)
    )

    # Key each sample by its trajectory; first-seen reward per trajectory wins.
    # A trajectory is marked failed if *any* of its traces has FAILED/ABORTED
    # status (in practice all traces share the session status, but be safe).
    traj_reward: dict[tuple[int, int], float] = {}
    traj_failed: dict[tuple[int, int], bool] = {}
    group_keys: dict[int, list[tuple[int, int]]] = {}
    key_by_sample: list[tuple[int, int]] = []
    for i, sample in enumerate(samples):
        group_idx = int(sample.group_index) if sample.group_index is not None else -1
        traj_idx = int(sample.index) if sample.index is not None else i
        key = (group_idx, traj_idx)
        key_by_sample.append(key)
        failed = _is_failed_trajectory(sample)
        if key not in traj_reward:
            traj_reward[key] = learning_rewards[i]
            traj_failed[key] = failed
            group_keys.setdefault(group_idx, []).append(key)
        elif failed:
            traj_failed[key] = True
        if abs(traj_reward[key] - learning_rewards[i]) > 1e-6:
            raise OutcomeContractError("inconsistent training reward across episode turns")

    normalized = _normalize_trajectories(traj_reward, traj_failed, group_keys, std_norm=std_norm)
    rewards = [normalized[k] for k in key_by_sample]
    if policy in OUTCOME_POLICIES:
        _record_outcome_advantages(args, samples, rewards)
    return raw_rewards, rewards


def _normalize_trajectories(traj_reward, traj_failed, group_keys, *, std_norm, stats_out=None):
    """Original episode-equal GRPO math, reused independently for both bases."""
    normalized: dict[tuple[int, int], float] = {}
    for group, keys in group_keys.items():
        valid_mask = torch.tensor([not traj_failed[k] for k in keys], dtype=torch.bool)
        if not bool(valid_mask.any()):
            if stats_out is not None:
                stats_out[group] = (0, None, None, True)
            # All trajectories in this group failed — no signal available.
            for k in keys:
                normalized[k] = 0.0
            continue
        valid_scalar_rewards = [traj_reward[k] for k in keys if not traj_failed[k]]
        if all(value == valid_scalar_rewards[0] for value in valid_scalar_rewards):
            if stats_out is not None:
                stats_out[group] = (len(valid_scalar_rewards), torch.tensor(valid_scalar_rewards[0], dtype=torch.float32), torch.tensor(0., dtype=torch.float32), True)
            # Exact constant groups MUST have zero PG. In FP32 the reduction
            # mean of eight -0.2 values can differ from each element by 1 ULP;
            # dividing that residual by std+1e-6 invents a false advantage.
            for k in keys:
                normalized[k] = 0.0
            continue
        vals = torch.tensor([traj_reward[k] for k in keys], dtype=torch.float32)
        valid_vals = vals[valid_mask]
        mean = valid_vals.mean()
        std = valid_vals.std() if len(valid_vals) > 1 else torch.tensor(0., dtype=torch.float32)
        if stats_out is not None:
            stats_out[group] = (len(valid_vals), mean, std, False)
        vals = vals - mean
        if std_norm:
            vals = vals / (std + 1e-6) if len(valid_vals) > 1 else torch.zeros_like(vals)
        # Excluded trajectories' loss_mask is already 0; zeroing here keeps
        # their advantage out of any downstream stats/logging too.
        vals = vals * valid_mask.to(vals.dtype)
        for k, v in zip(keys, vals.tolist(), strict=True):
            normalized[k] = float(v)

    return normalized


def _post_process_budget_split(args, samples, raw_rewards, learning_rewards, outcomes):
    """Keep task GRPO intact; SELECT the configured terminal objective.

    Legacy mode normalizes a second group; frozen mode reuses task statistics
    and caps only the terminal advantage. Neither adds to task advantage nor
    inserts the stop score into the task baseline.
    """
    from slime_bridge.reward_options import mirror_enabled
    mirror = mirror_enabled(args)
    zero_targets = {}
    task_scores, terminal_scores, failed, group_keys = {}, {}, {}, {}
    episode_outcomes, session_ids, trace_indices, terminal_samples = {}, {}, {}, {}
    session_keys = {}
    keys, branches = [], []
    for i, (sample, outcome) in enumerate(zip(samples, outcomes, strict=True)):
        polar = sample.metadata["polar"]
        group, index = sample.group_index, sample.index
        if type(group) is not int or type(index) is not int or group < 0 or index < 0:
            raise OutcomeContractError("split-budget sample requires explicit group/episode indices")
        key = (group, index)
        keys.append(key)
        session_id = polar.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise OutcomeContractError("split-budget sample requires episode identity")
        if session_id in session_keys and session_keys[session_id] != key:
            raise OutcomeContractError("split-budget session duplicated across episode keys")
        session_keys[session_id] = key
        if key not in task_scores:
            task_scores[key] = learning_rewards[i]
            terminal_scores[key] = outcome["terminal_training_reward"] if outcome["kind"] == "budget_failure" else learning_rewards[i]
            failed[key] = _is_failed_trajectory(sample)
            group_keys.setdefault(group, []).append(key)
            episode_outcomes[key] = outcome
            session_ids[key] = session_id
            trace_indices[key] = set()
        else:
            if episode_outcomes[key] != outcome or session_ids[key] != session_id:
                raise OutcomeContractError("inconsistent split-budget episode across turns")
            failed[key] = failed[key] or _is_failed_trajectory(sample)
        branch = "task"
        if mirror and outcome["kind"] == "completed":
            if outcome.get("final_response_contract") != 1:
                raise OutcomeContractError("step50 terminal zero requires updated runtime final-response receipts")
            target = outcome["step50_final_trace_index"]
            if target is not None:
                trace = polar.get("trace_index")
                if type(trace) is not int or not 0 <= trace <= target or trace in trace_indices[key]:
                    raise OutcomeContractError("step50 zero trace identity duplicated/invalid")
                trace_indices[key].add(trace)
                zero_targets[key] = target
                if trace == target:
                    # Never resurrect a zero mask, dropped retry, or absent response.
                    if getattr(sample, "remove_sample", False) or not any(sample.loss_mask or []):
                        raise OutcomeContractError("step50 zero terminal target not trainable")
                    terminal_samples[key] = i
                    branch = "step50_terminal_zero"
        if outcome["kind"] == "budget_failure" or (outcome["kind"] == "model_format_failure"
                and outcome.get("format_failure_training_scope") == "whole_trajectory"):
            trace = polar.get("trace_index")
            target = outcome["terminal_trace_index"]
            if type(trace) is not int or not 0 <= trace <= target or trace in trace_indices[key]:
                raise OutcomeContractError("split-budget trace identity duplicated/invalid")
            trace_indices[key].add(trace)
            if trace == target:
                if getattr(sample, "remove_sample", False) or not any(sample.loss_mask or []):
                    raise OutcomeContractError("split-budget terminal target not trainable")
                terminal_samples[key] = i
                if outcome["kind"] == "budget_failure":
                    branch = "budget_terminal"
        branches.append(branch)
    for key, outcome in episode_outcomes.items():
        if (outcome["kind"] == "budget_failure" or (outcome["kind"] == "model_format_failure"
                and outcome.get("format_failure_training_scope") == "whole_trajectory")) and key not in terminal_samples:
            raise OutcomeContractError("split-budget episode missing its terminal target")

    if any(key not in terminal_samples for key in zero_targets):
        raise OutcomeContractError("step50 zero episode missing its final target")

    # validate_learning_options requires standard sample-std GRPO for V3.
    mode = configured_mode(args)
    stats = {} if mode == FROZEN else None
    if mode == FROZEN:
        # The positive terminal objective assumes task rewards cannot exceed 1.
        # Fail closed rather than clipping/reinterpreting an unexpected task.
        for key, score in task_scores.items():
            if not failed[key] and (not torch.isfinite(torch.tensor(score)) or score > TERMINAL_REWARD):
                raise OutcomeContractError("frozen task baseline requires finite task scores <= 1")
    task_adv = _normalize_trajectories(task_scores, failed, group_keys, std_norm=True, stats_out=stats)
    terminal_diagnostics = None
    if mode == FROZEN:
        terminal_adv, terminal_diagnostics = _frozen_terminal_advantages(
            task_scores, failed, episode_outcomes, stats)
    else:
        terminal_adv = _normalize_trajectories(terminal_scores, failed, group_keys, std_norm=True)
    zero_adv, zero_diagnostics = _frozen_zero_advantages(zero_targets, stats) if mirror else ({}, {})
    rewards = [zero_adv[k] if branch == "step50_terminal_zero" else terminal_adv[k] if branch == "budget_terminal" else task_adv[k]
               for k, branch in zip(keys, branches, strict=True)]
    # Validate the full routing/baseline contract before any Frontier mutation.
    record_frontier_outcomes(args, samples, raw_rewards)
    _record_split_advantages(args, samples, rewards, keys, branches, task_adv, terminal_adv, terminal_diagnostics, zero_adv, zero_diagnostics)
    return raw_rewards, rewards


def _frozen_terminal_advantages(task_scores, failed, outcomes, stats):
    """Reuse the exact FP32 task statistics; no terminal-group renormalization.

    Only the reward of a verified budget terminal is replaced. Upper clipping
    is applied to its advantage, never to task rewards, mean or sample std.
    """
    values, diagnostics = {}, {}
    for key, outcome in outcomes.items():
        if outcome["kind"] != "budget_failure":
            continue
        if failed[key] or task_scores[key] != 0.0:
            raise OutcomeContractError("frozen terminal requires eligible budget history score zero")
        count, mean, std, constant = stats[key[0]]
        if count < 2:
            raw, value, reason = 0.0, 0.0, "insufficient_valid_episodes"
        elif constant:
            if mean.item() != 0.0:
                raise OutcomeContractError("budget zero score contradicts constant task baseline")
            raw, value, reason = 1.0, 1.0, "all_zero_task_group"
        else:
            raw = float(((TERMINAL_REWARD - mean) / (std + EPSILON)).item())
            if not torch.isfinite(torch.tensor(raw)) or raw <= 0:
                raise OutcomeContractError("nonfinite or nonpositive frozen budget terminal advantage")
            value, reason = min(raw, ADVANTAGE_CAP), "frozen_task_baseline"
        values[key] = value
        diagnostics[key] = {
            "terminal_baseline_valid_episodes": count,
            "terminal_baseline_mean": None if mean is None else float(mean.item()),
            "terminal_baseline_sample_std": None if std is None else float(std.item()),
            "terminal_advantage_unclipped": raw,
            "terminal_advantage_capped": raw > ADVANTAGE_CAP,
            "terminal_advantage_reason": reason,
        }
    return values, diagnostics


def _frozen_zero_advantages(targets, stats):
    """Select independent reward zero against the already frozen task baseline."""
    values, diagnostics = {}, {}
    for key in targets:
        count, mean, std, constant = stats[key[0]]
        if count < 2:
            raw, value, reason = 0.0, 0.0, "insufficient_valid_episodes"
        elif constant:
            raw = value = -1.0 if mean.item() > 0 else 0.0
            reason = "constant_positive_task_group" if mean.item() > 0 else "constant_nonpositive_task_group"
        else:
            raw = float(((0.0 - mean) / (std + EPSILON)).item())
            if not torch.isfinite(torch.tensor(raw)):
                raise OutcomeContractError("nonfinite step50 terminal zero advantage")
            value, reason = max(-ADVANTAGE_CAP, min(0.0, raw)), "frozen_task_baseline"
        values[key] = value
        diagnostics[key] = {
            "zero_baseline_valid_episodes": count,
            "zero_baseline_mean": None if mean is None else float(mean.item()),
            "zero_baseline_sample_std": None if std is None else float(std.item()),
            "zero_advantage_unclipped": raw, "zero_advantage_clipped": raw != value,
            "zero_advantage_reason": reason,
        }
    return values, diagnostics


def _record_split_advantages(args, samples, advantages, keys, branches, task_adv, terminal_adv, terminal_diagnostics=None, zero_adv=None, zero_diagnostics=None):
    """Schema2 never misreports one scalar advantage for a split episode."""
    from slime.observability.lightweight_debug import append_lightweight_debug
    episodes, sequences = {}, set()
    for sample, applied, key, branch in zip(samples, advantages, keys, branches, strict=True):
        polar = sample.metadata["polar"]
        outcome = polar["outcome"]
        polar.update(training_advantage=float(applied), training_advantage_branch=branch,
                     task_advantage=task_adv[key],
                     terminal_advantage=terminal_adv[key] if outcome["kind"] == "budget_failure" else None)
        sequence = (sample.metadata.get("frontier_sampling") or {}).get("selection_sequence")
        if sequence is not None:
            sequences.add(int(sequence))
        row = episodes.setdefault(key, {
            "session_id": polar["session_id"], "kind": outcome["kind"],
            "training_reward": outcome["training_reward"],
            "terminal_training_reward": outcome["terminal_training_reward"],
            "budget_stop_reward": outcome["budget_stop_reward"],
            "format_failure_training_scope": outcome.get("format_failure_training_scope", "terminal_only"),
            "format_history_trainable_tokens": 0, "format_final_trainable_tokens": 0,
            "task_advantage": task_adv[key],
            "terminal_advantage": terminal_adv[key] if outcome["kind"] == "budget_failure" else None,
            "trainable_tokens": 0, "task_trainable_tokens": 0, "terminal_trainable_tokens": 0,
            "applied_advantage_min": None, "applied_advantage_max": None,
        })
        if zero_adv and key in zero_adv:
            polar["step50_terminal_zero_advantage"] = zero_adv[key]
            row.update(step50_terminal_zero_advantage=zero_adv[key], step50_terminal_reward=0.0)
            row.update(zero_diagnostics[key])
        if terminal_diagnostics is not None:
            row["budget_terminal_advantage_contract"] = terminal_contract(configured_mode(args))
            if key in terminal_diagnostics:
                row.update(terminal_diagnostics[key])
        tokens = 0 if getattr(sample, "remove_sample", False) else sum(sample.loss_mask or [])
        row["trainable_tokens"] += tokens
        if outcome["kind"] == "model_format_failure":
            field = "format_final_trainable_tokens" if polar["trace_index"] == outcome["terminal_trace_index"] else "format_history_trainable_tokens"
            row[field] += tokens
        field = "zero_trainable_tokens" if branch == "step50_terminal_zero" else "terminal_trainable_tokens" if branch == "budget_terminal" else "task_trainable_tokens"
        row[field] = row.get(field, 0) + tokens
        if tokens:
            row["applied_advantage_min"] = applied if row["applied_advantage_min"] is None else min(row["applied_advantage_min"], applied)
            row["applied_advantage_max"] = applied if row["applied_advantage_max"] is None else max(row["applied_advantage_max"], applied)
    metrics = {}
    zero_values = list((zero_adv or {}).values())
    if zero_values:
        metrics["polar/step_budget/final_zero_episodes"] = float(len(zero_values))
        metrics["polar/step_budget/final_zero_advantage_mean"] = sum(zero_values) / len(zero_values)
        metrics["polar/step_budget/final_zero_trainable_tokens"] = float(sum(
            sum(s.loss_mask or []) for s, branch in zip(samples, branches, strict=True)
            if branch == "step50_terminal_zero"))
    format_rows = [row for row in episodes.values() if row["kind"] == "model_format_failure"]
    for part in ("history", "final"):
        metrics[f"polar/outcome/model_format_failure/{part}_trainable_tokens"] = float(sum(row[f"format_{part}_trainable_tokens"] for row in format_rows))
    for kind in {row["kind"] for row in episodes.values()}:
        rows = [row for row in episodes.values() if row["kind"] == kind]
        for branch in ("task", "terminal"):
            relevant = [row for row in rows if row[branch + "_advantage"] is not None]
            if not relevant:
                continue
            vals = [row[branch + "_advantage"] for row in relevant]
            prefix = f"polar/outcome/{kind}/{branch}_advantage"
            metrics.update({prefix + "_mean": sum(vals) / len(vals), prefix + "_min": min(vals), prefix + "_max": max(vals),
                prefix + "_positive_episode_fraction": sum(v > 0 for v in vals) / len(vals),
                prefix + "_zero_episode_fraction": sum(v == 0 for v in vals) / len(vals),
                prefix + "_negative_token_count": float(sum(row[branch + "_trainable_tokens"] for row in relevant if row[branch + "_advantage"] < 0))})
    rollout_id = next(iter(sequences)) if len(sequences) == 1 else None
    append_lightweight_debug({"record_type": "outcome_advantages", "schema_version": 2,
        "component": "reward_post_process", "rollout_id": rollout_id,
        "policy": BUDGET_SPLIT_POLICY, "advantage_mode": (FROZEN if terminal_diagnostics is not None else "two_group_baselines_select_per_response"),
        "format_failure_training_scope": next(iter(episodes.values()))["format_failure_training_scope"] if episodes else None,
        "episodes": list(episodes.values()), "metrics": metrics})
    if rollout_id is not None and (getattr(args, "use_wandb", False) or getattr(args, "use_tensorboard", False)):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step
        metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
        logging_utils.log(args, metrics, step_key="rollout/step")


def _record_outcome_advantages(args: Any, samples: list[Any], advantages: list[float]) -> None:
    """Actual post-normalization metrics (not a second normalization)."""
    from slime.observability.lightweight_debug import append_lightweight_debug
    episodes: dict[tuple, dict] = {}
    sequences = set()
    for sample, advantage in zip(samples, advantages, strict=True):
        outcome = sample_outcome(sample, required=True)
        polar = sample.metadata["polar"]
        polar["training_advantage"] = float(advantage)
        sequence = (sample.metadata.get("frontier_sampling") or {}).get("selection_sequence")
        if sequence is not None:
            sequences.add(int(sequence))
        key = (sample.group_index, sample.index, polar["session_id"])
        row = episodes.setdefault(key, {"session_id": polar["session_id"], "kind": outcome["kind"],
            "advantage": float(advantage), "training_reward": outcome["training_reward"], "trainable_tokens": 0})
        if not getattr(sample, "remove_sample", False):
            row["trainable_tokens"] += sum(sample.loss_mask or [])
    rollout_id = next(iter(sequences)) if len(sequences) == 1 else None
    metrics = {}
    for kind in {row["kind"] for row in episodes.values()}:
        rows = [row for row in episodes.values() if row["kind"] == kind]
        vals = [row["advantage"] for row in rows]
        prefix = f"polar/outcome/{kind}/advantage"
        metrics[prefix + "_mean"] = sum(vals) / len(vals)
        metrics[prefix + "_min"] = min(vals)
        metrics[prefix + "_max"] = max(vals)
        metrics[prefix + "_negative_token_count"] = float(sum(row["trainable_tokens"] for row in rows if row["advantage"] < 0))
    append_lightweight_debug({"record_type": "outcome_advantages", "component": "reward_post_process",
        "rollout_id": rollout_id, "policy": getattr(args, "polar_model_failure_policy", POLICY), "episodes": list(episodes.values()), "metrics": metrics})
    if rollout_id is not None and (getattr(args, "use_wandb", False) or getattr(args, "use_tensorboard", False)):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step
        metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
        logging_utils.log(args, metrics, step_key="rollout/step")


def _is_failed_trajectory(sample: Any) -> bool:
    """Exclude by explicit outcome eligibility, or legacy error status."""
    outcome = sample_outcome(sample)
    if outcome is not None:
        # A token-drop placeholder is not a gradient-bearing negative sample.
        return bool(getattr(sample, "remove_sample", False)) or not outcome["training_eligible"]
    status = getattr(sample, "status", None)
    name = getattr(status, "name", None) or str(status).rsplit(".", 1)[-1]
    return name.upper() in ("FAILED", "ABORTED")
