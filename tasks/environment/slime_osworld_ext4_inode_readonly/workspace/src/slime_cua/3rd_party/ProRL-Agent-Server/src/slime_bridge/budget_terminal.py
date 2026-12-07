"""Versioned budget-terminal advantage options; CPU-only, no trainer imports.

The legacy two-baseline recipe stays the default. Frozen-task v1 fixes score=1,
cap=3 and the original GRPO epsilon; the saved contract records the actual cap.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any

from slime_bridge.outcome import BUDGET_SPLIT_POLICY, DISABLED, OutcomeContractError

LEGACY = "two_group_baselines"
FROZEN = "frozen_task_baseline_v1"
MODE_ARG = "polar_budget_terminal_advantage_mode"
MIGRATION_ARG = "polar_budget_terminal_advantage_migration"
EXPECTED_MODE_ENV = "SLIME_CUA_EXPECTED_BUDGET_TERMINAL_ADVANTAGE_MODE"
EPSILON = 1e-6
TERMINAL_REWARD = 1.0
ADVANTAGE_CAP = 3.0
FRONTIER_SOURCE = "slime_bridge.data_source.FrontierSamplingRolloutDataSourceWithBuffer"


def resolve_mode(policy: str, mode: Any = LEGACY, reward: Any = 0.5) -> str:
    if type(mode) is not str or mode not in {LEGACY, FROZEN}:
        raise OutcomeContractError("unknown budget terminal advantage mode")
    if mode == FROZEN:
        if policy != BUDGET_SPLIT_POLICY:
            raise OutcomeContractError("frozen task baseline requires budget_split_grpo_v3")
        if type(reward) not in (int, float) or reward != TERMINAL_REWARD:
            raise OutcomeContractError("frozen task baseline requires explicit budget_stop_reward=1.0")
    return mode


def validate_migration(policy: str, spec: Any) -> None:
    if spec is None:
        return
    if policy != BUDGET_SPLIT_POLICY or type(spec) is not dict or set(spec) != {"from", "to", "checkpoint_rollout_id"}:
        raise OutcomeContractError("invalid explicit budget terminal advantage migration")
    if any(type(spec[k]) is not str or spec[k] not in {LEGACY, FROZEN} for k in ("from", "to")):
        raise OutcomeContractError("unknown mode in budget terminal advantage migration")
    if spec["from"] == spec["to"] or type(spec["checkpoint_rollout_id"]) is not int or spec["checkpoint_rollout_id"] < 0:
        raise OutcomeContractError("budget terminal migration requires distinct modes and exact checkpoint label")


def configured_mode(args: Any) -> str:
    policy = getattr(args, "polar_model_failure_policy", DISABLED)
    mode = resolve_mode(policy, getattr(args, MODE_ARG, LEGACY), getattr(args, "polar_budget_stop_reward", 0.5))
    validate_migration(policy, getattr(args, MIGRATION_ARG, None))
    if mode == FROZEN and not _enabled(getattr(args, "frontier_sampling_enabled", False)):
        raise OutcomeContractError("frozen task baseline requires Frontier Sampling with full-state checkpoints")
    expected = os.environ.get(EXPECTED_MODE_ENV)
    if expected is not None and (expected not in {LEGACY, FROZEN} or mode != expected):
        raise OutcomeContractError("final args budget terminal mode differs from launcher-approved mode")
    return mode


def _enabled(value: Any) -> bool:
    return (type(value) is bool and value) or (type(value) is int and value == 1) or (type(value) is str and value.strip().lower() in {"true", "1", "yes", "on"})


def validate_runtime_options(args: Any) -> None:
    if configured_mode(args) == FROZEN:
        if not _enabled(getattr(args, "rollout_global_dataset", False)) or getattr(args, "data_source_path", None) != FRONTIER_SOURCE:
            raise OutcomeContractError("frozen task baseline requires the checkpointed Frontier data source and rollout_global_dataset=true")


def contract(mode: str) -> dict:
    if mode not in {LEGACY, FROZEN}:
        raise OutcomeContractError("unknown budget terminal contract mode")
    base = {"version": 1, "mode": mode}
    if mode == FROZEN:
        base.update(terminal_reward=TERMINAL_REWARD, advantage_cap=ADVANTAGE_CAP,
                    epsilon=EPSILON, min_valid_episodes=2, all_zero_advantage=1.0)
    return base


def restore_contract(args: Any, saved: dict, rollout_id: int | None) -> list:
    """Do not silently reinterpret a legacy checkpoint's training objective."""
    requested = configured_mode(args)
    if getattr(args, "polar_model_failure_policy", DISABLED) != BUDGET_SPLIT_POLICY:
        return []
    key = "budget_terminal_advantage_contract"
    previous_contract = saved.get(key, contract(LEGACY))
    if type(previous_contract) is not dict or type(previous_contract.get("mode")) is not str or previous_contract["mode"] not in {LEGACY, FROZEN}:
        raise OutcomeContractError("invalid checkpoint budget terminal advantage contract")
    previous = previous_contract["mode"]
    # JSON comparison also rejects bools masquerading as numeric constants.
    if json.dumps(previous_contract, sort_keys=True) != json.dumps(contract(previous), sort_keys=True):
        raise OutcomeContractError("unknown checkpoint budget terminal advantage contract")
    history = saved.get("budget_terminal_advantage_migrations", [])
    if type(history) is not list or (key not in saved and history):
        raise OutcomeContractError("invalid checkpoint budget terminal migration history")
    for event in history:
        if type(event) is not dict or set(event) != {"from", "to", "checkpoint_rollout_id", "legacy_checkpoint", "historical_ema_recomputed"}:
            raise OutcomeContractError("invalid checkpoint budget terminal migration event")
        validate_migration(BUDGET_SPLIT_POLICY, {k: event[k] for k in ("from", "to", "checkpoint_rollout_id")})
        if type(event["legacy_checkpoint"]) is not bool or event["historical_ema_recomputed"] is not False:
            raise OutcomeContractError("invalid checkpoint budget terminal migration evidence")
    if previous != requested:
        spec = getattr(args, MIGRATION_ARG, None)
        if spec is None or spec["from"] != previous or spec["to"] != requested or type(rollout_id) is not int or spec["checkpoint_rollout_id"] != rollout_id:
            raise OutcomeContractError("budget terminal mode changed without matching checkpoint-specific migration")
        history = [*history, {**spec, "legacy_checkpoint": key not in saved, "historical_ema_recomputed": False}]
    return copy.deepcopy(history)
