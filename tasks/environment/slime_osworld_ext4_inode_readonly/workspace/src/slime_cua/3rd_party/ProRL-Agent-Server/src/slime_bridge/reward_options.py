"""Independent reward options and checkpoint-specific, non-retroactive migration.

No sampler state is rewritten. The established frozen baseline name/cap stays v1.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any

from slime_bridge.evaluation_gate import (
    COEFFICIENT, OPTION, configured_coefficient, configured_gate, gate_enabled,
    reward_coefficient, validate_evaluation_metadata,
)
from slime_bridge.outcome import OutcomeContractError

MIRROR = "polar_step50_nonfailure_terminal_zero"
MIGRATION = "polar_termination_reward_options_migration"
KEY = "termination_reward_options_contract"
HISTORY = "termination_reward_options_migrations"
STRATEGY = "slime_cua.polar.osworld_evaluator:OSWorldEvaluator"


def mirror_enabled(args: Any) -> bool:
    from slime_bridge.budget_terminal import FROZEN, configured_mode
    enabled = gate_enabled(getattr(args, MIRROR, False))
    if enabled and configured_mode(args) != FROZEN:
        raise OutcomeContractError(f"{MIRROR} requires budget_split_grpo_v3 + frozen_task_baseline_v1")
    return enabled


def configured_options(config: dict, coefficient_request: str = "", mirror_request: str = "",
                       migration_request: str = "") -> dict:
    import yaml
    configured_gate(config)
    configured_coefficient(config, coefficient_request)
    actual = mirror_enabled(SimpleNamespace(**config))
    if mirror_request.strip() and gate_enabled(mirror_request) != actual:
        raise OutcomeContractError("final YAML step50 terminal zero differs from requested value")
    if migration_request.strip() and yaml.safe_load(migration_request) != config.get(MIGRATION):
        raise OutcomeContractError("final YAML termination reward migration differs from requested value")
    validate_migration(config.get(MIGRATION))
    return contract(SimpleNamespace(**config))


def contract(args: Any) -> dict:
    template = getattr(args, "polar_task_template", None) or {}
    config = {"polar_task_template": template}
    evaluator = template.get("evaluator") or {}
    # Other evaluators do not implement this coefficient; don't manufacture a
    # scoring change for generic/historical non-OSWorld sampling paths.
    gate = configured_gate(config)
    coefficient = configured_coefficient(config) if evaluator.get("strategy") == STRATEGY else 1.0
    return {"version": 1, OPTION: gate, COEFFICIENT: coefficient,
            MIRROR: mirror_enabled(args)}


def legacy_contract() -> dict:
    return {"version": 1, OPTION: False, COEFFICIENT: 1.0, MIRROR: False}


def _validate_contract(value: Any) -> None:
    if (type(value) is not dict or set(value) != set(legacy_contract())
            or type(value["version"]) is not int or value["version"] != 1
            or type(value[OPTION]) is not bool or type(value[MIRROR]) is not bool):
        raise OutcomeContractError("invalid termination reward options checkpoint contract")
    reward_coefficient(value[COEFFICIENT])


def validate_migration(spec: Any) -> None:
    if spec is None:
        return
    if type(spec) is not dict or set(spec) != {"from", "to", "checkpoint_rollout_id"}:
        raise OutcomeContractError("invalid termination reward options migration")
    _validate_contract(spec["from"])
    _validate_contract(spec["to"])
    if (type(spec["checkpoint_rollout_id"]) is not int
            or spec["checkpoint_rollout_id"] < 0):
        raise OutcomeContractError("termination reward options migration requires an exact checkpoint label")


def restore_contract(args: Any, saved: dict, rollout_id: int | None) -> list:
    requested = contract(args)
    spec = getattr(args, MIGRATION, None)
    validate_migration(spec)
    legacy_osworld = KEY not in saved and ((getattr(args, "polar_task_template", None) or {}).get("evaluator") or {}).get("strategy") == STRATEGY
    if legacy_osworld:
        # Older checkpoints did NOT save the gate. Never infer gate=false:
        # require the operator to attest its historical value at this label.
        if (spec is None or spec["from"][COEFFICIENT] != 1.0 or spec["from"][MIRROR] is not False):
            raise OutcomeContractError("legacy checkpoint has unknown evaluator gate; declare historical gate with coefficient 1 and mirror false in checkpoint-specific migration")
        previous = spec["from"]
    else:
        previous = saved.get(KEY, legacy_contract())
    _validate_contract(previous)
    history = saved.get(HISTORY, [])
    if type(history) is not list or (KEY not in saved and history):
        raise OutcomeContractError("invalid termination reward options migration history")
    for event in history:
        if type(event) is not dict or set(event) != {"from", "to", "checkpoint_rollout_id", "legacy_checkpoint", "historical_ema_recomputed"}:
            raise OutcomeContractError("invalid termination reward options migration event")
        validate_migration({k: event[k] for k in ("from", "to", "checkpoint_rollout_id")})
        if type(event["legacy_checkpoint"]) is not bool or event["historical_ema_recomputed"] is not False:
            raise OutcomeContractError("invalid termination reward options migration evidence")
    if previous != requested or legacy_osworld:
        if (spec is None or spec["from"] != previous or spec["to"] != requested
                or type(rollout_id) is not int or spec["checkpoint_rollout_id"] != rollout_id):
            raise OutcomeContractError("termination reward options changed without matching checkpoint-specific migration")
        history = [*history, {**spec, "legacy_checkpoint": KEY not in saved,
                              "historical_ema_recomputed": False}]
    return copy.deepcopy(history)


def validate_sample_options(args: Any, outcome: dict) -> None:
    """Reject stale evaluators or mismatched worker config before feedback."""
    evaluator = ((getattr(args, "polar_task_template", None) or {}).get("evaluator") or {})
    if evaluator.get("strategy") != STRATEGY or not outcome["training_eligible"]:
        return
    requested = contract(args)
    if "evaluation_gate_contract" in outcome:
        if outcome[OPTION] != requested[OPTION]:
            raise OutcomeContractError("sample evaluator gate differs from requested config")
    elif requested[OPTION]:
        raise OutcomeContractError("sample requires updated success evaluation gate receipt")
    if "termination_discount_contract" in outcome:
        if outcome[COEFFICIENT] != requested[COEFFICIENT]:
            raise OutcomeContractError("sample coefficient differs from requested config")
    elif not requested[OPTION] and requested[COEFFICIENT] != 1.0:
        raise OutcomeContractError("sample requires updated termination discount receipt")


def validate_unversioned_sample_options(args: Any, sample: Any, raw_reward: float) -> None:
    """The evaluator options also apply with the model-failure policy disabled.

    Read retained trajectory evaluation provenance, not a fabricated outcome.
    Unknown/error samples without usable evaluation retain their exclusion path.
    """
    evaluator = ((getattr(args, "polar_task_template", None) or {}).get("evaluator") or {})
    if evaluator.get("strategy") != STRATEGY:
        return
    polar = (getattr(sample, "metadata", None) or {}).get("polar") or {}
    trajectory = polar.get("trajectory_metadata") or {}
    evaluation = trajectory.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        raise OutcomeContractError("invalid unversioned evaluator metadata")
    score = evaluation.get("outcome_reward")
    status = str(getattr(sample.status, "name", sample.status)).rsplit(".", 1)[-1].upper()
    usable_evaluation = (score is not None and not evaluation.get("error") and not evaluation.get("skipped")
                         and not trajectory.get("evaluation_error") and not trajectory.get("evaluation_missing_reason"))
    if status in {"FAILED", "ABORTED"} and not usable_evaluation:
        return
    try:
        receipt = validate_evaluation_metadata(evaluation)
        if score is not None:
            score = reward_coefficient(score)
            if not math.isclose(raw_reward, score, rel_tol=0, abs_tol=1e-6):
                raise ValueError("sample reward differs from final evaluator score")
    except ValueError as exc:
        raise OutcomeContractError(str(exc)) from exc
    validate_sample_options(args, {**receipt, "training_eligible": True})
