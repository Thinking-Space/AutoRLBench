"""Pure CPU contract for opt-in success-termination-gated OSWorld scoring.

This changes evaluator admission, not the parser, actions, loss or budget bonus.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

OPTION = "require_success_termination_for_eval"
CONTRACT = 1
COEFFICIENT = "non_success_termination_reward_coefficient"
DISCOUNT_CONTRACT = 1


def reward_coefficient(value: Any = 0.5) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{COEFFICIENT} must be a finite number in [0, 1]")
    return float(value)
SKIP_REASON = "no_executed_success_termination"


def gate_enabled(value: Any = False) -> bool:
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {
        "true", "false", "1", "0", "yes", "no", "on", "off"
    }:
        return value.strip().lower() in {"true", "1", "yes", "on"}
    raise ValueError(f"{OPTION} must be an explicit boolean")


def success_receipt(response, parse_metadata, action_results, *, step: int):
    return _termination_receipt(response, parse_metadata, action_results, step=step, status="success", action="DONE")


def failure_receipt(response, parse_metadata, action_results, *, step: int):
    """Legitimate executed failure, including accepted multi-action responses.

    This is mirror exemption evidence, NOT the existing single-call budget bonus.
    """
    return _termination_receipt(response, parse_metadata, action_results, step=step, status="failure", action="FAIL")


def _termination_receipt(response, parse_metadata, action_results, *, step: int, status: str, action: str):
    """Require first terminal declaration + accepted parse + actual terminal ACK.

    Follow the existing computer_use parser's default status=success, but never
    accept an unknown status merely because that parser maps non-failure to DONE.
    A word in reasoning, Bash, or a rejected/unexecuted action is not evidence.
    """
    if (parse_metadata.get("format_parse_status") != "ok"
            or parse_metadata.get("format_broken") is not False
            or parse_metadata.get("format_error_discarded") is True
            or parse_metadata.get("format_error_exhausted") is True
            or parse_metadata.get("format_accepted_action_count", 1) == 0):
        return None
    declared = False
    for text in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", response or "", re.DOTALL):
        try:
            call = json.loads(text)
        except (ValueError, TypeError):
            continue
        if not isinstance(call, dict) or call.get("name") != "computer_use":
            continue
        args = call.get("arguments")
        if isinstance(args, dict) and args.get("action") == "terminate":
            # The executor stops at the FIRST terminal action. A later success
            # cannot legitimize an earlier unknown-status DONE (or FAIL).
            declared = str(args.get("status") or "success").lower() == status
            break
    if not declared or not action_results:
        return None
    final = action_results[-1]
    if (final.get("action") != action or final.get("done") is not True
            or (final.get("info") or {}).get("gui_action_failed")
            or any(a.get("action") in ("DONE", "FAIL") for a in action_results[:-1])):
        return None
    return {"version": CONTRACT, "step": step, "action": action,
            "format_valid": True, "executed": True, "done": True}


def valid_success_receipt(receipt: Any) -> bool:
    return _valid_termination_receipt(receipt, "DONE")


def valid_failure_receipt(receipt: Any) -> bool:
    return _valid_termination_receipt(receipt, "FAIL")


def _valid_termination_receipt(receipt: Any, action: str) -> bool:
    return (isinstance(receipt, dict)
            and type(receipt.get("version")) is int and receipt["version"] == CONTRACT
            and type(receipt.get("step")) is int and receipt["step"] > 0
            and receipt.get("action") == action
            and all(receipt.get(k) is True for k in ("format_valid", "executed", "done")))


def validate_evaluation_metadata(evaluation: dict) -> dict:
    """Preserve old receipts; reject malformed new receipts rather than train on them."""
    keys = {"evaluation_gate_contract", OPTION, "evaluation_skipped", "evaluator_invoked"}
    if not keys.intersection(evaluation):
        if any(k in evaluation for k in ("termination_discount_contract", COEFFICIENT,
                                         "non_success_discount_applied", "pre_discount_evaluator_score")):
            raise ValueError("discount receipt requires evaluation provenance")
        return {}
    if (not keys.issubset(evaluation)
            or type(evaluation["evaluation_gate_contract"]) is not int
            or evaluation["evaluation_gate_contract"] != CONTRACT
            or any(type(evaluation[k]) is not bool for k in (OPTION, "evaluation_skipped", "evaluator_invoked"))):
        raise ValueError("invalid success evaluation gate receipt")
    enabled, skipped, invoked = (evaluation[k] for k in (OPTION, "evaluation_skipped", "evaluator_invoked"))
    if skipped:
        if (not enabled or invoked or evaluation.get("evaluation_skip_reason") != SKIP_REASON
                or type(evaluation.get("outcome_reward")) not in (int, float)
                or evaluation["outcome_reward"] != 0
                or evaluation.get("success_termination") is not None):
            raise ValueError("invalid skipped success evaluation reward")
    elif not invoked or (enabled and not valid_success_receipt(evaluation.get("success_termination"))):
        raise ValueError("gated evaluation requires executed success receipt")
    result = {k: evaluation[k] for k in keys}
    discount_keys = {"termination_discount_contract", COEFFICIENT,
                     "non_success_discount_applied", "pre_discount_evaluator_score"}
    if discount_keys.intersection(evaluation):
        if (not discount_keys.issubset(evaluation)
                or type(evaluation["termination_discount_contract"]) is not int
                or evaluation["termination_discount_contract"] != DISCOUNT_CONTRACT
                or type(evaluation["non_success_discount_applied"]) is not bool):
            raise ValueError("invalid termination discount receipt")
        coefficient = reward_coefficient(evaluation[COEFFICIENT])
        applied = evaluation["non_success_discount_applied"]
        before = evaluation["pre_discount_evaluator_score"]
        if skipped:
            if before is not None or applied:
                raise ValueError("skipped evaluation cannot have a pre-discount score")
        else:
            before = reward_coefficient(before)
            success = evaluation.get("success_termination")
            if success is not None and not valid_success_receipt(success):
                raise ValueError("invalid discount success receipt")
            if applied != (not enabled and success is None):
                raise ValueError("termination discount eligibility mismatch")
            expected = before * coefficient if applied else before
            actual = evaluation.get("outcome_reward")
            if type(actual) not in (int, float) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError("termination discount score mismatch")
        result.update({k: evaluation[k] for k in discount_keys})
    return result


def configured_gate(config: dict, request: str = "") -> bool:
    """Launcher check: explicit env intent cannot silently vanish in old YAML."""
    spec = (config.get("polar_task_template") or {}).get("evaluator") or {}
    enabled = gate_enabled((spec.get("config") or {}).get(OPTION, False))
    if request.strip() and gate_enabled(request) != enabled:
        raise ValueError("final YAML success evaluation gate differs from requested mode")
    if enabled and (spec.get("strategy") != "slime_cua.polar.osworld_evaluator:OSWorldEvaluator"
                    or spec.get("refresh_runtime", False) is not False):
        raise ValueError("success evaluation gate requires OSWorldEvaluator and the live runtime")
    return enabled


def configured_coefficient(config: dict, request: str = "") -> float:
    """Validate final YAML and explicit env intent, including frozen templates."""
    import yaml
    spec = (config.get("polar_task_template") or {}).get("evaluator") or {}
    options = spec.get("config") or {}
    actual = reward_coefficient(options.get(COEFFICIENT, 0.5))
    if request.strip() and reward_coefficient(yaml.safe_load(request)) != actual:
        raise ValueError("final YAML non-success coefficient differs from requested value")
    if (COEFFICIENT in options or request.strip() or (actual != 1.0 and spec.get("strategy") == "slime_cua.polar.osworld_evaluator:OSWorldEvaluator")) and (
            spec.get("strategy") != "slime_cua.polar.osworld_evaluator:OSWorldEvaluator"
            or spec.get("refresh_runtime", False) is not False):
        raise ValueError("non-success coefficient requires OSWorldEvaluator and the live runtime")
    return actual
