"""Polar evaluator that scores a live OSWorld runtime with ``env.evaluate()``."""

from __future__ import annotations

from typing import Any

from polar.trajectory.evaluator.base import BaseTrajectoryEvaluator
from polar.trajectory.models import EvalResult, Trajectory
from slime_bridge.evaluation_gate import (
    CONTRACT, OPTION, SKIP_REASON, gate_enabled, valid_success_receipt,
    COEFFICIENT, DISCOUNT_CONTRACT, reward_coefficient,
)


class OSWorldEvaluator(BaseTrajectoryEvaluator):
    """Attach OSWorld outcome reward to a Polar trajectory.

    The evaluator expects ``runtime`` to be
    :class:`slime_cua.polar.osworld_runtime.OSWorldRuntime` (or any object with
    an async ``evaluate_current_task`` method).  This keeps the evaluation on
    the same VM/session that the agent just manipulated.
    """

    def __init__(self, *, wait_seconds: float = 20.0, score_on_error: bool = True,
                 require_success_termination_for_eval: bool = False,
                 non_success_termination_reward_coefficient: float = 0.5) -> None:
        self.wait_seconds = float(wait_seconds)
        self.score_on_error = bool(score_on_error)
        self.require_success_termination_for_eval = gate_enabled(require_success_termination_for_eval)
        self.non_success_termination_reward_coefficient = reward_coefficient(non_success_termination_reward_coefficient)

    async def evaluate(
        self,
        trajectory: Trajectory,
        **runtime_context: Any,
    ) -> EvalResult:
        runtime = runtime_context.get("runtime")
        if runtime is None or not hasattr(runtime, "evaluate_current_task"):
            return EvalResult(
                outcome_reward=0.0,
                metadata={
                    "error": "OSWorldEvaluator requires OSWorldRuntime.evaluate_current_task",
                },
            )

        enabled = self.require_success_termination_for_eval
        summary = getattr(runtime, "last_agent_summary", None) or {}
        receipt = summary.get("success_termination")
        successful = (
            trajectory.status == "COMPLETED"
            and type(summary.get("evaluation_gate_contract")) is int
            and summary["evaluation_gate_contract"] == CONTRACT
            and summary.get("end_reason") == "model_done" and summary.get("done") is True
            and valid_success_receipt(receipt) and type(summary.get("steps")) is int
            and summary["steps"] == receipt["step"]
            and not getattr(runtime, "last_agent_error", None)
        )
        gate_metadata = {"evaluation_gate_contract": CONTRACT, OPTION: enabled,
                         "evaluation_skipped": False, "evaluator_invoked": True}
        coefficient = self.non_success_termination_reward_coefficient
        gate_metadata.update(termination_discount_contract=DISCOUNT_CONTRACT,
                             non_success_termination_reward_coefficient=coefficient,
                             non_success_discount_applied=False,
                             pre_discount_evaluator_score=None)
        if enabled or coefficient != 1.0:
            if (type(getattr(runtime, "evaluation_gate_contract", None)) is not int
                    or runtime.evaluation_gate_contract != CONTRACT):
                raise RuntimeError("termination reward options require updated OSWorldRuntime")
        if enabled:
            if not successful:
                # Intentional protocol zero, not an evaluation failure. Do not use
                # the legacy `skipped` error key: format/budget learning must survive.
                # This returns before eval_wait, postconfig, getters, and metrics.
                return EvalResult(outcome_reward=0.0, metadata={
                    **gate_metadata, "evaluation_skipped": True, "evaluator_invoked": False,
                    "evaluation_skip_reason": SKIP_REASON, "success_termination": None,
                    "osworld_score": 0.0, "task_id": runtime_context.get("task_id"),
                    "session_id": runtime_context.get("session_id"),
                })

        if trajectory.status == "ERROR" and not self.score_on_error:
            return EvalResult(
                outcome_reward=0.0,
                metadata={"skipped": "trajectory status is ERROR"},
            )

        score = reward_coefficient(await runtime.evaluate_current_task(wait_seconds=self.wait_seconds))
        discounted = not enabled and not successful
        final_score = score * coefficient if discounted else score
        gate_metadata.update(non_success_discount_applied=discounted,
                             pre_discount_evaluator_score=score)
        return EvalResult(
            outcome_reward=final_score,
            metadata={
                **gate_metadata,
                "success_termination": receipt if successful else None,
                "osworld_score": final_score,
                "task_id": runtime_context.get("task_id"),
                "session_id": runtime_context.get("session_id"),
            },
        )
