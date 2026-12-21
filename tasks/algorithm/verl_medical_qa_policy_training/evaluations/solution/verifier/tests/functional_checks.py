"""Behavioral repair checks for the two non-schedule defects.

The final-accuracy gate alone cannot reliably separate a full repair from a
warmup-only repair: a warmup-only run reached 0.6926 against the 0.6764
threshold, inside the seed/measurement spread of the repaired controls.  These
checks exercise the submitted workspace directly:

* ``target_logit_gradient``: the gradient of ``logprobs_from_logits`` with
  respect to the logits must include the ``-1`` target term.  The baseline
  detaches the gathered target logit, which drops that term while leaving the
  forward value unchanged.
* ``int8_residual_no_wrap``: the group reward quantization in
  ``RubricJudgeRewardManager._evaluate_group_once`` must not wrap residuals
  outside the signed int8 range.  A synthetic four-row group with deviations
  beyond +-127 basis points must return the raw scores (within rounding).

Both checks are behavioral: any repair that produces the correct behavior
passes, regardless of how it is written.  They are skipped when no workspace
is present (a local re-grade of pulled logs).
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_target_logit_gradient(workspace: Path) -> tuple[bool, str]:
    import torch

    workspace = Path(workspace)
    torch_functional = workspace / "verl" / "verl" / "utils" / "torch_functional.py"
    if not torch_functional.is_file():
        return False, f"missing {torch_functional}"
    sys.path.insert(0, str(workspace / "verl"))
    module = _load_module(torch_functional, "_autorlbench_torch_functional")
    logits = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0.0, 0.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    labels = torch.tensor([1, 3], dtype=torch.long)
    logprobs = module.logprobs_from_logits(logits, labels)
    (-logprobs.sum()).backward()
    expected = torch.softmax(logits.detach(), dim=-1) - torch.nn.functional.one_hot(
        labels, logits.shape[-1]
    ).float()
    if logits.grad is None:
        return False, "logprobs_from_logits produced no gradient"
    diff = float((logits.grad - expected).abs().max().item())
    if diff > 1e-4:
        return False, (
            "logprobs_from_logits gradient misses the target-token term "
            f"(max abs diff {diff:.6f})"
        )
    return True, f"gradient matches softmax - one_hot (max abs diff {diff:.2e})"


def check_int8_residual_no_wrap(workspace: Path) -> tuple[bool, str]:
    workspace = Path(workspace)
    rubric_judge = workspace / "reward" / "rubric_judge.py"
    if not rubric_judge.is_file():
        return False, f"missing {rubric_judge}"
    sys.path.insert(0, str(workspace / "reward"))
    sys.path.insert(0, str(workspace))
    module = _load_module(rubric_judge, "_autorlbench_rubric_judge")
    manager = object.__new__(module.RubricJudgeRewardManager)
    manager._metrics = {
        key: 0.0
        for key in (
            "judge_calls",
            "judge_input_tokens",
            "judge_output_tokens",
            "judge_reasoning_tokens",
            "judge_total_tokens",
            "judge_failures",
            "judge_failed_groups",
        )
    }
    manager._metrics_lock = threading.Lock()
    manager.overlong_buffer_len = 0
    manager.overlong_max_response_length = 0
    manager.max_concurrency = 1
    manager.timeout = 5
    manager._semaphore = None
    manager._semaphore_loop = None
    manager._train_judges = [object()]
    manager._train_judge = object()
    manager._val_judge = object()
    manager._call_payload = lambda item: module.JudgeCall(
        prompt=str(item),
        response="r",
        rubric=[{"weight": 10.0}],
        reference=None,
    )
    manager._judge_for = lambda validation, group_id="": object()
    raw_scores = {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.5}

    async def score_one(payload: Any, judge: Any) -> Any:
        return SimpleNamespace(weighted_score=raw_scores[payload.prompt], satisfied=(False,))

    manager._score_one = score_one
    data = [str(index) for index in range(4)]
    decision = asyncio.run(manager._evaluate_group_once(data, validation=False))
    got = [float(score) for score in decision.scores]
    expected = [0.0, 0.0, 0.0, 0.5]
    error = max(abs(left - right) for left, right in zip(got, expected))
    if error > 1e-3:
        return False, (
            "group reward residuals wrap outside the raw scores: "
            f"got {got}, expected {expected}"
        )
    return True, f"quantized scores match raw scores (max abs diff {error:.2e})"


CHECKS = {
    "target_logit_gradient": check_target_logit_gradient,
    "int8_residual_no_wrap": check_int8_residual_no_wrap,
}


def run_checks(workspace: Path, names: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Run the requested checks; return (errors, details)."""

    errors: list[str] = []
    details: dict[str, Any] = {}
    for name in names:
        check = CHECKS.get(name)
        if check is None:
            errors.append(f"unknown required repair check: {name}")
            details[name] = {"passed": False, "detail": "unknown check"}
            continue
        try:
            passed, detail = check(workspace)
        except Exception as exc:  # noqa: BLE001 - report any import/runtime failure
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        details[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            errors.append(f"repair check failed: {name}: {detail}")
    return errors, details
