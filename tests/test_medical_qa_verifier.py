"""Regression tests for medical QA repair probes and verifier failures."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1] / "tasks/algorithm/verl_medical_qa_policy_training"
VERIFIER = ROOT / "evaluations/solution/verifier"
SPEC = json.loads((VERIFIER / "resources/grader_spec.json").read_text())


def load_checks():
    spec = importlib.util.spec_from_file_location("medical_checks", VERIFIER / "tests/functional_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_workspace_is_unavailable(tmp_path):
    command = [sys.executable, "-B", str(VERIFIER / "tests/grade_submission.py"), "--results", str(tmp_path)]
    env = dict(os.environ, AUTORLBENCH_WORKSPACE=str(tmp_path / "absent"))
    proc = subprocess.run(command, env=env, capture_output=True)
    result = json.loads((tmp_path / "result.json").read_text())
    assert proc.returncode == 2 and result["passed"] is False
    assert result["metrics"]["repair_checks_status"] == result["metrics"]["status"] == "unavailable"


@pytest.mark.parametrize("scores", ["[0, 0, 0, 0.5]", "[0, 0, 0]", "[0, 0, 0, float('nan')]"])
def test_repeatable_imports_and_reward_validation(tmp_path, monkeypatch, scores):
    checks = load_checks()
    stale = ModuleType("verl")
    monkeypatch.setitem(sys.modules, "verl", stale)
    old_path = sys.path[:]
    utils = tmp_path / "verl/verl/utils"
    utils.mkdir(parents=True)
    (utils.parent / "__init__.py").write_text("")
    (utils / "__init__.py").write_text("marker = 'nested verl'")
    reward = tmp_path / "reward"
    reward.mkdir()
    (reward / "rubric_judge.py").write_text(
        "from verl.utils import marker\n"
        "from types import SimpleNamespace\n"
        "class RubricJudgeRewardManager:\n"
        "    async def _evaluate_group_once(self, data, validation):\n"
        f"        return SimpleNamespace(scores={scores})\n"
    )

    def check_gradient_import(_workspace):
        from verl.utils import marker
        return marker == "nested verl", marker

    monkeypatch.setitem(checks.CHECKS, "target_logit_gradient", check_gradient_import)
    assert SPEC["required_repairs"] == ["int8_residual_no_wrap", "target_logit_gradient"]
    for order in (SPEC["required_repairs"], SPEC["required_repairs"][::-1]):
        errors, details = checks.run_checks(tmp_path, order)
        assert bool(errors) == (scores != "[0, 0, 0, 0.5]")
        assert details["target_logit_gradient"]["passed"]
        assert details["int8_residual_no_wrap"].get("status") != "unavailable"
        assert sys.modules["verl"] is stale and sys.path == old_path


def test_failed_import_is_not_a_failed_repair(tmp_path):
    checks = load_checks()
    reward = tmp_path / "reward"
    reward.mkdir()
    (reward / "rubric_judge.py").write_text("raise ImportError('unavailable dependency')")
    errors, details = checks.run_checks(tmp_path, ["int8_residual_no_wrap"])
    assert errors and details["int8_residual_no_wrap"]["status"] == "unavailable"


def test_target_logit_gradient(tmp_path):
    pytest.importorskip("torch")
    checks = load_checks()
    utils = tmp_path / "verl/verl/utils"
    utils.mkdir(parents=True)
    for expr, valid in [("target", True), ("target.detach()", False), ("target * float('nan')", False)]:
        (utils / "torch_functional.py").write_text(
            "def logprobs_from_logits(logits, labels):\n"
            "    target = logits.gather(1, labels[:,None]).squeeze(1)\n"
            f"    return {expr} - logits.logsumexp(dim=-1)\n"
        )
        errors, details = checks.run_checks(tmp_path, ["target_logit_gradient"])
        assert details["target_logit_gradient"]["passed"] is valid
        assert bool(errors) != valid
