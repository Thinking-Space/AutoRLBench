from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "polar" / "run_scalecua_eval.py"
SPEC = importlib.util.spec_from_file_location("run_scalecua_eval", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_manifest_uses_new_id_and_rejects_duplicate(tmp_path: Path) -> None:
    examples = tmp_path / "evaluation_examples" / "examples" / "os"
    examples.mkdir(parents=True)
    config = {"id": "source", "new_id": "source_traj_verify_0", "instruction": "x"}
    (examples / "source_traj_verify_0.json").write_text(json.dumps(config))
    task_list = tmp_path / "tasks.txt"
    task_list.write_text("os:source_traj_verify_0\n")

    rows = MODULE._load_manifest(tmp_path, task_list)

    assert rows[0]["task_key"] == "source_traj_verify_0"


def test_valid_result_requires_real_numeric_evaluation() -> None:
    base = {
        "session_id": "s",
        "status": "COMPLETED",
        "osworld_score": 0.0,
        "evaluation_missing_reason": None,
        "synthetic_result": False,
    }
    assert MODULE._is_valid_result(base)
    assert not MODULE._is_valid_result({**base, "status": "ERROR"})
    assert not MODULE._is_valid_result({**base, "osworld_score": None})
    assert not MODULE._is_valid_result({**base, "synthetic_result": True})
    assert not MODULE._is_valid_result({**base, "evaluation_missing_reason": "failed"})


def test_extracts_score_from_trajectory_metadata() -> None:
    compact = MODULE._evaluation_from_result(
        {
            "session_id": "s",
            "status": "COMPLETED",
            "trajectory": {
                "metadata": {"evaluation": {"osworld_score": 1.0}},
                "traces": [{}, {}],
            },
        }
    )
    assert compact["osworld_score"] == 1.0
    assert compact["trace_count"] == 2
