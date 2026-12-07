from __future__ import annotations

import asyncio
import threading

from slime_cua.polar.osworld_runtime import OSWorldRuntime


def _runtime_with_summary(summary: dict) -> OSWorldRuntime:
    runtime = object.__new__(OSWorldRuntime)
    runtime.session_id = "sk-test"
    runtime.last_agent_error = None
    runtime._cancel_requested = False
    runtime._cancel_event = threading.Event()
    runtime._agent_deadline_monotonic = None
    runtime._current_step_deadline_monotonic = None
    runtime._run_agent_loop_sync = lambda _env, _deadline: summary
    return runtime


def test_abnormal_agent_end_is_reported_as_failed_exec() -> None:
    runtime = _runtime_with_summary(
        {"steps": 7, "done": False, "end_reason": "empty_actions"}
    )

    result = asyncio.run(runtime._run_agent_exec({}, timeout_sec=None))

    assert result.return_code == 1
    assert result.stdout is not None
    assert '"end_reason": "empty_actions"' in result.stdout
    assert result.stderr == (
        "end_reason=empty_actions steps=7 empty_action_resamples=0 session=sk-test"
    )


def test_abnormal_agent_end_reports_resample_tally() -> None:
    runtime = _runtime_with_summary(
        {
            "steps": 7,
            "done": False,
            "end_reason": "empty_actions",
            "empty_action_resamples": 5,
        }
    )

    result = asyncio.run(runtime._run_agent_exec({}, timeout_sec=None))

    assert result.stderr == (
        "end_reason=empty_actions steps=7 empty_action_resamples=5 session=sk-test"
    )


def test_normal_agent_end_remains_successful_exec() -> None:
    runtime = _runtime_with_summary(
        {"steps": 50, "done": False, "end_reason": "max_steps"}
    )

    result = asyncio.run(runtime._run_agent_exec({}, timeout_sec=None))

    assert result.return_code == 0
    assert result.stderr is None


def test_agent_exception_exposes_structured_end_reason() -> None:
    runtime = _runtime_with_summary({})
    runtime.last_agent_error = {
        "error_type": "RuntimeError",
        "error": "boom",
        "gui_step_index": 3,
    }

    def raise_error(_env, _deadline):
        raise RuntimeError("boom")

    runtime._run_agent_loop_sync = raise_error

    result = asyncio.run(runtime._run_agent_exec({}, timeout_sec=None))

    assert result.return_code == 1
    assert result.stderr == "end_reason=exception RuntimeError: boom (gui_step_index=3)"
