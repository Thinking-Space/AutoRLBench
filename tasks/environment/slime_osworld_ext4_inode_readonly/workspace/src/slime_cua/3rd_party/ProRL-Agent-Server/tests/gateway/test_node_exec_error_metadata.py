from __future__ import annotations

from types import SimpleNamespace

import pytest

from polar.gateway.node import GatewayNodeManager
from polar.runtime.models import ExecInput, ExecResult


class _FailedRuntime:
    async def exec(self, command, *, cwd=None, env=None, timeout_sec=None):
        return ExecResult(
            stdout='{"end_reason": "empty_actions"}',
            stderr="end_reason=empty_actions steps=7 session=sk-test\nextra detail",
            return_code=1,
        )


@pytest.mark.asyncio
async def test_exec_failure_preserves_stderr_detail_and_end_reason(tmp_path) -> None:
    manager = object.__new__(GatewayNodeManager)
    manager._remaining_deadline = lambda _deadline, _source: 30.0
    manager._write_exec_log = lambda *_args, **_kwargs: None
    manager._step_metadata = (
        lambda _log_dir, index, _managed: {"step_index": index}
    )
    managed = SimpleNamespace(session_dir=tmp_path, cancel_requested=False)

    result = await manager._run_exec_inputs(
        _FailedRuntime(),
        [ExecInput(command="run-agent")],
        {},
        managed,
        deadline=None,
        timeout_source="agent_exec_timeout",
    )

    assert result.status == "failed"
    assert result.return_code == 1
    assert result.error == (
        "step 0 exited with code 1: "
        "end_reason=empty_actions steps=7 session=sk-test"
    )
    assert result.metadata == {"step_index": 0, "end_reason": "empty_actions"}
