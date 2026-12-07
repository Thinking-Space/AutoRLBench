from __future__ import annotations

import asyncio

import pytest

from polar.agent.models import AgentSpec
from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import SessionContext, TaskRequest
from polar.rollout.pipeline import Pipeline


def _request(*, timeout_seconds: float = 0.05) -> TaskRequest:
    return TaskRequest(
        task_id="task-timeout",
        instruction="exercise timeout semantics",
        timeout_seconds=timeout_seconds,
        agent=AgentSpec(import_path="tests.fake:Agent"),
    )


@pytest.mark.asyncio
async def test_pre_dispatch_queue_time_does_not_consume_execution_timeout() -> None:
    """A session waiting for any gateway slot must not fail its execution budget."""

    pipeline = Pipeline(
        callback_url="http://rollout.invalid/callbacks/session_result",
        save_dir=None,
        scheduler=NodeScheduler(),
        dispatch_poll_interval_seconds=0.01,
    )
    await pipeline.start()
    session = SessionContext(
        session_id="sk-test-no-node",
        task_id="task-timeout",
        request=_request(timeout_seconds=0.05),
    )
    dispatch_task = asyncio.create_task(pipeline._dispatch_session(session))
    try:
        await asyncio.sleep(0.15)
        assert not dispatch_task.done()
        assert session.node_id is None
    finally:
        dispatch_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dispatch_task
        await pipeline.close()
