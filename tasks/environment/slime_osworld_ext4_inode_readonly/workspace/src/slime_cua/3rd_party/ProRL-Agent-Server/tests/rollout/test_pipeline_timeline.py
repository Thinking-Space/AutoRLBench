"""Coordinator session timeline log line: additive, never affects results."""

from __future__ import annotations

import asyncio
import logging

import httpx

from polar.agent.models import AgentSpec
from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import (
    NodeRegistrationRequest, SessionContext, SessionResult, TaskRequest,
)
from polar.rollout.pipeline import Pipeline
from polar.trajectory.models import Trajectory


def _pipeline() -> Pipeline:
    scheduler = NodeScheduler(decision_log_per_second=0, summary_interval_seconds=0)
    scheduler.register_node(
        NodeRegistrationRequest(
            node_id="node-a", gateway_url="http://node-a", max_init_workers=4,
            max_run_workers=16, max_postrun_workers=8, ready_buffer_target=0,
        )
    )
    return Pipeline(
        callback_url="http://callback.invalid", save_dir=None, scheduler=scheduler,
        dispatch_poll_interval_seconds=0.001,
    )


def _session() -> SessionContext:
    request = TaskRequest(
        task_id="task-1", instruction="noop", timeout_seconds=60,
        agent=AgentSpec(import_path="tests.fake:Agent"),
    )
    return SessionContext(session_id="sk-polar-1", task_id="task-1", request=request)


def _result(status="TIMEOUT") -> SessionResult:
    return SessionResult(
        session_id="sk-polar-1", task_id="task-1", status=status, node_id="node-a",
        trajectory=Trajectory(status=status, traces=[], metadata={}),
        timing={"register_to_init_queue_ms": 1000.0, "init_ms": 2000.0, "run_ms": 3000.0,
                "postrun_ms": 4000.0},
    )


def _timeline(caplog):
    return [
        record.getMessage() for record in caplog.records
        if record.getMessage().startswith("Rollout session timeline")
    ]


def test_callback_result_logs_one_timeline_line_and_result_is_unchanged(caplog) -> None:
    pipeline = _pipeline()
    expected = _result()

    async def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json={})
        return httpx.Response(404)  # DELETE cleanup

    async def scenario():
        pipeline._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pipeline._started = True
        session = _session()
        task = asyncio.create_task(pipeline._dispatch_and_collect(session, None))
        while not pipeline._pending or session.node_id is None:
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        assert await pipeline.accept_callback_result(expected)
        got = await task
        await pipeline._client.aclose()
        return got

    with caplog.at_level(logging.INFO, logger="polar.rollout.pipeline"):
        got = asyncio.run(scenario())
    assert got == expected
    (line,) = _timeline(caplog)
    assert "result_source=callback" in line and "status=TIMEOUT" in line
    assert "gateway_q_s=1.0 gateway_init_s=2.0 gateway_run_s=3.0 gateway_post_s=4.0" in line
    assert "running_seen_after_accept_s=na" in line and "accepted_at=" in line
    assert "pre_run_unattributed_s=na post_run_unattributed_s=na" in line


def test_timeline_splits_gap_into_pre_and_post_run_parts(caplog) -> None:
    session = _session()
    marks = session.timer._marks
    marks.update({
        "dispatch_started": 100.0, "coordinator_node_acquired": 101.0, "dispatch_finished": 102.0,
        # accept +3s q/init +40s READY wait -> RUNNING seen at 145
        "coordinator_running_seen": 145.0,
        # RUNNING seen +3s run +4s post +20s POST_RUN queue/publication
        "coordinator_result_callback": 172.0,
    })
    with caplog.at_level(logging.INFO, logger="polar.rollout.pipeline"):
        Pipeline._log_session_timeline(session, _result())
    (line,) = _timeline(caplog)
    assert "admission_wait_s=1.0 dispatch_http_s=1.0" in line
    assert "running_seen_after_accept_s=43.0 result_after_accept_s=70.0" in line
    assert "unattributed_s=60.0 pre_run_unattributed_s=40.0 post_run_unattributed_s=20.0" in line


def test_timeline_handles_synthetic_timeout_and_can_be_disabled(caplog, monkeypatch) -> None:
    session = _session()
    session.timer.mark("dispatch", "started")
    session.timer.mark("coordinator_result", "timeout")
    before = session.timer.to_session_timing()
    with caplog.at_level(logging.INFO, logger="polar.rollout.pipeline"):
        Pipeline._log_session_timeline(session, _result())
        monkeypatch.setenv("POLAR_ROLLOUT_SESSION_TIMELINE_LOG", "0")
        Pipeline._log_session_timeline(session, _result())
        # Never raises, even on a malformed result.
        monkeypatch.delenv("POLAR_ROLLOUT_SESSION_TIMELINE_LOG")
        Pipeline._log_session_timeline(session, object())
    (line,) = _timeline(caplog)
    assert "result_source=timeout" in line and "unattributed_s=na" in line
    # New coordinator marks never leak into the public SessionTiming schema.
    assert session.timer.to_session_timing() == before
