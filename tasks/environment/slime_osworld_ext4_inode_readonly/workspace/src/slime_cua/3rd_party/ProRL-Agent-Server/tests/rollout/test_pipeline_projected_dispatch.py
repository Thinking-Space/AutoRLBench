"""Pipeline <-> scheduler reservation lifecycle; MockTransport only, no network."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from polar.agent.models import AgentSpec
from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import NodeRegistrationRequest, SessionContext, TaskRequest
from polar.rollout.pipeline import Pipeline


def _scheduler(mode: str) -> NodeScheduler:
    scheduler = NodeScheduler(mode=mode, decision_log_per_second=0, summary_interval_seconds=0)
    scheduler.register_node(
        NodeRegistrationRequest(
            node_id="node-a", gateway_url="http://node-a", max_init_workers=4,
            max_run_workers=16, max_postrun_workers=8, ready_buffer_target=0,
        )
    )
    return scheduler


def _session(session_id: str = "sk-polar-1") -> SessionContext:
    request = TaskRequest(
        task_id="task-1", instruction="noop", timeout_seconds=60,
        agent=AgentSpec(import_path="tests.fake:Agent"),
    )
    return SessionContext(session_id=session_id, task_id="task-1", request=request)


async def _dispatch(scheduler, handler, session=None):
    pipeline = Pipeline(
        callback_url="http://callback.invalid", save_dir=None, scheduler=scheduler,
        dispatch_poll_interval_seconds=0.001,
    )
    pipeline._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        return await pipeline._dispatch_session(session or _session())
    finally:
        await pipeline._client.aclose()


def _pending(scheduler):
    return {
        token: reservation.state
        for token, reservation in scheduler._nodes["node-a"].projected_pending.items()
    }


def test_projected_success_confirms_reservation_until_heartbeat_reflects_it() -> None:
    scheduler = _scheduler("projected")

    async def handler(request):
        assert request.method == "POST"
        return httpx.Response(200, json={"session_id": "sk-polar-1"})

    asyncio.run(_dispatch(scheduler, handler))
    assert _pending(scheduler) == {"sk-polar-1": "accepted"}
    assert scheduler.get_node("node-a").dispatch_reservations == 1


def test_legacy_success_keeps_historical_reservation_semantics() -> None:
    scheduler = _scheduler("legacy")

    async def handler(request):
        return httpx.Response(200, json={})

    asyncio.run(_dispatch(scheduler, handler))
    # Legacy never settles on success; only the next heartbeat zeroes it.
    assert scheduler.get_node("node-a").dispatch_reservations == 1
    assert _pending(scheduler) == {}


@pytest.mark.parametrize("mode", ["legacy", "projected"])
def test_failed_attempt_releases_then_retry_is_counted_once(mode) -> None:
    scheduler = _scheduler(mode)
    calls = []

    async def handler(request):
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(404)
        if calls.count("POST") == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={})

    asyncio.run(_dispatch(scheduler, handler))
    assert calls == ["POST", "GET", "POST"]
    assert scheduler.get_node("node-a").dispatch_reservations == 1
    if mode == "projected":
        assert _pending(scheduler) == {"sk-polar-1": "accepted"}


def test_projected_duplicate_accept_confirms() -> None:
    scheduler = _scheduler("projected")

    async def handler(request):
        if request.method == "POST":
            return httpx.Response(409)
        return httpx.Response(200, json={"task_id": "task-1", "status": "REGISTERED"})

    asyncio.run(_dispatch(scheduler, handler))
    assert _pending(scheduler) == {"sk-polar-1": "accepted"}


def test_projected_cancellation_mid_post_releases_reservation() -> None:
    scheduler = _scheduler("projected")
    entered = asyncio.Event()

    async def scenario():
        async def handler(request):
            entered.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(_dispatch(scheduler, handler))
        await entered.wait()
        assert _pending(scheduler) == {"sk-polar-1": "reserved"}
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert _pending(scheduler) == {}
    assert scheduler.get_node("node-a").dispatch_reservations == 0


def test_projected_waiters_dispatch_once_capacity_frees() -> None:
    """Overflow waits centrally (no node binding) and binds when a slot frees."""

    scheduler = NodeScheduler(
        mode="projected", projected_extra_admission=0,
        decision_log_per_second=0, summary_interval_seconds=0,
    )
    scheduler.register_node(
        NodeRegistrationRequest(
            node_id="node-a", gateway_url="http://node-a", max_init_workers=1,
            max_run_workers=1, max_postrun_workers=1, ready_buffer_target=0,
        )
    )

    async def handler(request):
        return httpx.Response(200, json={})

    async def scenario():
        await _dispatch(scheduler, handler, _session("first"))
        waiting = _session("second")
        task = asyncio.create_task(_dispatch(scheduler, handler, waiting))
        await asyncio.sleep(0.05)
        assert not task.done() and waiting.node_id is None
        scheduler.release_reservation("node-a", session_id="first")
        await asyncio.wait_for(task, timeout=2)
        assert waiting.node_id == "node-a"

    asyncio.run(scenario())
    assert _pending(scheduler) == {"second": "accepted"}
