"""PrioritySlots + oldest-batch-first wiring; MockTransport only, no endpoints."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import slime_bridge.rollout as rollout_module
from polar.rollout.result_transport import pack_session
from polar.rollout.submission import DIGEST_HEADER, SUBMIT_PATH
from slime_bridge import submission
from slime_bridge.config import resolve_polar_slime_config
from slime_bridge.episode_transport import submit_and_collect_episodes
from slime_bridge.priority_gate import PrioritySlots, acquire_slot, make_terminal_gate


def test_contended_slots_go_to_smallest_priority_then_arrival() -> None:
    async def scenario():
        gate = PrioritySlots(1)
        order = []
        await gate.acquire(0)  # hold the only slot

        async def worker(name, priority):
            async with gate.slot(priority):
                order.append(name)
                await asyncio.sleep(0)

        tasks = []
        for name, priority in [("n7a", 7), ("none", None), ("o5a", 5), ("n7b", 7), ("o5b", 5), ("o3", 3)]:
            tasks.append(asyncio.create_task(worker(name, priority)))
            await asyncio.sleep(0)
        assert gate.waiting() == 6
        gate.release()
        await asyncio.gather(*tasks)
        assert order == ["o3", "o5a", "o5b", "n7a", "n7b", "none"]
        assert gate.available == 1
    asyncio.run(scenario())


def test_released_slot_is_handed_off_so_newcomers_cannot_barge() -> None:
    async def scenario():
        gate = PrioritySlots(1)
        order = []
        await gate.acquire(10)
        queued = asyncio.create_task(gate.acquire(10))
        await asyncio.sleep(0)
        gate.release()               # handed to the queued waiter...
        barging = asyncio.create_task(gate.acquire(0))
        await asyncio.sleep(0)
        await queued
        order.append("queued")
        assert not barging.done()    # ...even though the newcomer is "older"
        gate.release()
        await barging
        order.append("barging")
        gate.release()
        assert order == ["queued", "barging"] and gate.available == 1
    asyncio.run(scenario())


def test_cancelled_waiters_never_leak_or_steal_slots() -> None:
    async def scenario():
        gate = PrioritySlots(1)
        await gate.acquire(1)
        cancelled = asyncio.create_task(gate.acquire(0))
        handed = asyncio.create_task(gate.acquire(2))
        survivor = asyncio.create_task(gate.acquire(3))
        await asyncio.sleep(0)
        cancelled.cancel()           # cancelled while waiting
        await asyncio.sleep(0)
        gate.release()               # goes to priority 2, skipping the cancelled one
        handed.cancel()              # cancelled after hand-off: must pass it on
        with pytest.raises(asyncio.CancelledError):
            await handed
        await asyncio.wait_for(survivor, 1)
        gate.release()
        assert gate.available == 1 and gate.waiting() == 0
        with pytest.raises(ValueError):
            gate.release()
    asyncio.run(scenario())


def test_fifo_mode_keeps_plain_semaphores() -> None:
    async def scenario():
        semaphore = make_terminal_gate("fifo", 8)
        assert type(semaphore) is asyncio.Semaphore and semaphore._value == 8
        assert acquire_slot(semaphore, 5) is semaphore
        assert isinstance(make_terminal_gate("oldest_batch_first", 8), PrioritySlots)
        with pytest.raises(ValueError):
            make_terminal_gate("lifo", 8)
        with pytest.raises(ValueError):
            PrioritySlots(0)
    asyncio.run(scenario())


def _config_args(**kw):
    return SimpleNamespace(
        polar_rollout_url="http://control:8080", polar_task_template={"agent": {}},
        polar_callback_enabled=False, **kw,
    )


def test_terminal_fetch_order_config_default_arg_env_and_validation(monkeypatch) -> None:
    monkeypatch.delenv("POLAR_TERMINAL_FETCH_ORDER", raising=False)
    assert resolve_polar_slime_config(_config_args()).terminal_fetch_order == "fifo"
    monkeypatch.setenv("POLAR_TERMINAL_FETCH_ORDER", "oldest_batch_first")
    assert resolve_polar_slime_config(_config_args()).terminal_fetch_order == "oldest_batch_first"
    # An explicit Slime config key wins over the environment.
    explicit = _config_args(polar_terminal_fetch_order="fifo")
    assert resolve_polar_slime_config(explicit).terminal_fetch_order == "fifo"
    with pytest.raises(ValueError):
        resolve_polar_slime_config(_config_args(polar_terminal_fetch_order="random"))


def _response(payload, status=200):
    return httpx.Response(
        status, headers={"Content-Type": "application/json"},
        stream=httpx.ByteStream(json.dumps(payload).encode()),
    )


def _session(task_id, index):
    return {
        "task_id": task_id, "session_id": f"{task_id}-s{index}", "status": "COMPLETED",
        "trajectory": {"status": "COMPLETED", "traces": [], "metadata": {}},
        "metadata": {"original_index": index},
    }


def _manifest(task_id, count):
    return {
        "schema": "polar.episodes.v2", "task_id": task_id, "status": "completed",
        "total_sessions": count, "completed_sessions": count,
        "sessions": [
            {"index": i, "session_id": f"{task_id}-s{i}", "ready": True, "status": "COMPLETED"}
            for i in range(count)
        ],
    }


async def _two_groups(fetch_gate, conversion_gate, *, priorities, use_priority):
    """Queue group 'new' first, then 'old', behind a held fetch slot."""

    fetched: list[str] = []
    converted: list[str] = []

    async def control(request):
        if request.method == "POST":
            task_id = json.loads(__import__("gzip").decompress(request.content))["task_id"]
            return _response({
                "task_id": task_id, "request_digest": request.headers[DIGEST_HEADER],
                "submission_protocol": 1, "durable": True, "status": "running",
            })
        task_id = request.url.path.split("/")[3]
        return _response(_manifest(task_id, 2))

    async def bulk(request):
        session_id = request.url.path.rsplit("/", 1)[1]
        task_id, index = session_id.rsplit("-s", 1)
        fetched.append(session_id)
        return _response(pack_session(_session(task_id, int(index))))

    def fresh_client():
        return httpx.AsyncClient(transport=httpx.MockTransport(control))

    async def run(task_id):
        async def callback(index, result):
            converted.append(result.session_id)
            return result.session_id

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(control)) as control_client,
            httpx.AsyncClient(transport=httpx.MockTransport(bulk)) as bulk_client,
        ):
            return await submit_and_collect_episodes(
                control_client, bulk_client, "http://control", "http://bulk",
                {"task_id": task_id, "num_samples": 2}, 2, callback,
                poll_interval=0.001, timeout=5, retry_backoff=0,
                fetch_semaphore=fetch_gate, conversion_semaphore=conversion_gate,
                **({"slot_priority": priorities[task_id]} if use_priority else {}),
            )

    with patch.object(submission, "_fresh_client", fresh_client):
        async with acquire_slot(fetch_gate, -1):
            new = asyncio.create_task(run("new"))
            await asyncio.sleep(0.2)
            old = asyncio.create_task(run("old"))
            await asyncio.sleep(0.2)
            assert fetched == []  # everything is queued behind the held slot
        results = await asyncio.gather(new, old)
    return fetched, converted, results


def test_oldest_batch_first_fetches_older_target_before_queued_younger_group() -> None:
    priorities = {"new": 7, "old": 5}

    async def scenario():
        fifo = await _two_groups(
            asyncio.Semaphore(1), asyncio.Semaphore(1), priorities=priorities, use_priority=False,
        )
        edf = await _two_groups(
            PrioritySlots(1), PrioritySlots(1), priorities=priorities, use_priority=True,
        )
        return fifo, edf

    (fifo_fetch, _, fifo_results), (edf_fetch, _, edf_results) = asyncio.run(scenario())
    assert fifo_fetch[:2] == ["new-s0", "new-s1"]           # historical FIFO
    assert edf_fetch == ["old-s0", "old-s1", "new-s0", "new-s1"]
    # Only the order changed: identical per-group results/conversions.
    for fifo_result, edf_result in zip(fifo_results, edf_results):
        assert fifo_result.callback_results == edf_result.callback_results
        assert fifo_result.task_result.model_dump() == edf_result.task_result.model_dump()


def test_submit_attempt_passes_group_target_as_slot_priority(monkeypatch) -> None:
    worker = rollout_module.AsyncPolarRolloutWorker.__new__(rollout_module.AsyncPolarRolloutWorker)
    worker.args = SimpleNamespace(seq_length=4096)
    worker.config = SimpleNamespace(
        callback_enabled=False, rollout_server_url="http://unused", poll_interval=0.01,
        allow_mixed_policy_episode=False, accept_all_error_groups=False,
        min_complete_accept_fraction=0.0, result_transport="legacy",
    )
    worker._state_lock = threading.RLock()
    worker._policy_version = 5
    worker._metrics = {}
    worker._task_rejection_reason = lambda result, group: None
    seen = {}
    result = SimpleNamespace(task_id="task-1", results=[SimpleNamespace(session_id="s0", status="COMPLETED")])
    sample = SimpleNamespace(loss_mask=[1], response_length=1, remove_sample=False,
                             metadata={"polar": {"session_id": "s0"}})

    async def finished(*args, **kwargs):
        seen["fetch_priority"] = kwargs["terminal_fetch_priority"]
        return result

    real_acquire_slot = rollout_module.acquire_slot

    def spy_acquire_slot(gate, priority=None):
        seen.setdefault("conversion_priority", priority)
        return real_acquire_slot(gate, priority)

    monkeypatch.setattr(rollout_module, "_submit_and_wait_for_task", finished)
    monkeypatch.setattr(rollout_module, "acquire_slot", spy_acquire_slot)
    monkeypatch.setattr(rollout_module, "_build_task_payload", lambda **kwargs: {"task_id": "task-1"})
    monkeypatch.setattr(rollout_module, "_validate_episode_policy_versions",
                        lambda *a, **k: SimpleNamespace(mixed_sessions=0))
    monkeypatch.setattr(rollout_module, "_convert_task_result_to_samples", lambda *a, **k: [sample])
    pending = rollout_module._PendingGroup(
        group_id=1, group=[sample], submitted_rollout_id=8, policy_version=5,
        target_rollout_id=8, session_cost=1,
    )

    async def scenario():
        worker._terminal_fetch_semaphore = PrioritySlots(1)
        worker._terminal_conversion_semaphore = PrioritySlots(1)
        return await worker._submit_attempt(None, pending)

    completed = asyncio.run(scenario())
    assert completed.samples == [sample]
    assert seen == {"fetch_priority": 8, "conversion_priority": 8}
