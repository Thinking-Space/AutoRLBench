"""Fail-open episode transport telemetry; fakes only (no Slime, no endpoints)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import slime_bridge.rollout as rollout_module
from polar.rollout.models import SessionResult, TaskResult
from polar.rollout.result_transport import pack_session
from polar.rollout.submission import DIGEST_HEADER
from slime_bridge import submission, transport_telemetry
from slime_bridge.episode_transport import (
    EpisodeCollectionResult, EpisodeTiming, submit_and_collect_episodes,
)


@pytest.fixture
def captured(monkeypatch):
    records = []
    fake = types.ModuleType("slime.observability.lightweight_debug")
    fake.append_lightweight_debug = records.append
    monkeypatch.setitem(sys.modules, "slime", types.ModuleType("slime"))
    monkeypatch.setitem(sys.modules, "slime.observability", types.ModuleType("slime.observability"))
    monkeypatch.setitem(sys.modules, "slime.observability.lightweight_debug", fake)
    return records


def _trace(turn):
    return {
        "metadata": {
            "generate_timing_ms": {"generate_http_roundtrip": 1000.0 + turn, "client_total": 1500.0},
            "runtime_step_timing_ms": {
                "prediction_attempts": [{"predict": 1.0}, {"predict": 2.0}],
                "prediction_total": 2000.0,
                # turn 1 hit the 180 s Bash budget, turn 2 a 30 s GUI action.
                "action_execution": {1: 180_050.0, 2: 30_010.0}.get(turn, 500.0),
                "observation_and_screenshot": 100.0,
                "step_total": 3000.0,
            },
        },
    }


def _result(index, turns=3, status="TIMEOUT"):
    return SessionResult.model_validate({
        "task_id": "task", "session_id": f"s{index}", "status": status, "node_id": f"cpu{index}",
        "timing": {"register_to_init_queue_ms": 10.0, "init_ms": 20.0, "run_ms": 2100000.0,
                   "postrun_ms": 30.0},
        "trajectory": {"status": status, "traces": [_trace(t) for t in range(turns)],
                       "metadata": {"end_reason": "agent_timeout",
                                    "timeout_source": "agent_exec_timeout"}},
    })


def test_turn_aggregates_sum_existing_trace_metadata_only() -> None:
    aggregates = transport_telemetry.turn_timing_aggregates(_result(0))
    assert aggregates["turns"] == 3
    assert aggregates["generate_http_roundtrip_ms_sum"] == 3003.0
    assert aggregates["prediction_total_ms_sum"] == 6000.0
    assert aggregates["action_execution_ms_sum"] == 210_560.0
    assert aggregates["prediction_attempts"] == 6
    assert aggregates["action_ge_178s_turns"] == 1
    assert aggregates["action_ge_29_5s_turns"] == 2
    empty = transport_telemetry.turn_timing_aggregates(SimpleNamespace(trajectory=None))
    assert empty["turns"] == 0 and empty["action_execution_ms_max"] == 0.0


def _collection(count=8, turns=50):
    timings = [
        EpisodeTiming(ready_ms=1.0, fetch_ms=2.0, decode_ms=3.0, callback_ms=4.0, wire_bytes=5,
                      payload_bytes=6, ready_at=100.0, fetch_started_at=101.0,
                      fetch_finished_at=102.0, decode_finished_at=102.5,
                      convert_started_at=104.0, convert_finished_at=105.0)
        for _ in range(count)
    ]
    results = [_result(i, turns) for i in range(count)]
    return EpisodeCollectionResult(
        task_result=TaskResult(task_id="task", status="completed", results=results),
        callback_results=[[] for _ in range(count)], episode_timings=timings,
        submit_ms=7.0, poll_ms=8.0, polls=9, total_ms=10.0,
        submit_started_at=90.0, submit_finished_at=91.0, finished_at=106.0,
    )


def _emit_kwargs(collected):
    return dict(
        collected=collected, group_id=3, target_rollout_id=12, submitted_rollout_id=12,
        policy_version=9, retry_count=0, fetch_order="oldest_batch_first", fetch_slots=8,
        conversion_slots=8, attempt_started_at=89.0, group_converted_at=107.0,
    )


def test_record_is_bounded_json_with_waits_and_identity(captured) -> None:
    assert transport_telemetry.emit_episode_transport_record(**_emit_kwargs(_collection()))
    (record,) = captured
    assert record["record_type"] == "polar_episode_transport_timing"
    assert record["target_rollout_id"] == 12 and record["episode_count"] == 8
    episode = record["episodes"][0]
    assert episode["fetch_wait_ms"] == 1000.0 and episode["convert_wait_ms"] == 1500.0
    assert episode["session_timing_ms"]["run_ms"] == 2100000.0
    assert episode["timeout_source"] == "agent_exec_timeout" and episode["turns"] == 50
    encoded = json.dumps(record).encode()
    assert len(encoded) < 64 * 1024  # 8 x 50-turn episodes stay far below the 256 KiB guard


def test_emit_is_fail_open(monkeypatch, captured) -> None:
    def boom(record):
        raise OSError("disk full")

    sys.modules["slime.observability.lightweight_debug"].append_lightweight_debug = boom
    assert transport_telemetry.emit_episode_transport_record(**_emit_kwargs(_collection())) is False
    monkeypatch.setitem(sys.modules, "slime.observability.lightweight_debug", None)
    assert transport_telemetry.emit_episode_transport_record(**_emit_kwargs(_collection())) is False
    bad = _emit_kwargs(_collection())
    bad["collected"] = object()
    assert transport_telemetry.emit_episode_transport_record(**bad) is False


def test_real_collection_populates_ordered_wall_clock_marks() -> None:
    def response(payload):
        return httpx.Response(200, headers={"Content-Type": "application/json"},
                              stream=httpx.ByteStream(json.dumps(payload).encode()))

    async def control(request):
        if request.method == "POST":
            return response({"task_id": "task", "request_digest": request.headers[DIGEST_HEADER],
                             "submission_protocol": 1, "durable": True, "status": "running"})
        return response({
            "schema": "polar.episodes.v2", "task_id": "task", "status": "completed",
            "total_sessions": 2, "completed_sessions": 2,
            "sessions": [{"index": i, "session_id": f"s{i}", "ready": True, "status": "TIMEOUT"}
                         for i in range(2)],
        })

    async def bulk(request):
        index = int(request.url.path.rsplit("s", 1)[1])
        return response(pack_session(_result(index).model_dump(mode="json")))

    async def scenario():
        async def callback(index, result):
            await asyncio.sleep(0.01)
            return index

        with patch.object(submission, "_fresh_client",
                          lambda: httpx.AsyncClient(transport=httpx.MockTransport(control))):
            async with (httpx.AsyncClient(transport=httpx.MockTransport(control)) as c,
                        httpx.AsyncClient(transport=httpx.MockTransport(bulk)) as b):
                return await submit_and_collect_episodes(
                    c, b, "http://control", "http://bulk", {"task_id": "task", "num_samples": 2},
                    2, callback, poll_interval=0.001, timeout=5, retry_backoff=0,
                )

    collected = asyncio.run(scenario())
    assert collected.submit_started_at <= collected.submit_finished_at <= collected.finished_at
    for timing in collected.episode_timings:
        marks = [timing.ready_at, timing.fetch_started_at, timing.fetch_finished_at,
                 timing.decode_finished_at, timing.convert_started_at, timing.convert_finished_at]
        assert None not in marks and marks == sorted(marks)
        assert collected.submit_finished_at <= timing.ready_at <= collected.finished_at
    record = transport_telemetry.build_episode_transport_record(**_emit_kwargs(collected))
    assert [e["session_id"] for e in record["episodes"]] == ["s0", "s1"]


def test_submit_attempt_emits_record_without_touching_samples(monkeypatch, captured) -> None:
    worker = rollout_module.AsyncPolarRolloutWorker.__new__(rollout_module.AsyncPolarRolloutWorker)
    worker.args = SimpleNamespace(seq_length=4096)
    worker.config = SimpleNamespace(
        callback_enabled=False, rollout_server_url="http://unused", poll_interval=0.01,
        allow_mixed_policy_episode=False, accept_all_error_groups=False,
        min_complete_accept_fraction=0.0, result_transport="episode-v2",
        max_terminal_fetch_concurrency=8, max_terminal_conversion_concurrency=8,
    )
    worker._state_lock = threading.RLock()
    worker._policy_version = 9
    worker._metrics = {}
    worker._terminal_fetch_semaphore = None
    worker._terminal_conversion_semaphore = None
    worker._task_rejection_reason = lambda result, group: None
    collected = _collection(count=2, turns=2)
    samples = [
        SimpleNamespace(loss_mask=[1], response_length=1, remove_sample=False,
                        metadata={"polar": {"session_id": f"s{i}"}})
        for i in range(2)
    ]
    collected = EpisodeCollectionResult(**{
        **{name: getattr(collected, name) for name in EpisodeCollectionResult.__slots__},
        "callback_results": [[sample] for sample in samples],
    })

    async def fake_collect(*args, **kwargs):
        return collected

    monkeypatch.setattr(rollout_module, "_collect_episode_v2", fake_collect)
    monkeypatch.setattr(rollout_module, "_build_task_payload", lambda **kwargs: {"task_id": "task"})
    monkeypatch.setattr(rollout_module, "_validate_episode_policy_versions",
                        lambda *a, **k: SimpleNamespace(mixed_sessions=0))
    pending = rollout_module._PendingGroup(
        group_id=4, group=samples, submitted_rollout_id=12, policy_version=9,
        target_rollout_id=12, session_cost=2,
    )
    completed = asyncio.run(worker._submit_attempt(None, pending))
    assert completed.samples == samples
    assert set(samples[0].metadata["polar"]) == {"session_id", "bridge_timing_ms"}
    (record,) = captured
    assert record["group_id"] == 4 and record["target_rollout_id"] == 12
    assert record["fetch_order"] == "fifo" and record["attempt_started_at"] is not None

    # A telemetry failure must not change the attempt's outcome.
    sys.modules["slime.observability.lightweight_debug"].append_lightweight_debug = (
        lambda record: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    for sample in samples:
        sample.metadata = {"polar": {"session_id": sample.metadata["polar"]["session_id"]}}
    assert asyncio.run(worker._submit_attempt(None, pending)).samples == samples
