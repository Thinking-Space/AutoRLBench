"""Isolated CPU/MockTransport checks; no rollout workers or production endpoints."""
from __future__ import annotations

import asyncio
import copy
import gzip
import json
import threading
import time
from unittest.mock import patch

import httpx
import pytest

from polar.rollout.result_transport import pack_session
from slime_bridge import episode_transport as transport
from slime_bridge import submission
from polar.rollout.submission import DIGEST_HEADER, SUBMIT_PATH
from slime_bridge.episode_transport import EpisodeTransportError, submit_and_collect_episodes


def response(payload, status=200, *, zipped=False):
    raw = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if zipped:
        raw = gzip.compress(raw)
        headers["Content-Encoding"] = "gzip"
    # ByteStream preserves the real streaming response behavior of HTTPX.
    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(raw))


def session(index, status="COMPLETED"):
    return {
        "task_id": "task", "session_id": f"s{index}", "status": status,
        "trajectory": {"status": status, "traces": [], "metadata": {}},
        "metadata": {"original_index": index},
    }


def manifest(ready, *, terminal="running", statuses=None):
    statuses = statuses or ["COMPLETED"] * len(ready)
    return {
        "schema": "polar.episodes.v2", "task_id": "task", "status": terminal,
        "total_sessions": len(ready), "completed_sessions": sum(ready),
        "sessions": [
            {"index": i, "session_id": f"s{i}", "ready": value,
             "status": statuses[i] if value else "RUNNING"}
            for i, value in enumerate(ready)
        ],
    }


async def collect(control, bulk, callback, count=1, **kwargs):
    # Existing collector scenarios now simulate the versioned ACK. The real
    # submit helper still runs, including fresh-client construction/retries.
    async def hardened_control(request):
        result = control(request)
        if hasattr(result, "__await__"):
            result = await result
        if request.method == "POST" and result.status_code == 200:
            await result.aread()
            ack = result.json()
            if isinstance(ack, dict):
                ack.update(request_digest=request.headers[DIGEST_HEADER],
                           submission_protocol=1, durable=True, status="running")
            return response(ack)
        return result
    def fresh_client():
        return httpx.AsyncClient(transport=httpx.MockTransport(hardened_control))
    with patch.object(submission, "_fresh_client", fresh_client):
        return await _collect_with_clients(control, bulk, callback, count, **kwargs)


async def _collect_with_clients(control, bulk, callback, count=1, **kwargs):
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(control)) as control_client,
        httpx.AsyncClient(transport=httpx.MockTransport(bulk)) as bulk_client,
    ):
        return await submit_and_collect_episodes(
            control_client, bulk_client, "http://control", "http://bulk",
            {"task_id": "task", "num_samples": count}, count, callback,
            poll_interval=kwargs.pop("poll_interval", 0.001),
            timeout=kwargs.pop("timeout", 2), retry_backoff=0, **kwargs,
        )


def test_out_of_order_incremental_duplicate_manifests_and_all_statuses():
    async def scenario():
        callbacks = []
        requests = []
        polls = 0
        terminal_seen = False
        statuses = ["ERROR", "COMPLETED", "TIMEOUT"]

        async def control(request):
            nonlocal polls, terminal_seen
            assert request.url.host == "control"
            requests.append(request.url.path)
            if request.method == "POST":
                assert request.headers["content-encoding"] == "gzip"
                assert json.loads(gzip.decompress(request.content))["num_samples"] == 3
                return response({"task_id": "task"})
            polls += 1
            if polls == 1:
                value = manifest([False] * 3)
                value["sessions"] = []
            elif polls < 6 or not callbacks:
                value = manifest([False, True, False], statuses=statuses)
            else:
                terminal_seen = True
                value = manifest([True] * 3, terminal="completed", statuses=statuses)
            # Attacker-controlled URLs are never consulted.
            value["bulk_url"] = "http://untrusted/private"
            return response(value)

        async def bulk(request):
            assert request.url.host == "bulk"
            index = int(request.url.path.rsplit("s", 1)[1])
            assert request.url.path == f"/bulk/v2/tasks/task/sessions/s{index}"
            await asyncio.sleep(0.03 if index == 0 else 0.001)
            return response(pack_session(session(index, statuses[index])), zipped=True)

        async def callback(index, result):
            if index == 1:
                assert not terminal_seen, "first callback must precede whole-task completion"
            callbacks.append(index)
            return result.metadata["original_index"]

        result = await collect(
            control, bulk, callback, 3,
            fetch_semaphore=asyncio.Semaphore(3), conversion_semaphore=asyncio.Semaphore(3),
        )
        assert callbacks == [1, 2, 0]
        assert result.callback_results == [0, 1, 2]
        assert [value.session_id for value in result.task_result.results] == ["s0", "s1", "s2"]
        assert [str(value.status) for value in result.task_result.results] == statuses
        assert requests.count(SUBMIT_PATH) == 1
        assert len(result.episode_timings) == 3
        assert all(t.wire_bytes > 0 and t.payload_bytes > 0 for t in result.episode_timings)
        assert result.task_result.result_paths == []
    asyncio.run(scenario())


@pytest.mark.parametrize("damage", ["hash", "task", "session", "schema", "pydantic", "active"])
def test_corrupt_swapped_nonterminal_and_invalid_results_are_fatal(damage):
    async def scenario():
        calls = []
        bulk_calls = 0
        value = session(0)
        if damage == "pydantic":
            del value["trajectory"]["status"]
        if damage == "active":
            value["status"] = "RUNNING"
        envelope = pack_session(value)
        if damage == "hash":
            envelope["payload_sha256"] = "0" * 64
        if damage == "task":
            envelope["task_id"] = "other"
        if damage == "session":
            envelope = pack_session(session(1))
        if damage == "schema":
            envelope["schema_version"] = 1

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True], terminal="completed"))

        async def bulk(request):
            nonlocal bulk_calls
            bulk_calls += 1
            return response(envelope)

        async def callback(index, result):
            calls.append(index)

        with pytest.raises(EpisodeTransportError):
            await collect(control, bulk, callback, poll_interval=100)
        assert not calls
        assert bulk_calls == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("damage", ["identity", "order", "ready", "status", "schema", "count", "duplicate"])
def test_manifest_regressions_are_fatal_after_early_callback(damage):
    async def scenario():
        called = asyncio.Event()
        callbacks = []
        first = manifest([True, False])
        second = copy.deepcopy(first)
        if damage == "identity":
            second["sessions"][0]["session_id"] = "changed"
        elif damage == "order":
            second["sessions"].reverse()
        elif damage == "ready":
            second["sessions"][0]["ready"] = False
            second["completed_sessions"] = 0
        elif damage == "status":
            second["sessions"][0]["status"] = "ERROR"
        elif damage == "schema":
            second["schema"] = "old"
        elif damage == "count":
            second["total_sessions"] = 9
        elif damage == "duplicate":
            second["sessions"][1]["session_id"] = "s0"

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            (second if called.is_set() else first))

        async def bulk(request):
            return response(pack_session(session(0)))

        async def callback(index, result):
            callbacks.append(index)
            called.set()

        with pytest.raises(EpisodeTransportError):
            await collect(control, bulk, callback, 2)
        assert callbacks == [0]
    asyncio.run(scenario())


def test_transient_get_retries_do_not_resubmit_or_duplicate_callback():
    async def scenario():
        calls = {"submit": 0, "poll": 0, "bulk": 0, "callback": 0}

        async def control(request):
            if request.method == "POST":
                calls["submit"] += 1
                return response({"task_id": "task"})
            calls["poll"] += 1
            return response(manifest([True], terminal="completed"),
                            status=503 if calls["poll"] == 1 else 200)

        async def bulk(request):
            calls["bulk"] += 1
            if calls["bulk"] == 1:
                raise httpx.ReadError("truncated", request=request)
            if calls["bulk"] == 2:
                return response({}, status=429)
            return response(pack_session(session(0)))

        async def callback(index, result):
            calls["callback"] += 1

        await collect(control, bulk, callback)
        assert calls == {"submit": 1, "poll": 2, "bulk": 3, "callback": 1}
    asyncio.run(scenario())


@pytest.mark.parametrize("stage,status,attempts", [("submit", 503, 3), ("poll", 410, 1), ("bulk", 503, 3)])
def test_transport_failures_are_bounded_and_never_fall_back(stage, status, attempts):
    async def scenario():
        counts = {"submit": 0, "poll": 0, "bulk": 0}

        async def control(request):
            current = "submit" if request.method == "POST" else "poll"
            counts[current] += 1
            payload = {"task_id": "task"} if current == "submit" else manifest([True])
            return response(payload, status=status if stage == current else 200)

        async def bulk(request):
            counts["bulk"] += 1
            return response({}, status=status)

        async def callback(index, result):
            pytest.fail("failed transfer must not invoke callback")

        with pytest.raises(EpisodeTransportError):
            await collect(control, bulk, callback, poll_interval=0.1)
        assert counts[stage] == attempts
        assert counts["submit"] == (3 if stage == "submit" else 1)
    asyncio.run(scenario())


def test_last_failed_task_keeps_all_error_episodes_in_original_order():
    async def scenario():
        callbacks = []

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True, True], terminal="failed", statuses=["ERROR"] * 2))

        async def bulk(request):
            return response(pack_session(session(int(request.url.path[-1]), "ERROR")))

        async def callback(index, result):
            callbacks.append(index)
            return []  # No trainable traces does not drop an episode.

        result = await collect(control, bulk, callback, 2)
        assert result.task_result.status == "failed"
        assert len(result.task_result.results) == 2
        assert result.callback_results == [[], []]
        assert sorted(callbacks) == [0, 1]
    asyncio.run(scenario())


def test_deadline_cancels_and_awaits_callback_releases_shared_semaphores():
    async def scenario():
        canceled = asyncio.Event()
        fetch_slots = asyncio.Semaphore(1)
        conversion_slots = asyncio.Semaphore(1)

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True], terminal="completed"))

        async def bulk(request):
            return response(pack_session(session(0)))

        async def callback(index, result):
            try:
                await asyncio.Event().wait()
            finally:
                canceled.set()

        with pytest.raises(EpisodeTransportError, match="overall deadline"):
            await collect(control, bulk, callback, timeout=0.05,
                          fetch_semaphore=fetch_slots, conversion_semaphore=conversion_slots)
        assert canceled.is_set()
        assert not fetch_slots.locked() and not conversion_slots.locked()
    asyncio.run(scenario())


def test_outer_cancellation_joins_decoder_before_releasing_fetch_slot(monkeypatch):
    async def scenario():
        started = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        fetch_slots = asyncio.Semaphore(1)
        original = transport._decode_session

        def slow_decode(*args):
            started.set()
            assert release.wait(2)
            try:
                return original(*args)
            finally:
                completed.set()

        monkeypatch.setattr(transport, "_decode_session", slow_decode)

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True], terminal="completed"))

        async def bulk(request):
            return response(pack_session(session(0)))

        async def callback(index, result):
            pytest.fail("canceled decoder must not start callback")

        collector = asyncio.create_task(collect(
            control, bulk, callback, fetch_semaphore=fetch_slots,
        ))
        try:
            async with asyncio.timeout(1):
                while not started.is_set():
                    await asyncio.sleep(0.001)
            collector.cancel()
            await asyncio.sleep(0.01)
            collector.cancel()  # Repeated outer cancellation must not abandon the join.
            await asyncio.sleep(0.01)
            assert not collector.done()
            assert fetch_slots.locked()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await collector
        assert completed.is_set()
        assert not fetch_slots.locked()
    asyncio.run(scenario())


@pytest.mark.parametrize("limit", ["wire", "decompressed"])
def test_compressed_and_decompressed_response_limits(limit):
    async def scenario():
        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True], terminal="completed"))

        async def bulk(request):
            payload = session(0)
            payload["metadata"]["large"] = "x" * 100_000
            return response(pack_session(payload), zipped=limit == "decompressed")

        async def callback(index, result):
            pytest.fail("oversized results must fail before callback")

        kwargs = {"max_wire_bytes": 1000} if limit == "wire" else {"max_session_bytes": 1000}
        with pytest.raises(EpisodeTransportError, match="byte limit"):
            await collect(control, bulk, callback, **kwargs)
    asyncio.run(scenario())


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_deadline_must_be_finite_and_positive(timeout):
    async def forbidden(*args):
        pytest.fail("invalid deadline must be rejected before submission")
    with pytest.raises(EpisodeTransportError):
        asyncio.run(collect(forbidden, forbidden, forbidden, timeout=timeout))


@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
def test_callback_contract_error_is_propagated_without_retry(error_type):
    class ContractError(error_type):
        pass

    async def scenario():
        calls = 0

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True], terminal="completed"))

        async def bulk(request):
            return response(pack_session(session(0)))

        async def callback(index, result):
            nonlocal calls
            calls += 1
            raise ContractError("strict conversion contract")

        with pytest.raises(ContractError):
            await collect(control, bulk, callback)
        assert calls == 1
    asyncio.run(scenario())


def test_shared_semaphores_bound_cpu_and_conversion_across_groups(monkeypatch):
    async def scenario():
        fetch_slots = asyncio.Semaphore(2)
        conversion_slots = asyncio.Semaphore(1)
        decode_lock = threading.Lock()
        decoding = peak_decoding = converting = peak_converting = ticks = 0
        original = transport._decode_session

        def measured_decode(*args):
            nonlocal decoding, peak_decoding
            with decode_lock:
                decoding += 1
                peak_decoding = max(peak_decoding, decoding)
            try:
                time.sleep(0.02)
                return original(*args)
            finally:
                with decode_lock:
                    decoding -= 1

        monkeypatch.setattr(transport, "_decode_session", measured_decode)

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else
                            manifest([True] * 3, terminal="completed"))

        async def bulk(request):
            return response(pack_session(session(int(request.url.path[-1]))))

        async def callback(index, result):
            nonlocal converting, peak_converting
            converting += 1
            peak_converting = max(peak_converting, converting)
            await asyncio.sleep(0.01)
            converting -= 1
            return index

        async def heartbeat():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.001)

        ticker = asyncio.create_task(heartbeat())
        try:
            groups = await asyncio.gather(*[
                collect(control, bulk, callback, 3,
                        fetch_semaphore=fetch_slots, conversion_semaphore=conversion_slots)
                for _ in range(2)
            ])
        finally:
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)
        assert [group.callback_results for group in groups] == [[0, 1, 2], [0, 1, 2]]
        assert peak_decoding == 2
        assert peak_converting == 1
        assert ticks >= 10  # Decoder threads must not block the control event loop.
        assert not fetch_slots.locked() and not conversion_slots.locked()
    # collect() uses nested module-level patches. Concurrent collectors exit
    # in non-LIFO order; an outer scope must restore the real factory so later
    # real-socket submission tests do not inherit a MockTransport.
    original_factory = submission._fresh_client
    with patch.object(submission, "_fresh_client", original_factory):
        asyncio.run(scenario())
    assert submission._fresh_client is original_factory


@pytest.mark.parametrize("damage", ["task_status", "session_status", "short_terminal", "ready_active", "bool_index"])
def test_malformed_manifest_types_and_incomplete_terminal_fail_closed(damage):
    async def scenario():
        value = manifest([True], terminal="completed")
        if damage == "task_status":
            value["status"] = []
        elif damage == "session_status":
            value["sessions"][0]["status"] = {}
        elif damage == "short_terminal":
            value["sessions"] = []
            value["completed_sessions"] = 0
        elif damage == "ready_active":
            value["sessions"][0]["status"] = "RUNNING"
        elif damage == "bool_index":
            value["sessions"][0]["index"] = False

        async def control(request):
            return response({"task_id": "task"} if request.method == "POST" else value)

        async def forbidden(*args):
            pytest.fail("malformed manifest must fail before bulk fetch/callback")

        with pytest.raises(EpisodeTransportError):
            await collect(control, forbidden, forbidden)
    asyncio.run(scenario())


@pytest.mark.parametrize("raw,encoding", [
    (b'{"task_id":"other","task_id":"task"}', ""),
    (b'{"value":NaN}', ""),
    (gzip.compress(b'{}')[:-4], "gzip"),
    (gzip.compress(b'{}') + gzip.compress(b'{}'), "gzip"),
    (b'{}', "br"),
])
def test_strict_json_and_gzip_validation(raw, encoding):
    with pytest.raises(EpisodeTransportError):
        transport._decode_json(raw, encoding, 1000)
