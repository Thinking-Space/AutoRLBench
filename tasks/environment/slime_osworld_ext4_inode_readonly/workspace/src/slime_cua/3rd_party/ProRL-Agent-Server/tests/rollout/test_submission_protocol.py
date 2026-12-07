"""CPU/in-memory/loopback-only acceptance tests; no GUI or production traffic."""
import asyncio
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from polar.rollout import server
from polar.rollout.manager import RolloutManager
from polar.rollout.models import TaskRequest
from polar.rollout.submission import (
    DIGEST_HEADER, SUBMIT_PATH, SubmissionConflict, SubmissionDeadlineMiddleware,
    SubmissionLedger, payload_digest,
)
from slime_bridge import submission


def wire_response(status, data):
    return httpx.Response(status, headers={"Content-Type": "application/json"},
                          stream=httpx.ByteStream(json.dumps(data).encode()))


def payload(task_id="unit-task", **changes):
    return {"task_id": task_id, "instruction": "synthetic, no GUI",
            "agent": {"harness": "claude"}, **changes}


def setup_manager(tmp_path, monkeypatch):
    monkeypatch.delenv("POLAR_SUBMISSION_LEDGER_PATH", raising=False)
    monkeypatch.delenv("POLAR_ROLLOUT_EPISODE_TRANSPORT", raising=False)
    manager = RolloutManager(pipeline=SimpleNamespace(save_dir=tmp_path),
                             scheduler=SimpleNamespace())
    calls = []

    async def fake_background(request):
        calls.append(request.task_id)
        manager._tasks[request.task_id].status = "completed"

    monkeypatch.setattr(manager, "_run_task_background", fake_background)
    monkeypatch.setattr(server, "_state", SimpleNamespace(manager=manager, pipeline=manager.pipeline))
    return manager, calls


def test_durable_duplicate_and_changed_payload(tmp_path, monkeypatch):
    manager, calls = setup_manager(tmp_path, monkeypatch)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://unit") as c:
            body = payload();headers = {DIGEST_HEADER: payload_digest(body)}
            first = await c.post(SUBMIT_PATH, json=body, headers=headers)
            await asyncio.sleep(0)
            second = await c.post(SUBMIT_PATH, json=body, headers=headers)
            assert first.status_code == second.status_code == 200
            assert second.json()["status"] == "completed"
            assert calls == [body["task_id"]]
            changed = payload(instruction="different")
            conflict = await c.post(SUBMIT_PATH, json=changed, headers={DIGEST_HEADER: payload_digest(changed)})
            assert conflict.status_code == 409
            legacy = await c.post("/rollout/task/submit", json=body)
            assert legacy.status_code == 409
            assert manager._submission_ledger.lookup(body["task_id"])[0] == payload_digest(body)
    asyncio.run(run())
    manager._submission_ledger.close()


def test_late_original_body_same_id_executes_once(tmp_path, monkeypatch):
    manager, calls = setup_manager(tmp_path, monkeypatch)

    async def run():
        original = payload();wire = gzip.compress(json.dumps(original).encode())
        waiting, release = asyncio.Event(), asyncio.Event()
        messages = [];receive_count = 0

        async def receive():
            nonlocal receive_count
            receive_count += 1
            if receive_count == 1:
                return {"type": "http.request", "body": wire[:7], "more_body": True}
            waiting.set();await release.wait()
            return {"type": "http.request", "body": wire[7:], "more_body": False}

        async def send(message): messages.append(message)
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": SUBMIT_PATH,
                 "raw_path": SUBMIT_PATH.encode(), "query_string": b"",
                 "server": ("unit", 80), "client": ("unit", 1), "root_path": "",
                 "headers": [(b"content-type", b"application/json"), (b"content-encoding", b"gzip"),
                             (DIGEST_HEADER.encode(), payload_digest(original).encode())]}
        task = asyncio.create_task(server.app(scope, receive, send))
        await waiting.wait()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://unit") as c:
            missing = await c.get("/rollout/task/unit-task/status")
            assert missing.status_code == 404
            repeated = await c.post(SUBMIT_PATH, json=original,
                                    headers={DIGEST_HEADER: payload_digest(original)})
            assert repeated.status_code == 200
        release.set();await task;await asyncio.sleep(0)
        assert next(m["status"] for m in messages if m["type"] == "http.response.start") == 200
        assert calls == ["unit-task"]
    asyncio.run(run())
    manager._submission_ledger.close()


def test_restart_and_crash_reservation_fail_closed(tmp_path, monkeypatch):
    first, calls = setup_manager(tmp_path, monkeypatch)
    data = payload();digest = payload_digest(data)
    asyncio.run(first.submit_task(TaskRequest.model_validate(data), submission_digest=digest))
    first._submission_ledger.close()
    second, new_calls = setup_manager(tmp_path, monkeypatch)
    with pytest.raises(SubmissionConflict, match="reconciliation"):
        asyncio.run(second.submit_task(TaskRequest.model_validate(data), submission_digest=digest))
    with pytest.raises(SubmissionConflict, match="protected|different content"):
        asyncio.run(second.submit_task(TaskRequest.model_validate(data)))
    # Simulate commit-before-schedule crash within the same owner as well.
    second._submission_ledger.claim("crash-gap", digest)
    with pytest.raises(SubmissionConflict, match="reconciliation"):
        asyncio.run(second.submit_task(TaskRequest.model_validate(payload("crash-gap")), submission_digest=digest))
    assert new_calls == []
    second._submission_ledger.close()


def test_two_independent_ledgers_claim_atomically(tmp_path):
    path = tmp_path / "claims.db"
    ledgers = [SubmissionLedger(path, "owner-a"), SubmissionLedger(path, "owner-b")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda l: l.claim("same-id", "digest"), ledgers))
    assert sum(created for created, owner in results) == 1
    assert len({owner for created, owner in results}) == 1
    for ledger in ledgers: ledger.close()


def test_lost_ack_exact_helper_recovers_without_duplicate(tmp_path, monkeypatch):
    manager, calls = setup_manager(tmp_path, monkeypatch)

    async def run():
        posts = 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://unit") as upstream:
            async def bridge(request):
                nonlocal posts
                posts += 1
                assert request.url.path == SUBMIT_PATH
                r = await upstream.post(SUBMIT_PATH, content=request.content, headers=request.headers)
                if posts == 1: raise httpx.ReadTimeout("synthetic ACK lost", request=request)
                return wire_response(r.status_code, r.json())
            monkeypatch.setattr(submission, "_fresh_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(bridge)))
            result = await submission.submit_task("http://unit", payload())
            await asyncio.sleep(0)
            assert result.task_id == "unit-task" and posts == 2 and calls == ["unit-task"]
    asyncio.run(run())
    manager._submission_ledger.close()


@pytest.mark.parametrize("change", [
    {"task_id": "wrong"}, {"request_digest": "wrong"}, {"durable": False},
    {"submission_protocol": True}, {"status": []}, {"status": "unknown"},
])
def test_ack_mismatch_is_fatal_not_retried(monkeypatch, change):
    calls = []
    async def handler(request):
        calls.append(request)
        ack = {"task_id": "unit-task", "request_digest": request.headers[DIGEST_HEADER],
               "submission_protocol": 1, "durable": True, "status": "running", **change}
        return wire_response(200, ack)
    monkeypatch.setattr(submission, "_fresh_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(submission.SubmissionError): asyncio.run(submission.submit_task("http://unit", payload()))
    assert len(calls) == 1


@pytest.mark.parametrize("code", [400, 404, 405, 409, 410, 422])
def test_old_server_or_conflict_never_falls_back(monkeypatch, code):
    paths = []
    async def handler(request):
        paths.append(request.url.path);return wire_response(code, {"detail": "test"})
    monkeypatch.setattr(submission, "_fresh_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(submission.SubmissionError): asyncio.run(submission.submit_task("http://unit", payload()))
    assert paths == [SUBMIT_PATH]


def test_client_total_deadline_and_fresh_pool(monkeypatch):
    async def hang(request): await asyncio.sleep(10)
    async def run():
        async with submission._fresh_client() as c:
            assert c._transport._pool._max_keepalive_connections == 0
            assert c._transport._pool._max_connections == 1
            assert c.timeout.read == 60 and c.timeout.connect == 15
        monkeypatch.setattr(submission, "TOTAL_TIMEOUT", .03)
        monkeypatch.setattr(submission, "_fresh_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(hang)))
        with pytest.raises(submission.SubmissionError, match="deadline"):
            await submission.submit_task("http://unit", payload())
    asyncio.run(run())


def test_server_body_deadline_does_not_cover_other_routes():
    async def run():
        seen = [];sent = []
        async def app(scope, receive, send):
            seen.append(scope["path"])
            if scope["path"] == SUBMIT_PATH: await receive()
        async def receive(): await asyncio.sleep(10)
        async def send(message): sent.append(message)
        middleware = SubmissionDeadlineMiddleware(app, timeout=.01)
        await middleware({"type": "http", "method": "POST", "path": SUBMIT_PATH}, receive, send)
        assert sent[0]["status"] == 408
        sent.clear()
        await middleware({"type": "http", "method": "POST", "path": "/callbacks/session_result"}, receive, send)
        assert not sent
    asyncio.run(run())


def test_scheduler_never_requeues_submission_uncertainty():
    from slime_bridge.rollout import AsyncPolarRolloutWorker, _PendingGroup
    worker = object.__new__(AsyncPolarRolloutWorker)
    worker._running = True
    async def fail(*args, **kwargs): raise submission.SubmissionError("unknown acceptance")
    worker._submit_attempt = fail
    pending = _PendingGroup(1, [], 0, 0, 0, 1)
    with pytest.raises(submission.SubmissionError):
        asyncio.run(worker._submit_and_collect(None, pending))


def test_no_ledger_no_execution(tmp_path, monkeypatch):
    manager, calls = setup_manager(tmp_path, monkeypatch)
    manager._submission_ledger_path = None
    with pytest.raises(SubmissionConflict, match="not configured"):
        asyncio.run(manager.submit_task(TaskRequest.model_validate(payload()), submission_digest=payload_digest(payload())))
    assert calls == []


def test_memory_ledger_rejected():
    with pytest.raises(SubmissionConflict, match="persistent"):
        SubmissionLedger(Path(":memory:"), "unit")


@pytest.mark.parametrize("first_v1,second_v1", [(False, False), (False, True), (True, False), (True, True)])
def test_mixed_entrypoints_share_atomic_keyspace(tmp_path, monkeypatch, first_v1, second_v1):
    first, first_calls = setup_manager(tmp_path, monkeypatch)
    second, second_calls = setup_manager(tmp_path, monkeypatch)
    data = payload();request = TaskRequest.model_validate(data)
    asyncio.run(first.submit_task(request, submission_digest=payload_digest(data) if first_v1 else None))
    with pytest.raises(SubmissionConflict):
        asyncio.run(second.submit_task(request, submission_digest=payload_digest(data) if second_v1 else None))
    assert first_calls == ["unit-task"] and second_calls == []
    first._submission_ledger.close();second._submission_ledger.close()


def test_loopback_stalled_socket_retried_on_fresh_connection(monkeypatch):
    """Real HTTPX/httpcore TCP, unlike MockTransport's already-buffered responses."""
    async def run():
        connections = [];received = [];handlers = set()
        async def handler(reader, writer):
            handlers.add(asyncio.current_task())
            connection = len(connections) + 1;connections.append(connection)
            try:
                header_bytes = await reader.readuntil(b"\r\n\r\n")
                lines = header_bytes.decode().split("\r\n")
                assert lines[0] == "POST " + SUBMIT_PATH + " HTTP/1.1"
                headers = dict(l.split(": ", 1) for l in lines[1:] if l)
                body = await reader.readexactly(int(headers["Content-Length"]))
                request = json.loads(gzip.decompress(body))
                received.append((connection, request, body))
                if connection == 1:
                    # Opaque stale bridge: accept bytes, never send ACK/EOF.
                    await reader.read()
                    return
                ack = {"task_id": request["task_id"], "request_digest": payload_digest(request),
                       "submission_protocol": 1, "durable": True, "status": "running"}
                raw = json.dumps(ack).encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                             + str(len(raw)).encode() + b"\r\nConnection: keep-alive\r\n\r\n" + raw)
                await writer.drain()
                await reader.read()  # client must close despite server keepalive
            finally:
                writer.close();await writer.wait_closed()
                handlers.discard(asyncio.current_task())
        listener = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        monkeypatch.setattr(submission, "READ_TIMEOUT", .05)
        monkeypatch.setattr(submission, "TOTAL_TIMEOUT", 2)
        try:
            result = await submission.submit_task(f"http://127.0.0.1:{port}", payload())
            assert result.task_id == "unit-task"
            assert connections == [1, 2]
            assert received[0][1:] == received[1][1:]
            for _ in range(20):
                if not handlers: break
                await asyncio.sleep(.01)
            assert not handlers
        finally:
            listener.close();await listener.wait_closed()
            for task in list(handlers):task.cancel()
            await asyncio.gather(*list(handlers), return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("state", ["running", "unknown", "failed"])
def test_legacy_terminal_summary_cannot_return_nonmatching_body(monkeypatch, state):
    from slime_bridge import rollout
    async def accepted(*args, **kwargs):return submission.SubmittedTask("unit-task", 100)
    monkeypatch.setattr(rollout, "submit_task", accepted)
    async def handler(request):
        if request.url.path.endswith("/status"):
            return wire_response(200, {"task_id": "unit-task", "status": "completed"})
        return wire_response(200, {"task_id": "unit-task", "status": state,
                                   "total_sessions": 1, "results": [], "result_paths": []})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(rollout.EpisodeTransportError):
                await rollout._submit_and_wait_for_task(client, "http://unit", payload(), poll_interval=0)
    asyncio.run(run())


def test_submission_deadline_supports_python310(monkeypatch):
    # Emulate the API missing on the actual coordinator Python3.10.
    monkeypatch.delattr(asyncio, "timeout", raising=False)
    test_server_body_deadline_does_not_cover_other_routes()
