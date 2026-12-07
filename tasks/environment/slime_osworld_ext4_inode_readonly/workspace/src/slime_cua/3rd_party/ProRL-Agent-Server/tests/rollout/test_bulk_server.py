"""Isolated loopback-free ASGI tests exercising real spawned CPU workers."""

import asyncio
import json
import os
import time
from pathlib import Path

import httpx
import pytest

from polar.rollout.bulk_server import create_app, validate_identity
from polar.rollout.result_transport import BulkTransportError, unpack_session


def _payload(image_size=40000, traces=3):
    image = "data:image/png;base64," + ("abcdefghij1234567890" * (image_size // 20))
    return {
        "task_id": "testrun_task1",
        "session_id": "sample1",
        "status": "ERROR",
        "error": "real",
        "trajectory": {
            "status": "ERROR",
            "error": "trajectory-error",
            "traces": [
                {
                    "metadata": {"images": [image, image]},
                    "prompt_ids": [1, 2],
                    "response_ids": [3],
                    "loss_mask": [1],
                    "response_logprobs": [-0.25],
                    "reward": 0.5,
                }
                for _ in range(traces)
            ],
        },
    }


def _save(root, payload):
    path = root / f"task_{payload['task_id']}" / f"ses_{payload['session_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


@pytest.mark.asyncio
async def test_gzip_full_roundtrip_and_worker_lifecycle(tmp_path):
    payload = _payload()
    _save(tmp_path, payload)
    app = create_app(tmp_path, "testrun_", max_workers=1)
    async with app.router.lifespan_context(app):
        runtime = app.state.bulk_runtime
        cache_dir = Path(runtime.cache_dir)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            response = await client.get("/bulk/v2/tasks/testrun_task1/sessions/sample1")
            assert response.status_code == 200, response.text
            assert response.headers["content-encoding"] == "gzip"
            assert int(response.headers["content-length"]) < len(response.content)
            assert unpack_session(response.json(), "testrun_task1", "sample1") == payload
            assert response.headers["etag"] == '"' + response.json()["payload_sha256"] + '"'
            worker_pids = list(runtime.pool._processes)
            assert len(worker_pids) == 1 and worker_pids[0] != os.getpid()
            workers = list(runtime.pool._processes.values())
            health = (await client.get("/health")).json()
            assert health["admitted"] == 0
            assert health["task_prefix"] == "testrun_"
            assert health["schema_version"] == 2
            assert health["max_session_bytes"] == 256 * 1024**2
            assert list(cache_dir.iterdir()) == []
    assert not cache_dir.exists()
    assert all(not worker.is_alive() for worker in workers)


@pytest.mark.asyncio
async def test_path_namespace_missing_source_and_legacy_fail_closed(tmp_path):
    payload = _payload(100, 1)
    source = _save(tmp_path, payload)
    app = create_app(tmp_path, "testrun_", max_workers=1)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        for task in ("foreign_task", "testrun_..evil"):
            assert (await client.get(f"/bulk/v2/tasks/{task}/sessions/sample1")).status_code == 422
        assert (
            await client.get("/bulk/v2/tasks/testrun_task1/sessions/missing")
        ).status_code == 404
        endpoint = "/bulk/v2/tasks/testrun_task1/sessions/sample1"
        for field in ("status", "error"):
            copy = json.loads(json.dumps(payload))
            del copy["trajectory"][field]
            source.write_text(json.dumps(copy))
            assert (await client.get(endpoint)).status_code == 422
        source.write_text('{"task_id":"testrun_task1","task_id":"other"}')
        assert (await client.get(endpoint)).status_code == 422
        source.write_text(json.dumps({**payload, "session_id": "wrong"}))
        assert (await client.get(endpoint)).status_code == 422
        source.unlink()
        outside = tmp_path / "outside.json"
        outside.write_text(json.dumps(payload))
        source.symlink_to(outside)
        assert (await client.get(endpoint)).status_code == 422
        source.unlink()
        source.parent.rmdir()
        source.parent.symlink_to(tmp_path, target_is_directory=True)
        assert (await client.get(endpoint)).status_code == 422


@pytest.mark.parametrize(
    "task,session",
    [
        ("testrun_../bad", "s"),
        ("testrun_task", "../x"),
        ("testrun_task", "a\\b"),
        ("testrun_task", "."),
        ("testrun_task", "x\x00"),
        ("testrun_task", "x" * 241),
    ],
)
def test_identity_guards(task, session):
    with pytest.raises(BulkTransportError):
        validate_identity(task, session, "testrun_")


def test_source_root_symlink_and_unbounded_config_rejected(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        create_app(link, "testrun_")
    for kwargs in (
        {"max_workers": 0},
        {"max_pending": -1},
        {"max_session_bytes": 0},
        {"cache_ttl_seconds": float("inf")},
        {"max_cache_bytes": 0},
    ):
        with pytest.raises(ValueError):
            create_app(tmp_path, "testrun_", **kwargs)


@pytest.mark.asyncio
async def test_concurrent_requests_bound_admission_and_keep_health_responsive(tmp_path):
    _save(tmp_path, _payload(800_000, 12))
    app = create_app(tmp_path, "testrun_", max_workers=1, max_pending=1)
    async with app.router.lifespan_context(app):
        runtime = app.state.bulk_runtime
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            url = "/bulk/v2/tasks/testrun_task1/sessions/sample1"
            requests = [asyncio.create_task(client.get(url)) for _ in range(3)]
            await asyncio.sleep(0)
            latencies = []
            peak_active = 0
            for _ in range(10):
                start = time.monotonic()
                health = (await client.get("/health")).json()
                latencies.append(time.monotonic() - start)
                peak_active = max(peak_active, health["active"])
                assert health["admitted"] <= 2
                assert health["active"] <= 1
                await asyncio.sleep(0.01)
            responses = await asyncio.gather(*requests)
            assert sorted(r.status_code for r in responses) == [200, 200, 503]
            assert peak_active == 1
            assert max(latencies) < 1.0
            assert len(runtime.pool._processes) == 1
            assert runtime.admitted == 0
            assert not list(Path(runtime.cache_dir).iterdir())


@pytest.mark.asyncio
async def test_cancelled_worker_and_ttl_orphan_cleanup(tmp_path):
    _save(tmp_path, _payload(300_000, 8))
    app = create_app(tmp_path, "testrun_", max_workers=1, max_pending=0, cache_ttl_seconds=0.03)
    async with app.router.lifespan_context(app):
        runtime = app.state.bulk_runtime
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            request = asyncio.create_task(
                client.get("/bulk/v2/tasks/testrun_task1/sessions/sample1")
            )
            await asyncio.sleep(0.02)
            assert runtime.admitted == 1
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            # Cancellation cannot release capacity while a CPU worker still owns its memory.
            assert runtime.admitted == 1
            assert (
                await client.get("/bulk/v2/tasks/testrun_task1/sessions/sample1")
            ).status_code == 503
            await asyncio.wait_for(asyncio.gather(*runtime.cleanup_tasks), timeout=30)
            assert runtime.admitted == 0
            assert not list(Path(runtime.cache_dir).iterdir())
            orphan = Path(runtime.cache_dir) / "orphan.partial"
            orphan.write_text("abandoned")
            os.utime(orphan, (0, 0))
            await asyncio.sleep(0.08)
            assert not orphan.exists()


@pytest.mark.asyncio
async def test_source_and_compressed_artifact_byte_limits(tmp_path):
    _save(tmp_path, _payload(2000, 1))
    for kwargs in ({"max_session_bytes": 100}, {"max_cache_bytes": 20}):
        app = create_app(tmp_path, "testrun_", max_workers=1, **kwargs)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            response = await client.get("/bulk/v2/tasks/testrun_task1/sessions/sample1")
            assert response.status_code == 422
            assert app.state.bulk_runtime.admitted == 0
            assert not list(Path(app.state.bulk_runtime.cache_dir).iterdir())


def test_source_replacement_during_read_is_rejected(tmp_path, monkeypatch):
    from polar.rollout.bulk_server import _read_payload

    payload = _payload(100, 1)
    source = _save(tmp_path, payload)
    alternate = tmp_path / "alternate.json"
    alternate.write_text(source.read_text())
    replacement = alternate.stat()
    real_stat = os.stat

    def changed_stat(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None:
            return replacement
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", changed_stat)
    with pytest.raises(BulkTransportError, match="Source changed"):
        _read_payload(str(tmp_path), "testrun_", "testrun_task1", "sample1", 100_000)


@pytest.mark.asyncio
async def test_disconnected_stream_releases_reserved_artifact(tmp_path):
    from polar.rollout.bulk_server import _ScopedFileResponse

    path = tmp_path / "stream.gz"
    path.write_bytes(b"data")
    released = []
    response = _ScopedFileResponse(path, release=lambda: released.append(True))

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        raise OSError("Simulated peer disconnect")

    with pytest.raises(OSError, match="Simulated"):
        await response(
            {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}},
            receive,
            send,
        )
    assert released == [True]


def test_disk_byte_bound_is_checked_before_write(tmp_path):
    from polar.rollout.bulk_server import _BoundedWriter

    path = tmp_path / "bounded"
    with path.open("wb") as raw:
        writer = _BoundedWriter(raw, 10)
        writer.write(b"small")
        with pytest.raises(BulkTransportError, match="Compressed artifact byte limit"):
            writer.write(b"too-large-for-reservation")
        assert raw.tell() == 5
    assert path.stat().st_size == 5
