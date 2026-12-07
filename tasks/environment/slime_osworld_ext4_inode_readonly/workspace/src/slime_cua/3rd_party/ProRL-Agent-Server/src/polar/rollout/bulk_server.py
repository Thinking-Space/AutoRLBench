"""Standalone, opt-in, local-by-default process-isolated bulk result server.

Run separately from the control service with ``python -m polar.rollout.bulk_server``.
There is intentionally no global app, deployment hook, shared model cache, or
fetch-from-URL feature. Only a configured run namespace in an existing save
root is served. Read/JSON/dedup/gzip work executes in bounded spawned workers.
Every compressed artifact is request-scoped (never reused), byte bounded, and
removed on stream completion/cancellation; a TTL janitor catches abandoned
files. Active streams hold worker admission slots, bounding files and memory.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import multiprocessing
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from polar.rollout.result_transport import (
    DEFAULT_MAX_SESSION_BYTES,
    BulkTransportError,
    pack_session,
)

logger = logging.getLogger(__name__)
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,239}\Z")
_TERMINAL = {"COMPLETED", "ERROR", "TIMEOUT"}


def validate_identity(task_id: str, session_id: str, task_prefix: str) -> None:
    """Reject namespace escapes before filesystem access (also checked in worker)."""
    if not task_prefix or not _SAFE_COMPONENT.fullmatch(task_prefix):
        raise BulkTransportError("Invalid configured task namespace")
    for value in (task_id, session_id):
        if (
            type(value) is not str
            or not _SAFE_COMPONENT.fullmatch(value)
            or ".." in value
            or "/" in value
            or "\\" in value
        ):
            raise BulkTransportError("Invalid task/session path component")
    if not task_id.startswith(task_prefix):
        raise BulkTransportError("Task outside configured namespace")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BulkTransportError("Duplicate JSON object key")
        result[key] = value
    return result


def _bad_constant(value):
    raise BulkTransportError(f"Non-finite JSON number: {value}")


def _snapshot(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_payload(
    save_dir: str, task_prefix: str, task_id: str, session_id: str, max_session_bytes: int
) -> dict:
    validate_identity(task_id, session_id, task_prefix)
    root_fd = task_fd = source_fd = None
    try:
        root_fd = os.open(save_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        task_fd = os.open(
            f"task_{task_id}", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
        )
        filename = f"ses_{session_id}.json"
        source_fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=task_fd)
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > max_session_bytes:
            raise BulkTransportError("Source is not a bounded regular file")
        with os.fdopen(source_fd, "rb") as source:
            source_fd = None
            raw = source.read(min(before.st_size + 1, max_session_bytes + 1))
            after = os.fstat(source.fileno())
        current = os.stat(filename, dir_fd=task_fd, follow_symlinks=False)
        if (
            _snapshot(before) != _snapshot(after)
            or _snapshot(before) != _snapshot(current)
            or len(raw) != before.st_size
            or len(raw) > max_session_bytes
        ):
            raise BulkTransportError("Source changed during read or exceeded byte limit")
        payload = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
        if type(payload) is not dict:
            raise BulkTransportError("Source must be a session object")
        if payload.get("task_id") != task_id or payload.get("session_id") != session_id:
            raise BulkTransportError("Source identity mismatch")
        trajectory = payload.get("trajectory")
        if (
            type(payload.get("status")) is not str
            or payload["status"] not in _TERMINAL
            or type(trajectory) is not dict
            or "status" not in trajectory
            or "error" not in trajectory
            or type(trajectory["status"]) is not str
            or trajectory["status"] not in _TERMINAL
        ):
            raise BulkTransportError(
                "Source must be a full terminal v2 session, not a legacy archive"
            )
        return payload
    except FileNotFoundError:
        raise
    except BulkTransportError:
        raise
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        raise BulkTransportError("Invalid or inaccessible persisted session") from exc
    finally:
        for fd in (source_fd, task_fd, root_fd):
            if fd is not None:
                os.close(fd)


class _BoundedWriter:
    """Enforce the compressed disk reservation before each actual file write."""

    def __init__(self, raw, max_bytes):
        self.raw = raw
        self.max_bytes = max_bytes

    def write(self, data):
        if self.raw.tell() + len(data) > self.max_bytes:
            raise BulkTransportError("Compressed artifact byte limit exceeded")
        return self.raw.write(data)

    def flush(self):
        return self.raw.flush()

    def tell(self):
        return self.raw.tell()


def _prepare_result(
    save_dir: str,
    task_prefix: str,
    task_id: str,
    session_id: str,
    max_session_bytes: int,
    artifact_path: str,
    max_artifact_bytes: int,
) -> dict:
    """Spawn-safe worker entry point. Only small paths/scalars cross the process pipe."""
    partial = artifact_path + ".partial"
    try:
        payload = _read_payload(save_dir, task_prefix, task_id, session_id, max_session_bytes)
        envelope = pack_session(payload, max_session_bytes=max_session_bytes)
        encoder = json.JSONEncoder(ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        with (
            open(partial, "xb") as raw,
            gzip.GzipFile(
                filename="",
                fileobj=_BoundedWriter(raw, max_artifact_bytes),
                mode="wb",
                compresslevel=1,
                mtime=0,
            ) as output,
        ):
            for chunk in encoder.iterencode(envelope):
                output.write(chunk.encode("ascii"))
        os.replace(partial, artifact_path)
        return {
            "path": artifact_path,
            "size": os.path.getsize(artifact_path),
            "sha256": envelope["payload_sha256"],
            "worker_pid": os.getpid(),
        }
    except BaseException:
        for path in (partial, artifact_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        raise


class _ScopedFileResponse(FileResponse):
    """Starlette background tasks alone are not guaranteed on disconnected streams."""

    def __init__(self, *args, release, **kwargs):
        super().__init__(*args, **kwargs)
        self._release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


def _set_worker_limits(memory_bytes):
    # Source JSON can amplify well before the post-parse node guard. Bound each
    # isolated worker's address space before it reads any user artifact.
    import resource
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = memory_bytes if hard == resource.RLIM_INFINITY else min(memory_bytes, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


class _Runtime:
    def __init__(
        self,
        save_dir,
        task_prefix,
        max_workers,
        max_pending,
        max_session_bytes,
        cache_ttl_seconds,
        max_cache_bytes,
        cache_parent,
        worker_memory_bytes=2 * 1024**3,
    ):
        self.save_dir = save_dir
        self.task_prefix = task_prefix
        self.max_workers = max_workers
        self.max_pending = max_pending
        self.max_session_bytes = max_session_bytes
        self.cache_ttl_seconds = cache_ttl_seconds
        # Slots held during download reserve disk bytes before submitting any worker.
        self.max_artifact_bytes = max_cache_bytes // max_workers
        self.cache_dir = tempfile.mkdtemp(prefix="polar-bulk-v2-", dir=cache_parent)
        self.pool = ProcessPoolExecutor(
            max_workers=max_workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_set_worker_limits, initargs=(worker_memory_bytes,),
        )
        self.semaphore = asyncio.Semaphore(max_workers)
        self.admitted = 0
        self.active: set[str] = set()
        self.cleanup_tasks: set[asyncio.Task] = set()
        self.closed = False
        self.broken = False
        self.janitor = asyncio.create_task(self._janitor())

    def _release(self, path):
        if path not in self.active:
            return
        for item in (path, path + ".partial"):
            try:
                os.unlink(item)
            except FileNotFoundError:
                pass
        self.active.remove(path)
        self.admitted -= 1
        self.semaphore.release()

    async def _janitor(self):
        try:
            while True:
                await asyncio.sleep(min(self.cache_ttl_seconds, 30.0))
                now = time.time()
                for entry in os.scandir(self.cache_dir):
                    base = entry.path.removesuffix(".partial")
                    if (
                        base not in self.active
                        and now - entry.stat().st_mtime >= self.cache_ttl_seconds
                    ):
                        try:
                            os.unlink(entry.path)
                        except FileNotFoundError:
                            pass
        except asyncio.CancelledError:
            pass

    async def _finish_cancelled(self, future, path):
        try:
            await future
        except (Exception, asyncio.CancelledError):
            logger.debug("Cancelled bulk request worker completed with an error", exc_info=True)
        finally:
            self._release(path)

    async def prepare(self, task_id, session_id):
        if self.closed or self.admitted >= self.max_workers + self.max_pending:
            raise HTTPException(
                status_code=503, detail="Bulk workers busy", headers={"Retry-After": "1"}
            )
        self.admitted += 1
        try:
            await self.semaphore.acquire()
        except BaseException:
            self.admitted -= 1
            raise
        path = str(Path(self.cache_dir) / (uuid.uuid4().hex + ".json.gz"))
        self.active.add(path)
        try:
            future = asyncio.get_running_loop().run_in_executor(
                self.pool,
                _prepare_result,
                self.save_dir,
                self.task_prefix,
                task_id,
                session_id,
                self.max_session_bytes,
                path,
                self.max_artifact_bytes,
            )
        except BaseException:
            self._release(path)
            raise
        try:
            result = await asyncio.shield(future)
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(self._finish_cancelled(future, path))
            self.cleanup_tasks.add(cleanup)
            cleanup.add_done_callback(self.cleanup_tasks.discard)
            raise
        except BaseException:
            self._release(path)
            raise
        return _ScopedFileResponse(
            result["path"],
            media_type="application/json",
            release=lambda: self._release(path),
            headers={
                "Content-Encoding": "gzip",
                "Cache-Control": "no-store",
                "ETag": '"' + result["sha256"] + '"',
                "X-Polar-Bulk-Schema": "2",
                "Vary": "Accept-Encoding",
            },
        )

    async def close(self):
        self.closed = True
        self.janitor.cancel()
        await self.janitor
        # CPU worker shutdown must not block the server event loop.
        await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)
        if self.cleanup_tasks:
            await asyncio.gather(*self.cleanup_tasks, return_exceptions=True)
        shutil.rmtree(self.cache_dir, ignore_errors=True)


def create_app(
    save_dir: str | Path,
    task_prefix: str,
    *,
    max_workers: int = 2,
    max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
    max_pending: int = 64,
    cache_ttl_seconds: float = 60.0,
    max_cache_bytes: int = 512 * 1024 * 1024,
    cache_parent: str | None = None,
    worker_memory_bytes: int = 2 * 1024**3,
) -> FastAPI:
    """Create an isolated server; only lifespan startup creates processes/temp files."""
    for name, value, minimum in (
        ("max_workers", max_workers, 1),
        ("max_pending", max_pending, 0),
        ("max_session_bytes", max_session_bytes, 1),
        ("max_cache_bytes", max_cache_bytes, max_workers),
        ("worker_memory_bytes", worker_memory_bytes, 256 * 1024**2),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if max_pending > 1024 or max_workers > 64:
        raise ValueError("bulk admission limits exceed supported bounds")
    if not 0 < cache_ttl_seconds < float("inf"):
        raise ValueError("cache_ttl_seconds must be positive and finite")
    validate_identity(task_prefix, "validation", task_prefix)
    root = Path(save_dir).absolute()
    if not root.is_dir() or any(item.is_symlink() for item in (root, *root.parents)):
        raise ValueError("save_dir must be an existing non-symlink directory")

    @asynccontextmanager
    async def lifespan(app):
        runtime = _Runtime(
            str(root),
            task_prefix,
            max_workers,
            max_pending,
            max_session_bytes,
            cache_ttl_seconds,
            max_cache_bytes,
            cache_parent,
            worker_memory_bytes,
        )
        app.state.bulk_runtime = runtime
        try:
            yield
        finally:
            await runtime.close()

    app = FastAPI(title="Polar Bulk Results", version="2", lifespan=lifespan)

    @app.get("/health")
    async def health():
        runtime = app.state.bulk_runtime
        if getattr(runtime.pool, "_broken", False):
            runtime.broken = True
        if runtime.broken or runtime.closed:
            raise HTTPException(status_code=503, detail="Bulk worker pool unavailable; controlled restart required")
        return {
            "status": "degraded" if runtime.broken else "ok",
            "schema_version": 2,
            "max_workers": max_workers,
            "max_pending": max_pending,
            "worker_memory_bytes": worker_memory_bytes,
            "task_prefix": task_prefix,
            "max_session_bytes": max_session_bytes,
            "admitted": runtime.admitted,
            "active": len(runtime.active),
        }

    @app.get("/bulk/v2/tasks/{task_id}/sessions/{session_id}")
    async def get_session(task_id: str, session_id: str):
        try:
            validate_identity(task_id, session_id, task_prefix)
            return await app.state.bulk_runtime.prepare(task_id, session_id)
        except MemoryError as exc:
            raise HTTPException(status_code=422, detail="Bulk worker memory budget exceeded") from exc
        except BrokenProcessPool as exc:
            app.state.bulk_runtime.broken = True
            raise HTTPException(status_code=503, detail="Bulk process pool failed; controlled restart required") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Persisted session not found") from exc
        except BulkTransportError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Bulk worker failure for task=%s session=%s", task_id, session_id)
            raise HTTPException(status_code=503, detail="Bulk worker unavailable") from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--task-prefix", required=True, help="Required explicit new-run namespace")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-pending", type=int, default=64)
    parser.add_argument("--worker-memory-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--max-session-bytes", type=int, default=DEFAULT_MAX_SESSION_BYTES)
    parser.add_argument("--cache-ttl-seconds", type=float, default=60.0)
    parser.add_argument("--max-cache-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args()
    import uvicorn

    app = create_app(
        args.save_dir,
        args.task_prefix,
        max_workers=args.max_workers,
        max_pending=args.max_pending,
        max_session_bytes=args.max_session_bytes,
        cache_ttl_seconds=args.cache_ttl_seconds,
        max_cache_bytes=args.max_cache_bytes,
        worker_memory_bytes=args.worker_memory_bytes,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
