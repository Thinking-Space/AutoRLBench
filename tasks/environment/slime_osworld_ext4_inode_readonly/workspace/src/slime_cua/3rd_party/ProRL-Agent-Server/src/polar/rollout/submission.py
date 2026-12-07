"""Small, durable at-most-once acceptance protocol (not a task executor).

Only acceptance keys/digests are persisted, never prompts or credentials.
An acceptance left by a dead process is deliberately NOT replayed: its GUI
work may still exist. Operators must reconcile it rather than duplicate it.
"""
from __future__ import annotations

import anyio
import hashlib
import json
import sqlite3
from pathlib import Path

from starlette.responses import JSONResponse

SUBMIT_PATH = "/rollout/task/submit/v1"
DIGEST_HEADER = "x-polar-submission-digest"


class SubmissionConflict(ValueError):
    """Same key with different content or an unresolvable previous acceptance."""


def canonical_payload(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")


def payload_digest(payload: dict) -> str:
    return hashlib.sha256(canonical_payload(payload)).hexdigest()


class SubmissionLedger:
    """SQLite atomic claims, serialized by the owning manager's existing lock."""

    def __init__(self, path: Path, owner: str):
        path = Path(path)
        if str(path) == ":memory:":
            raise SubmissionConflict("Submission ledger must be a persistent file")
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.owner = owner
        self.db = sqlite3.connect(str(path), timeout=2, check_same_thread=False)
        mode = self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        self.db.execute("PRAGMA synchronous=FULL")
        if mode.lower() != "wal" or self.db.execute("PRAGMA synchronous").fetchone()[0] != 2:
            self.db.close()
            raise SubmissionConflict("Submission ledger requires WAL and synchronous FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS acceptance ("
                        "task_id TEXT PRIMARY KEY, digest TEXT NOT NULL, owner TEXT NOT NULL)")
        self.db.commit()

    def lookup(self, task_id: str):
        return self.db.execute("SELECT digest,owner FROM acceptance WHERE task_id=?",
                               (task_id,)).fetchone()

    def claim(self, task_id: str, digest: str) -> tuple[bool, str]:
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO acceptance(task_id,digest,owner) VALUES(?,?,?)",
                (task_id, digest, self.owner),
            )
            stored, owner = self.lookup(task_id)
            if stored != digest:
                raise SubmissionConflict("Task ID already accepted with different content")
            return cursor.rowcount == 1, owner

    def close(self):
        self.db.close()


class SubmissionDeadlineMiddleware:
    """Bound ONLY submit ingress/ACK, including the outer gzip body read.

    Registered after gzip so this is the outer middleware. Other routes,
    large result bodies and GUI execution budgets are entirely unchanged.
    This cooperative asyncio deadline cannot preempt blocking CPU/IO code.
    """
    def __init__(self, app, timeout: float = 45):
        self.app, self.timeout = app, timeout

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in {
            SUBMIT_PATH, "/rollout/task/submit",
        }:
            return await self.app(scope, receive, send)
        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        deadline = None
        try:
            # Coordinator images use Python3.10; AnyIO is already a required
            # Starlette/HTTPX dependency and provides the same cancel scope.
            with anyio.fail_after(self.timeout) as deadline:
                await self.app(scope, receive, tracked_send)
        except TimeoutError:
            if deadline is None or not deadline.cancel_called or started:
                raise
            await JSONResponse({"detail": "Submission ingress deadline exceeded"},
                               status_code=408)(scope, receive, send)
