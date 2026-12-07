"""Top-level task orchestration for rollout batches."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from polar.platform.compression import encode_json_body
from polar.platform.events import EventBus
from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import (
    SessionContext,
    SessionResult,
    SessionStatus,
    TaskRequest,
    TaskResult,
    TaskStatus,
)
from polar.rollout.logging_utils import short_metadata
from polar.rollout.pipeline import Pipeline
from polar.rollout.submission import SubmissionLedger, SubmissionConflict, payload_digest

logger = logging.getLogger(__name__)

_CALLBACK_TIMEOUT_SECONDS = 10.0


@dataclass(slots=True)
class _TaskRecord:
    task_id: str
    status: str
    total_sessions: int
    completed_sessions: int = 0
    errored_sessions: int = 0
    harness: str | None = None
    model: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    results: list[SessionResult] = field(default_factory=list)
    result_paths: list[str] = field(default_factory=list)
    session_states: dict[str, str] = field(default_factory=dict)
    # Stable dispatch order, never completion order. Manifests never traverse
    # heavy result objects and expose only atomically persisted episodes.
    session_order: list[str] = field(default_factory=list)
    persisted_sessions: set[str] = field(default_factory=set)
    result_files_expired: bool = False
    request_digest: str | None = None


def _harness_from_request(request: TaskRequest) -> str | None:
    if request.agent and request.agent.harness:
        return request.agent.harness
    return None


def _model_from_request(request: TaskRequest) -> str | None:
    if request.agent and request.agent.model_name:
        return request.agent.model_name
    return None


def _mean_reward(results: list[SessionResult]) -> float | None:
    rewards: list[float] = []
    for r in results:
        traces = r.trajectory.traces
        if traces and traces[-1].reward is not None:
            try:
                rewards.append(float(traces[-1].reward))
            except (TypeError, ValueError):
                pass
    if not rewards:
        return None
    return sum(rewards) / len(rewards)


def _mean_traces(results: list[SessionResult]) -> float | None:
    """Average number of traces per session for the task."""
    if not results:
        return None
    counts = [len(r.trajectory.traces) for r in results]
    return sum(counts) / len(counts)


def _mean_completions(results: list[SessionResult]) -> float | None:
    """Average number of raw completions (LLM requests) per session."""
    if not results:
        return None
    counts = [
        int(r.trajectory.metadata.get("record_count") or len(r.trajectory.traces))
        for r in results
    ]
    return sum(counts) / len(counts)


class RolloutManager:
    """Manage the lifecycle of rollout sessions for a single submitted task."""

    def __init__(
        self,
        *,
        pipeline: Pipeline,
        scheduler: NodeScheduler,
        event_bus: EventBus | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.scheduler = scheduler
        self.event_bus = event_bus or EventBus()
        self._tasks: dict[str, _TaskRecord] = {}
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._submission_owner = uuid.uuid4().hex
        configured_ledger = os.environ.get("POLAR_SUBMISSION_LEDGER_PATH")
        save_dir = getattr(pipeline, "save_dir", None)
        self._submission_ledger_path = (
            Path(configured_ledger) if configured_ledger else
            Path(save_dir) / ".submission-ledger.sqlite3" if save_dir else None
        )
        self._submission_ledger: SubmissionLedger | None = None
        self._retain_results = os.environ.get(
            "POLAR_ROLLOUT_RETAIN_RESULTS",
            "1",
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._result_retention_seconds = float(
            os.environ.get("POLAR_ROLLOUT_RESULT_RETENTION_SECONDS", "0")
        )
        if self._result_retention_seconds < 0:
            raise ValueError("POLAR_ROLLOUT_RESULT_RETENTION_SECONDS must be non-negative")
        self._result_file_retention_seconds = float(
            os.environ.get("POLAR_ROLLOUT_RESULT_FILE_RETENTION_SECONDS", "0")
        )
        if self._result_file_retention_seconds < 0:
            raise ValueError(
                "POLAR_ROLLOUT_RESULT_FILE_RETENTION_SECONDS must be non-negative"
            )
        self._evicted_results = 0
        self._evicted_result_files = 0

    def _evict_expired_results_locked(self, now: float) -> None:
        """Release terminal trajectory payloads after a bounded retry window.

        A 1000-step OSWorld run creates 16,000 task records and each task may
        contain hundreds of MiB of screenshots.  Keeping every fetched result
        indefinitely eventually OOMs the rollout coordinator.  A non-zero TTL
        retains terminal bodies long enough for Relay/HTTP retries while
        preserving the small task status record for observability.
        """
        ttl = self._result_retention_seconds
        file_ttl = self._result_file_retention_seconds
        for record in self._tasks.values():
            if (
                self._retain_results
                and ttl > 0
                and record.status in {"completed", "failed"}
                and record.results
                and now - record.updated_at >= ttl
            ):
                self._evicted_results += len(record.results)
                record.results.clear()
            if (
                file_ttl > 0
                and record.status in {"completed", "failed"}
                and record.result_paths
                and now - record.updated_at >= file_ttl
            ):
                for raw_path in record.result_paths:
                    path = Path(raw_path)
                    try:
                        path.unlink(missing_ok=True)
                        self._evicted_result_files += 1
                        # Session files are direct children of task_<id>.
                        # Remove the now-empty task directory without touching
                        # any unexpected sibling artifact.
                        try:
                            path.parent.rmdir()
                        except OSError:
                            pass
                    except OSError:
                        logger.warning(
                            "Failed to evict persisted rollout result %s",
                            path,
                            exc_info=True,
                        )
                record.result_paths.clear()
                record.persisted_sessions.clear()
                record.result_files_expired = True

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
                self._loop = loop
            except RuntimeError:
                return
        self.event_bus.publish_threadsafe(loop, event_type, payload)

    async def submit_task(self, request: TaskRequest, *, submission_digest: str | None = None) -> str:
        """Register a task and run it in the background. Returns task_id immediately."""
        self._loop = asyncio.get_running_loop()
        with self._lock:
            if self._submission_ledger is None and self._submission_ledger_path is not None:
                self._submission_ledger = SubmissionLedger(
                    self._submission_ledger_path, self._submission_owner,
                )
            ledger = self._submission_ledger
            existing = self._tasks.get(request.task_id)
            if submission_digest is not None:
                if ledger is None:
                    raise SubmissionConflict("Durable submission ledger is not configured")
                if existing is not None and existing.request_digest != submission_digest:
                    raise SubmissionConflict("Task ID already exists with different/legacy content")
                created, owner = ledger.claim(request.task_id, submission_digest)
                if not created:
                    if owner != self._submission_owner or existing is None:
                        raise SubmissionConflict("Prior acceptance requires operator reconciliation; not replayed")
                    return request.task_id
            else:
                # Both mutating routes atomically reserve the SAME key space.
                # A lookup-only guard races a v1 caller in another process.
                if ledger is not None:
                    created, _ = ledger.claim(
                        request.task_id, "legacy:" + payload_digest(request.model_dump(mode="json")),
                    )
                    if not created:
                        raise SubmissionConflict("Task ID is protected by durable acceptance")
                if existing is not None and existing.status == "running":
                    raise ValueError(f"task {request.task_id} is already running")
            self._tasks[request.task_id] = _TaskRecord(
                task_id=request.task_id,
                status="running",
                total_sessions=request.num_samples,
                harness=_harness_from_request(request),
                model=_model_from_request(request),
                request_digest=submission_digest,
            )
            # Schedule before observability callbacks: a logging/event failure
            # may lose the ACK but must not leave a falsely-live unscheduled task.
            try:
                asyncio.create_task(self._run_task_background(request))
            except BaseException:
                del self._tasks[request.task_id]
                raise  # Durable reservation stays fail-closed, never replayed.
        logger.info(
            "Rollout task submitted task_id=%s num_samples=%d timeout_seconds=%.1f "
            "harness=%s model=%s metadata=%s",
            request.task_id,
            request.num_samples,
            request.timeout_seconds,
            _harness_from_request(request),
            _model_from_request(request),
            short_metadata(request.metadata),
        )
        self._emit(
            "task.created",
            {
                "task_id": request.task_id,
                "status": "running",
                "harness": _harness_from_request(request),
                "model": _model_from_request(request),
                "num_samples": request.num_samples,
            },
        )
        return request.task_id

    async def _run_task_background(self, request: TaskRequest) -> None:
        """Execute a task in the background, updating the record on completion."""
        try:
            result = await self._execute_task(request)
            logger.info("Task %s completed with %d results", request.task_id, len(result.results))
        except Exception:
            logger.exception("Background task %s failed", request.task_id)
            self._emit("task.completed", {"task_id": request.task_id, "status": "failed"})
            return
        self._emit(
            "task.completed",
            {
                "task_id": request.task_id,
                "status": result.status,
                "completed_sessions": len(result.results),
            },
        )
        if request.callback_url:
            await self._post_callback(request.callback_url, result)

    async def _post_callback(self, callback_url: str, result: TaskResult) -> None:
        """Best-effort POST the terminal TaskResult to the trainer's callback URL."""
        try:
            async with httpx.AsyncClient(timeout=_CALLBACK_TIMEOUT_SECONDS) as client:
                body, headers = encode_json_body(result.model_dump(mode="json"))
                response = await client.post(
                    callback_url,
                    content=body,
                    headers=headers,
                )
                response.raise_for_status()
        except Exception:
            logger.warning(
                "Callback POST to %s failed for task %s; trainer must fall back to polling",
                callback_url,
                result.task_id,
                exc_info=True,
            )

    def session_state_changed(self, task_id: str, session_id: str, status: str) -> None:
        """Hook invoked from the pipeline whenever a session changes state."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is not None:
                record.session_states[session_id] = status
                record.updated_at = time.time()
        self._emit(
            "session.state_changed",
            {"task_id": task_id, "session_id": session_id, "status": status},
        )

    async def _execute_task(self, request: TaskRequest) -> TaskResult:
        sessions = [
            SessionContext(
                session_id=f"sk-polar-{uuid.uuid4()}",
                task_id=request.task_id,
                request=request,
            )
            for _ in range(request.num_samples)
        ]
        with self._lock:
            self._tasks[request.task_id].session_order = [s.session_id for s in sessions]

        async def _on_result(result: SessionResult) -> None:
            result_path = self.pipeline.result_path_for(result.task_id, result.session_id)
            with self._lock:
                record = self._tasks[request.task_id]
                record.completed_sessions += 1
                if result.status in {SessionStatus.ERROR, SessionStatus.TIMEOUT}:
                    record.errored_sessions += 1
                if self._retain_results:
                    record.results.append(result)
                record.updated_at = time.time()
                record.session_states[result.session_id] = str(result.status)
                if result_path is not None:
                    record.result_paths.append(result_path)
                    # Pipeline invokes us only after its atomic persistence.
                    record.persisted_sessions.add(result.session_id)
            self._emit(
                "session.state_changed",
                {
                    "task_id": result.task_id,
                    "session_id": result.session_id,
                    "status": str(result.status),
                },
            )
            self._emit(
                "task.updated",
                {
                    "task_id": request.task_id,
                    "completed_sessions": record.completed_sessions,
                    "total_sessions": record.total_sessions,
                },
            )

        try:
            results = await self.pipeline.run_batch(sessions, on_result=_on_result)
        except Exception:
            with self._lock:
                self._tasks[request.task_id].status = "failed"
                self._tasks[request.task_id].updated_at = time.time()
            raise

        ordered_results = list(results)
        stored_results = ordered_results if self._retain_results else []
        with self._lock:
            record = self._tasks[request.task_id]
            record.status = "completed"
            record.completed_sessions = len(ordered_results)
            record.results = list(stored_results)
            record.updated_at = time.time()
            result_paths = list(record.result_paths)

        return TaskResult(
            task_id=request.task_id,
            status="completed",
            results=stored_results,
            result_paths=result_paths,
        )

    def get_task(self, task_id: str) -> TaskStatus | None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return None
            return TaskStatus(
                task_id=record.task_id,
                status=record.status,
                total_sessions=record.total_sessions,
                completed_sessions=record.completed_sessions,
                results=list(record.results),
                result_paths=list(record.result_paths),
            )

    def get_task_summary(self, task_id: str) -> dict[str, object] | None:
        """Return progress without copying/serializing terminal trajectories.

        A completed OSWorld task can contain hundreds of MiB of multimodal
        trajectory JSON.  Pollers only need the four scalar fields below until
        the task becomes terminal; returning ``get_task`` for every poll makes
        the first terminal poll an accidental bulk-transfer request and can
        starve heartbeats on a single Azure Relay connection.
        """
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return None
            return {
                "task_id": record.task_id,
                "status": record.status,
                "total_sessions": record.total_sessions,
                "completed_sessions": record.completed_sessions,
            }

    def get_episode_manifest(self, task_id: str) -> dict[str, object] | None:
        """Small original-order view; never touch/copy/serialize trajectories.

        This is a ready-artifact signal, not permission to train or recycle a
        runtime. Final task status still waits the existing cleanup lifecycle.
        """
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return None
            if record.result_files_expired:
                raise FileNotFoundError("episode result retention expired")
            return {
                "schema": "polar.episodes.v2",
                "task_id": record.task_id,
                "status": record.status,
                "total_sessions": record.total_sessions,
                "completed_sessions": len(record.persisted_sessions),
                "sessions": [
                    {
                        "index": index,
                        "session_id": sid,
                        "ready": sid in record.persisted_sessions,
                        "status": record.session_states.get(sid, "REGISTERED"),
                    }
                    for index, sid in enumerate(record.session_order)
                ],
            }

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for record in self._tasks.values():
                out.append({
                    "task_id": record.task_id,
                    "status": record.status,
                    "harness": record.harness,
                    "model": record.model,
                    "num_samples": record.total_sessions,
                    "completed_sessions": record.completed_sessions,
                    "errored_sessions": record.errored_sessions,
                    "mean_reward": _mean_reward(record.results),
                    "mean_traces": _mean_traces(record.results),
                    "mean_completions": _mean_completions(record.results),
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                    "source": "live",
                })
            return out

    def list_sessions_for(self, task_id: str) -> list[dict[str, Any]] | None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                return None
            existing = {r.session_id: r for r in record.results}
            out: list[dict[str, Any]] = []
            for session_id, status in record.session_states.items():
                result = existing.get(session_id)
                if result is not None:
                    traces = result.trajectory.traces
                    reward = traces[-1].reward if traces else None
                    out.append({
                        "session_id": result.session_id,
                        "task_id": result.task_id,
                        "status": str(result.status),
                        "node_id": result.node_id,
                        "reward": reward,
                        "timing": result.timing.model_dump(),
                        "error": result.error,
                    })
                else:
                    out.append({
                        "session_id": session_id,
                        "task_id": task_id,
                        "status": status,
                    })
            return out

    def status(self) -> dict[str, object]:
        with self._lock:
            self._evict_expired_results_locked(time.time())
            task_statuses = {
                task_id: record.status
                for task_id, record in self._tasks.items()
            }
            retained_results = sum(len(record.results) for record in self._tasks.values())
        return {
            "tasks": task_statuses,
            "pipeline": self.pipeline.status(),
            "nodes": self.scheduler.stats(),
            "retention": {
                "enabled": bool(self._retain_results and self._result_retention_seconds > 0),
                "seconds": self._result_retention_seconds,
                "retained_results": retained_results,
                "evicted_results": self._evicted_results,
                "file_seconds": self._result_file_retention_seconds,
                "retained_result_files": sum(
                    len(record.result_paths) for record in self._tasks.values()
                ),
                "evicted_result_files": self._evicted_result_files,
            },
        }
