"""Dispatch + collect rollout pipeline for gateway nodes."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from polar.platform.events import EventBus
from polar.rollout.balancer import NodeScheduler
from polar.rollout.logging_utils import short_metadata, shorten_text
from polar.rollout.models import SessionContext, SessionDispatchRequest, SessionResult, SessionStatus
from polar.trajectory.models import Trajectory

logger = logging.getLogger(__name__)
_ADMISSION_WAIT_LOG_INTERVAL_SECONDS = 60.0
# One additive "Rollout session timeline" INFO line per terminal session
# (coordinator-side timestamps for attributing post-run gaps). Set to 0 to
# silence it; it never affects scheduling or results.
_SESSION_TIMELINE_LOG_ENV = "POLAR_ROLLOUT_SESSION_TIMELINE_LOG"
# Bound requests BEFORE entering httpcore: a large pool plus thousands of
# waiters makes its synchronous queue/connection scans starve the event loop.
_GATEWAY_REQUEST_CONCURRENCY = 128

ResultCallback = Callable[[SessionResult], Awaitable[None] | None]


def _trajectory_status(status: str) -> str:
    if status == SessionStatus.TIMEOUT:
        return SessionStatus.TIMEOUT
    if status == SessionStatus.COMPLETED:
        return SessionStatus.COMPLETED
    return SessionStatus.ERROR


class Pipeline:
    """Process rollout sessions by dispatching to gateway nodes and collecting results."""

    def __init__(
        self,
        *,
        callback_url: str,
        save_dir: str | None,
        scheduler: NodeScheduler,
        dispatch_poll_interval_seconds: float = 1.0,
        callback_grace_seconds: float = 180.0,
        event_bus: EventBus | None = None,
    ) -> None:
        self.callback_url = callback_url.rstrip("/")
        self.save_dir = Path(save_dir) if save_dir else None
        self.scheduler = scheduler
        self.dispatch_poll_interval_seconds = dispatch_poll_interval_seconds
        self.callback_grace_seconds = callback_grace_seconds
        self.event_bus = event_bus

        self._client: httpx.AsyncClient | None = None
        self._request_slots = asyncio.Semaphore(_GATEWAY_REQUEST_CONCURRENCY)
        self._started = False
        self._lifecycle_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[SessionResult]] = {}
        self._pending_lock = asyncio.Lock()

    async def _emit(self, event_type: str, payload: dict) -> None:
        if self.event_bus is not None:
            await self.event_bus.publish(event_type, payload)

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self._started:
                return
            # Session concurrency is not HTTP request concurrency. Queue
            # dispatch/poll/cleanup coroutines outside the shared HTTP pool;
            # only short gateway RPCs occupy these slots (not episode runs).
            self._client = httpx.AsyncClient(
                timeout=30.0,
                limits=httpx.Limits(
                    max_connections=_GATEWAY_REQUEST_CONCURRENCY,
                    max_keepalive_connections=_GATEWAY_REQUEST_CONCURRENCY,
                ),
            )
            self._started = True

    async def _gateway_request(
        self, method: str, url: str, *, timeout: float = 30.0, **kwargs
    ) -> httpx.Response:
        """Keep HTTP-pool waiters bounded, including failure confirmation RPCs.

        Admission has the same per-phase budget as the existing HTTP timeout.
        Cancellation/errors always return the slot; no extra retry is added.
        HTTPX buffers the response before returning, so the slot covers body IO.
        """
        client = self._client
        if client is None:
            raise RuntimeError("pipeline has not been started")
        try:
            await asyncio.wait_for(self._request_slots.acquire(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise httpx.PoolTimeout("gateway RPC admission timed out") from exc
        try:
            if self._client is not client:
                raise RuntimeError("pipeline closed while waiting for gateway RPC admission")
            return await client.request(method, url, timeout=timeout, **kwargs)
        finally:
            self._request_slots.release()

    async def close(self) -> None:
        async with self._lifecycle_lock:
            if not self._started:
                return
            async with self._pending_lock:
                for future in self._pending.values():
                    if not future.done():
                        future.cancel()
                self._pending.clear()
            if self._client is not None:
                await self._client.aclose()
                self._client = None
            self._started = False

    async def run_batch(
        self,
        sessions: list[SessionContext],
        *,
        on_result: ResultCallback | None = None,
    ) -> list[SessionResult]:
        await self.start()
        return await asyncio.gather(
            *(self._dispatch_and_collect(session, on_result) for session in sessions)
        )

    async def accept_callback_result(self, result: SessionResult) -> bool:
        async with self._pending_lock:
            future = self._pending.get(result.session_id)
            if future is None or future.done():
                return False
            future.set_result(result)
            return True

    def status(self) -> dict[str, object]:
        result: dict[str, object] = {"pending_sessions": len(self._pending)}
        # Read-only capacity telemetry for the result-persistence filesystem.
        # GPU checkpoint headroom does not cover this CPU-host mount. Keep an
        # observation failure explicit, rather than treating it as zero space.
        if self.save_dir is not None:
            storage: dict[str, object] = {"path": str(self.save_dir)}
            try:
                usage = shutil.disk_usage(self.save_dir)
                fs = os.statvfs(self.save_dir)
                storage.update(total_bytes=usage.total, used_bytes=usage.used,
                               free_bytes=usage.free, free_inodes=fs.f_favail)
            except OSError as exc:
                storage.update(observation_error=type(exc).__name__, errno=exc.errno)
            result["result_storage"] = storage
        return result

    def result_path_for(self, task_id: str, session_id: str) -> str | None:
        path = self._result_path(task_id, session_id)
        return None if path is None else str(path)

    async def _dispatch_and_collect(
        self,
        session: SessionContext,
        callback: ResultCallback | None,
    ) -> SessionResult:
        if self._client is None:
            raise RuntimeError("pipeline has not been started")

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        session.completion_future = future
        async with self._pending_lock:
            self._pending[session.session_id] = future

        session.timer.mark("dispatch", "started")
        logger.info(
            "Rollout session stage task_id=%s session_id=%s stage=DISPATCHING metadata=%s",
            session.task_id,
            session.session_id,
            short_metadata(session.request.metadata),
        )
        await self._emit(
            "session.state_changed",
            {"task_id": session.task_id, "session_id": session.session_id, "status": "DISPATCHING"},
        )
        try:
            dispatch_request = await self._dispatch_session(session)
            session.timer.mark("dispatch", "finished")
            logger.info(
                "Rollout session stage task_id=%s session_id=%s stage=REGISTERED "
                "node_id=%s gateway_url=%s metadata=%s",
                session.task_id,
                session.session_id,
                session.node_id,
                session.gateway_url,
                short_metadata(session.request.metadata),
            )
            await self._emit(
                "session.state_changed",
                {
                    "task_id": session.task_id,
                    "session_id": session.session_id,
                    "status": "REGISTERED",
                    "node_id": session.node_id,
                },
            )
            result = await self._wait_for_result(session, dispatch_request, future)
        except TimeoutError as exc:
            session.timer.mark("coordinator_result", "timeout")
            logger.warning("Session %s timed out in rollout pipeline", session.session_id)
            result = self._failure_result(session, status=SessionStatus.TIMEOUT, error=str(exc))
        except Exception as exc:
            session.timer.mark("coordinator_result", "error")
            logger.exception("Dispatch failed for session %s", session.session_id)
            result = self._failure_result(session, error=str(exc))
        finally:
            async with self._pending_lock:
                self._pending.pop(session.session_id, None)

        logger.info(
            "Rollout session terminal task_id=%s session_id=%s status=%s node_id=%s "
            "error=%s metadata=%s",
            result.task_id,
            result.session_id,
            result.status,
            result.node_id,
            shorten_text(result.error),
            short_metadata(result.metadata),
        )
        await asyncio.to_thread(self._persist_result, result)
        self._log_session_timeline(session, result)
        session.rollout_result = result
        try:
            if callback is not None:
                maybe_awaitable = callback(result)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            return result
        finally:
            await self._cleanup_session(session)

    async def _dispatch_session(self, session: SessionContext) -> SessionDispatchRequest:
        if self._client is None:
            raise RuntimeError("pipeline has not been started")

        # Projected balancing tracks each reservation by session until it is
        # confirmed or released; legacy keeps its exact historical calls.
        projected = bool(getattr(self.scheduler, "projected", False))
        wait_started = time.monotonic()
        last_wait_log = 0.0
        while True:
            node = (
                self.scheduler.acquire_node(session_id=session.session_id)
                if projected
                else self.scheduler.acquire_node()
            )
            if node is None:
                now = time.monotonic()
                if (
                    last_wait_log == 0.0
                    or now - last_wait_log >= _ADMISSION_WAIT_LOG_INTERVAL_SECONDS
                ):
                    logger.info(
                        "Rollout session waiting_for_admission task_id=%s session_id=%s "
                        "waited_seconds=%.1f scheduler=%s metadata=%s",
                        session.task_id,
                        session.session_id,
                        now - wait_started,
                        self._scheduler_wait_summary(),
                        short_metadata(session.request.metadata),
                    )
                    last_wait_log = now
                remaining_timeout = self._remaining_timeout_seconds(session)
                await asyncio.sleep(min(self.dispatch_poll_interval_seconds, remaining_timeout))
                continue

            session.node_id = node.node_id
            session.gateway_url = node.gateway_url
            session.timer.mark("coordinator_node", "acquired")
            dispatch_timeout = self._remaining_timeout_seconds(session)
            logger.info(
                "Rollout session dispatching task_id=%s session_id=%s node_id=%s "
                "gateway_url=%s waited_seconds=%.1f metadata=%s",
                session.task_id,
                session.session_id,
                node.node_id,
                node.gateway_url,
                time.monotonic() - wait_started,
                short_metadata(session.request.metadata),
            )
            dispatch_request = SessionDispatchRequest(
                session_id=session.session_id,
                task_id=session.task_id,
                instruction=session.request.instruction,
                remaining_timeout_seconds=session.request.timeout_seconds,
                callback_url=self.callback_url,
                runtime=session.request.runtime,
                agent=session.request.agent,
                builder=session.request.builder,
                evaluator=session.request.evaluator,
                metadata=dict(session.request.metadata),
            )
            # Legacy never settles a reservation here (heartbeats reset it).
            settled = not projected
            try:
                try:
                    response = await self._gateway_request(
                        "POST", f"{node.gateway_url}/sessions",
                        json=dispatch_request.model_dump(mode="json"),
                        timeout=min(30.0, dispatch_timeout),
                    )
                    response.raise_for_status()
                    logger.info(
                        "Rollout session gateway_accepted task_id=%s session_id=%s "
                        "node_id=%s gateway_url=%s",
                        session.task_id,
                        session.session_id,
                        node.node_id,
                        node.gateway_url,
                    )
                    if projected:
                        self.scheduler.confirm_dispatch(
                            node.node_id, session_id=session.session_id
                        )
                        settled = True
                    return dispatch_request
                except Exception as exc:
                    if await self._accepted_duplicate_dispatch(
                        exc, node.gateway_url, session, dispatch_request
                    ):
                        if projected:
                            self.scheduler.confirm_dispatch(
                                node.node_id, session_id=session.session_id
                            )
                            settled = True
                        return dispatch_request
                    if projected:
                        self.scheduler.release_reservation(
                            node.node_id, session_id=session.session_id
                        )
                        settled = True
                    else:
                        self.scheduler.release_reservation(node.node_id)
                    self.scheduler.mark_unhealthy(node.node_id)
                    logger.warning(
                        "Rollout session dispatch_attempt_failed task_id=%s session_id=%s "
                        "node_id=%s gateway_url=%s error=%s",
                        session.task_id,
                        session.session_id,
                        node.node_id,
                        node.gateway_url,
                        shorten_text(exc),
                    )
                    try:
                        remaining_timeout = self._remaining_timeout_seconds(session)
                    except TimeoutError:
                        raise TimeoutError(
                            "session timeout expired before gateway dispatch completed"
                        ) from exc
                    await asyncio.sleep(
                        min(self.dispatch_poll_interval_seconds, remaining_timeout)
                    )
                    session.node_id = None
                    session.gateway_url = None
            finally:
                if not settled:
                    # Projected only: cancellation (or a BaseException) before
                    # the reservation was settled must not leak it.
                    self.scheduler.release_reservation(
                        node.node_id, session_id=session.session_id
                    )

    async def _accepted_duplicate_dispatch(
        self,
        exc: Exception,
        gateway_url: str,
        session: SessionContext,
        dispatch_request: SessionDispatchRequest,
    ) -> bool:
        """Treat dispatch errors after gateway accept as successful dispatch.

        A gateway can accept a session and still have the rollout server's POST
        fail before the acknowledgement arrives. A later retry of the same
        single-use session id usually returns 409. If the gateway reports that
        the session belongs to this task, the rollout server should continue to
        wait for its result instead of retrying forever.
        """
        if self._client is None:
            return False

        try:
            response = await self._gateway_request(
                "GET", f"{gateway_url}/sessions/{session.session_id}",
                timeout=5.0,
            )
            response.raise_for_status()
        except Exception:
            log = logger.debug
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 409:
                log = logger.warning
            log(
                "Failed to confirm duplicate dispatch for session %s",
                session.session_id,
                exc_info=True,
            )
            return False

        payload = response.json()
        if payload.get("task_id") != dispatch_request.task_id:
            logger.warning(
                "Duplicate session id %s exists on %s for task %s, expected %s",
                session.session_id,
                gateway_url,
                payload.get("task_id"),
                dispatch_request.task_id,
            )
            return False

        logger.info(
            "Confirmed duplicate dispatch for task %s session %s on %s; continuing to wait for result",
            session.task_id,
            session.session_id,
            gateway_url,
        )
        return True

    async def _wait_for_result(
        self,
        session: SessionContext,
        dispatch_request: SessionDispatchRequest,
        future: asyncio.Future[SessionResult],
    ) -> SessionResult:
        if session.gateway_url is None:
            raise RuntimeError("session gateway_url was not assigned")

        # Interleave callback-wait and gateway-poll so the poll path is a
        # live safety net (not dead code). Covers two races:
        #   1. Callback HTTP POST dropped/delayed — poll GET finds the result.
        #   2. Gateway flips status→terminal a tick before serializing the
        #      result payload — we re-poll next iteration instead of
        #      synthesizing a failure.
        # REGISTERED/READY are gateway queue time before the agent loop runs.
        # Keep measuring them in session timing, but do not spend the public
        # execution timeout until the gateway reports RUNNING.
        execution_timeout_started = False
        callback_deadline: float | None = None
        # REGISTERED/READY polling is only a safety net while waiting for the
        # callback.  Polling every 0.5s from hundreds of sessions creates a
        # request storm and competes with dispatch for the shared HTTP pool.
        pre_init_poll_interval = max(self.dispatch_poll_interval_seconds, 2.0)
        result_poll_interval = max(self.dispatch_poll_interval_seconds, 5.0)
        last_logged_status: str | None = SessionStatus.REGISTERED

        while True:
            if execution_timeout_started:
                assert callback_deadline is not None
                remaining = callback_deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait_timeout = min(result_poll_interval, remaining)
            else:
                wait_timeout = pre_init_poll_interval
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(future),
                    timeout=wait_timeout,
                )
                session.timer.mark("coordinator_result", "callback")
                return result
            except asyncio.TimeoutError:
                pass
            try:
                status, result = await self._poll_session_state(session, timeout=30.0)
            except Exception as exc:
                logger.debug(
                    "poll_session_result failed for session %s: %s",
                    session.session_id,
                    exc,
                )
                status = None
                result = None
            if result is not None:
                if not future.done():
                    future.set_result(result)
                session.timer.mark("coordinator_result", "poll")
                return result
            if status is not None and status != last_logged_status:
                logger.info(
                    "Rollout session gateway_status task_id=%s session_id=%s "
                    "node_id=%s status=%s",
                    session.task_id,
                    session.session_id,
                    session.node_id,
                    status,
                )
                last_logged_status = status
            if (
                not execution_timeout_started
                and status is not None
                and str(status) == str(SessionStatus.RUNNING)
            ):
                session.deadline_monotonic = (
                    time.monotonic() + session.request.timeout_seconds
                )
                callback_deadline = self._callback_deadline_monotonic(session)
                execution_timeout_started = True
                session.timer.mark("coordinator_running", "seen")
                logger.info(
                    "Rollout session execution_timeout_started task_id=%s session_id=%s "
                    "node_id=%s status=%s timeout_seconds=%.1f callback_grace_seconds=%.1f",
                    session.task_id,
                    session.session_id,
                    session.node_id,
                    status,
                    session.request.timeout_seconds,
                    self.callback_grace_seconds,
                )

        raise TimeoutError(
            f"session {dispatch_request.session_id} did not return a terminal result "
            "before the callback deadline"
        )

    async def _poll_session_state(
        self,
        session: SessionContext,
        *,
        timeout: float,
    ) -> tuple[str | None, SessionResult | None]:
        if self._client is None:
            raise RuntimeError("pipeline has not been started")
        if session.gateway_url is None:
            raise RuntimeError("session gateway_url was not assigned")

        response = await self._gateway_request(
            "GET", f"{session.gateway_url}/sessions/{session.session_id}",
            timeout=min(30.0, timeout),
        )
        response.raise_for_status()
        payload = response.json()
        status = payload.get("status")
        result_payload = payload.get("result")
        status_value = str(status) if status is not None else None
        if isinstance(result_payload, dict):
            return status_value, SessionResult.model_validate(result_payload)
        # Gateway may flip status→terminal before the result payload is
        # serialized into the GET response. Returning None here keeps the
        # outer loop polling until either the payload lands or the callback
        # deadline expires — preventing synthesized empty-trace "failures"
        # that poisoned GRPO batches (see feedback_sglang_tool_parser.md
        # et al).
        return status_value, None

    async def _poll_session_result(
        self,
        session: SessionContext,
        *,
        timeout: float,
    ) -> SessionResult | None:
        _, result = await self._poll_session_state(session, timeout=timeout)
        return result

    @staticmethod
    def _log_session_timeline(session: SessionContext, result: SessionResult) -> None:
        """Additive coordinator-side timeline; never raises, never mutates state.

        ``unattributed_s`` is result arrival minus gateway accept minus the
        gateway's own q+init+run+post phases: READY wait for a RUN slot,
        POST_RUN queue wait, result push/poll latency and callback handling.
        When RUNNING was observed (2 s poll granularity) it is split into
        ``pre_run_unattributed_s`` (~READY wait: RUNNING seen - accept - q -
        init) and ``post_run_unattributed_s`` (~POST_RUN queue + result
        publication: arrival - RUNNING seen - run - post).
        """
        try:
            if os.environ.get(_SESSION_TIMELINE_LOG_ENV, "1").strip() == "0":
                return
            timer = session.timer
            now = time.monotonic()
            started = timer.mark_value("dispatch_started")
            acquired = timer.mark_value("coordinator_node_acquired")
            accepted = timer.mark_value("dispatch_finished")
            running = timer.mark_value("coordinator_running_seen")
            source, received = "none", None
            for candidate in ("callback", "poll", "timeout", "error"):
                value = timer.mark_value(f"coordinator_result_{candidate}")
                if value is not None:
                    source, received = candidate, value
                    break

            def span(start: float | None, end: float | None) -> str:
                if start is None or end is None:
                    return "na"
                return f"{max(0.0, end - start):.1f}"

            timing = result.timing
            phases_s = (
                timing.register_to_init_queue_ms
                + timing.init_ms
                + timing.run_ms
                + timing.postrun_ms
            ) / 1000.0
            unattributed = (
                "na"
                if accepted is None or received is None
                else f"{(received - accepted) - phases_s:.1f}"
            )
            before_run_s = (timing.register_to_init_queue_ms + timing.init_ms) / 1000.0
            run_and_post_s = (timing.run_ms + timing.postrun_ms) / 1000.0
            pre_run = (
                "na"
                if accepted is None or running is None
                else f"{(running - accepted) - before_run_s:.1f}"
            )
            post_run = (
                "na"
                if running is None or received is None
                else f"{(received - running) - run_and_post_s:.1f}"
            )
            logger.info(
                "Rollout session timeline task_id=%s session_id=%s node_id=%s status=%s "
                "result_source=%s admission_wait_s=%s dispatch_http_s=%s "
                "running_seen_after_accept_s=%s result_after_accept_s=%s "
                "gateway_q_s=%.1f gateway_init_s=%.1f gateway_run_s=%.1f "
                "gateway_post_s=%.1f unattributed_s=%s pre_run_unattributed_s=%s "
                "post_run_unattributed_s=%s persist_s=%s accepted_at=%s",
                result.task_id,
                result.session_id,
                result.node_id,
                result.status,
                source,
                span(started, acquired),
                span(acquired, accepted),
                span(accepted, running),
                span(accepted, received),
                timing.register_to_init_queue_ms / 1000.0,
                timing.init_ms / 1000.0,
                timing.run_ms / 1000.0,
                timing.postrun_ms / 1000.0,
                unattributed,
                pre_run,
                post_run,
                span(received, now),
                "na" if accepted is None else f"{time.time() - (now - accepted):.3f}",
            )
        except Exception:
            logger.debug("Session timeline logging failed", exc_info=True)

    def _remaining_timeout_seconds(self, session: SessionContext) -> float:
        remaining = session.deadline_monotonic - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("session timeout expired")
        return remaining

    def _scheduler_wait_summary(self) -> dict[str, int]:
        nodes = self.scheduler.list_nodes()
        return {
            "nodes": len(nodes),
            "healthy": sum(1 for node in nodes if node.healthy),
            "draining": sum(1 for node in nodes if node.draining),
            "active_or_reserved": sum(
                node.metrics.total_sessions + node.dispatch_reservations
                for node in nodes
            ),
            "admission_capacity": sum(
                node.max_init_workers
                + node.ready_buffer_target
                + node.max_run_workers
                + node.max_postrun_workers
                for node in nodes
            ),
        }

    def _callback_deadline_monotonic(self, session: SessionContext) -> float:
        return session.deadline_monotonic + self.callback_grace_seconds

    def _remaining_callback_window_seconds(self, session: SessionContext) -> float:
        remaining = self._callback_deadline_monotonic(session) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("session callback deadline expired")
        return remaining

    async def _cleanup_session(self, session: SessionContext) -> None:
        if self._client is None or session.gateway_url is None:
            return

        try:
            response = await self._gateway_request(
                "DELETE", f"{session.gateway_url}/sessions/{session.session_id}"
            )
            if response.status_code not in {200, 404}:
                response.raise_for_status()
        except Exception:
            logger.warning(
                "Failed to clean up session %s on gateway %s",
                session.session_id,
                session.gateway_url,
                exc_info=True,
            )

    def _persist_result(self, result: SessionResult) -> None:
        path = self._result_path(result.task_id, result.session_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.environ.get("POLAR_ROLLOUT_EPISODE_TRANSPORT", "0") != "1":
            # Preserve legacy file modes/reader access and exact artifact shape.
            path.write_text(json.dumps(self._storage_payload(result), separators=(",", ":"), default=str))
            return
        # V2's isolated bulk process reads this file instead of a live Python
        # result object. Preserve the FULL wire value: the legacy artifact
        # deliberately strips trajectory.status/error and is not lossless.
        payload = (
            result.model_dump(mode="json")
            if os.environ.get("POLAR_ROLLOUT_EPISODE_TRANSPORT", "0") == "1"
            else self._storage_payload(result)
        )
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=".episode-", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, separators=(",", ":"), default=str)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _result_path(self, task_id: str, session_id: str) -> Path | None:
        if self.save_dir is None:
            return None
        return self.save_dir / f"task_{task_id}" / f"ses_{session_id}.json"

    @staticmethod
    def _storage_payload(result: SessionResult) -> dict[str, object]:
        """Return the persisted session artifact shape.

        The on-disk rollout result keeps session-level status/error only.
        Trajectory payloads store the structured trace data without duplicating
        terminal status information.
        """
        payload = result.model_dump(mode="json")
        trajectory = payload.get("trajectory")
        if isinstance(trajectory, dict):
            trajectory.pop("status", None)
            trajectory.pop("error", None)
        return payload

    @staticmethod
    def _failure_result(
        session: SessionContext,
        *,
        status: str = SessionStatus.ERROR,
        error: str,
    ) -> SessionResult:
        return SessionResult(
            session_id=session.session_id,
            task_id=session.task_id,
            status=_trajectory_status(status),
            trajectory=Trajectory(
                status=_trajectory_status(status),
                metadata={
                    "builder": session.request.builder.strategy,
                    "record_count": 0,
                    "task_metadata": dict(session.request.metadata),
                    "synthetic_result": True,
                    "timeout_source": (
                        "rollout_pipeline_timeout"
                        if status == SessionStatus.TIMEOUT
                        else "rollout_pipeline_error"
                    ),
                    "raw_completion_count": 0,
                    "evaluation_missing_reason": "no_gateway_result",
                },
                traces=[],
                error=error,
            ),
            timing=session.timer.to_session_timing(),
            node_id=session.node_id,
            error=error,
            metadata=dict(session.request.metadata),
        )
