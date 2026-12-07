"""Opt-in, incremental episode collection over separate control and bulk clients.

An episode callback is only local preprocessing: task/group acceptance and all
policy/reward publication remain the caller's responsibility after this returns.
There is deliberately no legacy fallback or task resubmission here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import quote, urlsplit

import httpx
from pydantic import ValidationError

from slime_bridge.priority_gate import acquire_slot
from slime_bridge.submission import SubmissionError, submit_task
from polar.rollout.models import SessionResult, SessionStatus, TaskResult
from polar.rollout.result_transport import BulkTransportError, unpack_session

_T = TypeVar("_T")
logger = logging.getLogger(__name__)
_TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_SESSION_STATUSES = frozenset(SessionStatus)
# GUI episodes may run for hours; a small manifest GET must not inherit that
# budget. Each attempt includes pool/connect/headers/body, including slow drips.
_MANIFEST_REQUEST_TIMEOUT_SECONDS = 60.0
_EPISODE_FETCH_TIMEOUT_SECONDS = 180.0
_TRANSIENT_TRANSPORT = (
    httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError,
)


class EpisodeTransportError(ValueError):
    """Fatal incremental-transport failure; never drop/retry the sampler group."""


@dataclass(frozen=True, slots=True)
class EpisodeTiming:
    """Durations in milliseconds; ready_ms is relative to collection start.

    The optional ``*_at`` fields are wall-clock epoch seconds (telemetry only,
    for cross-host alignment): manifest-ready observed, fetch slot acquired,
    fetch finished, decode finished, conversion slot acquired, conversion done.
    """

    ready_ms: float
    fetch_ms: float
    decode_ms: float
    callback_ms: float
    wire_bytes: int
    payload_bytes: int
    ready_at: float | None = None
    fetch_started_at: float | None = None
    fetch_finished_at: float | None = None
    decode_finished_at: float | None = None
    convert_started_at: float | None = None
    convert_finished_at: float | None = None


@dataclass(frozen=True, slots=True)
class EpisodeCollectionResult:
    task_result: TaskResult
    callback_results: list[Any]
    episode_timings: list[EpisodeTiming]
    submit_ms: float
    poll_ms: float
    polls: int
    total_ms: float
    # Wall-clock epoch seconds (telemetry only).
    submit_started_at: float | None = None
    submit_finished_at: float | None = None
    finished_at: float | None = None


async def _joined_thread(function: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Do not release a CPU/memory semaphore while its canceled thread still runs.

    Cancellation/deadline propagation can be delayed until bounded synchronous
    work finishes. Python cannot interrupt a running thread safely.
    """
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        # Retrieve a thread failure even when cancellation wins the race.
        if not worker.cancelled():
            worker.exception()
        raise


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EpisodeTransportError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise EpisodeTransportError(f"nonfinite JSON constant: {value}")


def _decode_json(raw: bytes, encoding: str, max_bytes: int) -> tuple[dict[str, Any], int]:
    try:
        if encoding == "gzip":
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            data = decoder.decompress(raw, max_bytes + 1)
            if len(data) > max_bytes or decoder.unconsumed_tail:
                raise EpisodeTransportError("decompressed response exceeds byte limit")
            if not decoder.eof or decoder.unused_data:
                raise EpisodeTransportError("truncated or trailing gzip response")
        elif encoding in ("", "identity"):
            data = raw
        else:
            raise EpisodeTransportError(f"unsupported response content-encoding: {encoding}")
        if len(data) > max_bytes:
            raise EpisodeTransportError("response exceeds decompressed byte limit")
        decoded = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
        if not isinstance(decoded, dict):
            raise EpisodeTransportError("response must be a JSON object")
        return decoded, len(data)
    except (ValueError, UnicodeError, zlib.error, RecursionError) as exc:
        raise EpisodeTransportError(f"invalid JSON/gzip response: {exc}") from exc


def _decode_session(
    raw: bytes,
    encoding: str,
    max_session_bytes: int,
    task_id: str,
    session_id: str,
    expected_status: str,
) -> tuple[SessionResult, int]:
    envelope, payload_bytes = _decode_json(raw, encoding, max_session_bytes)
    try:
        payload = unpack_session(
            envelope,
            expected_task_id=task_id,
            expected_session_id=session_id,
            max_session_bytes=max_session_bytes,
        )
        result = SessionResult.model_validate(payload)
    except (BulkTransportError, ValidationError) as exc:
        raise EpisodeTransportError(f"invalid session {session_id}: {exc}") from exc
    if result.task_id != task_id or result.session_id != session_id:
        raise EpisodeTransportError("session identity does not match requested artifact")
    if result.status not in SessionStatus.terminal() or result.status != expected_status:
        raise EpisodeTransportError("session status is nonterminal or differs from ready manifest")
    return result, payload_bytes


def _url_component(value):
    try:
        return quote(value, safe="")
    except (UnicodeError, TypeError, ValueError) as exc:
        raise EpisodeTransportError("invalid URL identity component") from exc


async def _request_raw(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_wire_bytes: int,
    max_retries: int,
    retry_backoff: float,
    request_timeout_seconds: float,
    content: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    """Read raw wire bytes, never HTTPX's unbounded automatic decompression."""
    if (type(request_timeout_seconds) not in (int, float)
            or not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0):
        raise EpisodeTransportError("request timeout must be finite and positive")
    for attempt in range(max_retries + 1):
        request_started = time.monotonic()
        request_deadline = asyncio.timeout(request_timeout_seconds)
        try:
            async with request_deadline, client.stream(
                method,
                url,
                content=content,
                headers={"Accept-Encoding": "gzip", **(headers or {})},
                follow_redirects=False,
                timeout=request_timeout_seconds,
            ) as response:
                # A pin/unpin by the independent archive spool may change ctime
                # during a bulk read. Never relax checks; re-read the same object.
                # Restrict to GET, a known bulk route, and exact server diagnostics.
                if (response.status_code == 422 and method == "GET"
                        and urlsplit(url).path.startswith("/bulk/v2/tasks/")
                        and "/sessions/" in urlsplit(url).path
                        and not response.headers.get("content-encoding")):
                    body = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(body) + len(chunk) > 1024:
                            raise EpisodeTransportError("oversized HTTP 422 diagnostic")
                        body.extend(chunk)
                    try:
                        detail = json.loads(body)
                    except (ValueError, UnicodeError):
                        detail = None
                    if detail in ({"detail": "Source changed during read or exceeded byte limit"},
                                  {"detail": "Bulk worker memory budget exceeded"}):
                        response.raise_for_status()  # Existing bounded transport retries.
                if response.status_code in _TRANSIENT_STATUS:
                    response.raise_for_status()
                if response.status_code != 200:
                    raise EpisodeTransportError(
                        f"{method} {url}: nonretryable HTTP {response.status_code}"
                    )
                length = response.headers.get("content-length")
                if length is not None:
                    if not length.isascii() or len(length) > 20 or not length.isdecimal() or int(length) > max_wire_bytes:
                        raise EpisodeTransportError("invalid or oversized response content-length")
                raw = bytearray()
                async for chunk in response.aiter_raw():
                    if len(raw) + len(chunk) > max_wire_bytes:
                        raise EpisodeTransportError("response exceeds compressed/wire byte limit")
                    raw.extend(chunk)
                return bytes(raw), response.headers.get("content-encoding", "").strip().lower()
        except (TimeoutError, httpx.TransportError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, TimeoutError) and not request_deadline.expired():
                raise  # Do not relabel an unrelated transport implementation error.
            if not isinstance(exc, (TimeoutError, *_TRANSIENT_TRANSPORT, httpx.HTTPStatusError)):
                raise EpisodeTransportError(f"{method} {url}: nonretryable transport error") from exc
            if attempt == max_retries:
                raise EpisodeTransportError(
                    f"{method} {url}: transport retries exhausted after {attempt + 1} attempt(s)"
                ) from exc
            logger.warning(
                "Episode GET retry path=%s attempt=%d/%d reason=%s elapsed_s=%.3f budget_s=%.1f",
                urlsplit(url).path, attempt + 1, max_retries + 1, type(exc).__name__,
                time.monotonic() - request_started, request_timeout_seconds,
            )
        except httpx.StreamError as exc:
            raise EpisodeTransportError(f"{method} {url}: invalid raw response stream") from exc
        await asyncio.sleep(retry_backoff * (2**attempt))
    raise AssertionError("unreachable")


def _manifest_slots(
    manifest: dict[str, Any],
    task_id: str,
    expected_count: int,
    previous: list[dict[str, Any]] | None,
    previous_completed: int,
) -> list[dict[str, Any]]:
    if manifest.get("schema") != "polar.episodes.v2" or manifest.get("task_id") != task_id:
        raise EpisodeTransportError("manifest schema/task identity mismatch")
    status = manifest.get("status")
    if not isinstance(status, str) or status not in {"running", "completed", "failed"}:
        raise EpisodeTransportError("invalid manifest task status")
    count = manifest.get("total_sessions")
    completed = manifest.get("completed_sessions")
    if type(count) is not int or count != expected_count:
        raise EpisodeTransportError("manifest total_sessions differs from dispatch count")
    if type(completed) is not int or not previous_completed <= completed <= expected_count:
        raise EpisodeTransportError("invalid/regressing manifest completed_sessions")
    slots = manifest.get("sessions")
    if not isinstance(slots, list):
        raise EpisodeTransportError("manifest sessions must be a list")
    if not slots and status == "running" and completed == 0 and previous is None:
        return []  # The server may still be allocating the original dispatch slots.
    if len(slots) != expected_count:
        raise EpisodeTransportError("manifest slots incomplete or dispatch order regressed")
    identities: set[str] = set()
    ready_count = 0
    for index, slot in enumerate(slots):
        if not isinstance(slot, dict) or type(slot.get("index")) is not int:
            raise EpisodeTransportError("invalid manifest slot/index")
        session_id = slot.get("session_id")
        if slot["index"] != index:
            raise EpisodeTransportError("manifest dispatch order changed")
        if not isinstance(session_id, str) or not session_id or session_id in identities:
            raise EpisodeTransportError("invalid/duplicate manifest session identity")
        identities.add(session_id)
        if type(slot.get("ready")) is not bool:
            raise EpisodeTransportError("manifest ready must be boolean")
        if not isinstance(slot.get("status"), str) or slot["status"] not in _SESSION_STATUSES:
            raise EpisodeTransportError("invalid manifest session status")
        if slot["ready"]:
            ready_count += 1
            if slot["status"] not in SessionStatus.terminal():
                raise EpisodeTransportError("ready manifest session is nonterminal")
        if previous is not None:
            old = previous[index]
            if old["session_id"] != session_id:
                raise EpisodeTransportError("manifest session identity changed")
            if old["ready"] and (
                not slot["ready"] or slot["status"] != old["status"]
            ):
                raise EpisodeTransportError("manifest ready/status regressed")
    if ready_count != completed:
        raise EpisodeTransportError("manifest completed_sessions differs from ready count")
    if status != "running" and ready_count != expected_count:
        raise EpisodeTransportError("terminal task has unpublished session results")
    return slots


async def submit_and_collect_episodes(
    control_client: httpx.AsyncClient,
    bulk_client: httpx.AsyncClient,
    control_url: str,
    bulk_url: str,
    payload: dict[str, Any],
    expected_count: int,
    on_episode: Callable[[int, SessionResult], Awaitable[Any]],
    *,
    poll_interval: float = 2.0,
    timeout: float = 900.0,
    fetch_semaphore: asyncio.Semaphore | None = None,
    conversion_semaphore: asyncio.Semaphore | None = None,
    max_session_bytes: int = 256 * 1024**2,
    max_wire_bytes: int = 64 * 1024**2,
    max_manifest_bytes: int = 1024**2,
    max_retries: int = 2,
    retry_backoff: float = 0.25,
    slot_priority: Any = None,
) -> EpisodeCollectionResult:
    """Submit once and preprocess immutable ready episodes before task completion.

    Share both semaphores across group collectors for global bounds. A
    ``PrioritySlots`` gate grants contended slots by ``slot_priority`` (e.g.
    the group's target rollout id); plain semaphores ignore it. Each group
    owns at most N episode tasks plus one control poll. Callbacks run once per
    session and are never retried. They must join any thread work they start on
    cancellation (as this module does for decoding). The overall finite deadline
    includes submission, polling, all retries, fetching, and callbacks. Owned
    tasks are canceled and drained on every exit, including deadline expiry.

    A failed task is returned, not accepted: all ERROR/TIMEOUT episodes and their
    callback outputs remain in original dispatch order for the caller's gates.
    TaskResult.result_paths is deliberately empty; no server-local paths or
    manifest-supplied fetch URLs are trusted.
    """
    if type(expected_count) is not int or expected_count < 1:
        raise EpisodeTransportError("expected_count must be a positive integer")
    for name, value in (("timeout", timeout), ("poll_interval", poll_interval),
                        ("retry_backoff", retry_backoff)):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise EpisodeTransportError(f"{name} must be finite")
        if value < 0 or (name == "timeout" and value == 0):
            raise EpisodeTransportError(f"invalid {name}")
    for name, value in (("max_session_bytes", max_session_bytes),
                        ("max_wire_bytes", max_wire_bytes),
                        ("max_manifest_bytes", max_manifest_bytes)):
        if type(value) is not int or value < 1:
            raise EpisodeTransportError(f"{name} must be a positive integer")
    if type(max_retries) is not int or max_retries < 0:
        raise EpisodeTransportError("max_retries must be a nonnegative integer")
    fetch_slots = fetch_semaphore if fetch_semaphore is not None else asyncio.Semaphore(1)
    conversion_slots = (
        conversion_semaphore if conversion_semaphore is not None else asyncio.Semaphore(1)
    )
    started = time.monotonic()
    started_wall = time.time()
    owned: set[asyncio.Task[Any]] = set()
    completed_episodes: dict[int, tuple[SessionResult, Any, EpisodeTiming]] = {}
    active: dict[asyncio.Task[Any], int] = {}
    scheduled: set[int] = set()
    poll_ms = 0.0
    polls = 0

    async def get_manifest(task_id: str, delay: float) -> tuple[dict[str, Any], float]:
        await asyncio.sleep(delay)
        begin = time.monotonic()
        raw, encoding = await _request_raw(
            control_client, "GET",
            f"{control_url.rstrip('/')}/rollout/task/{_url_component(task_id)}/episodes",
            max_wire_bytes=max_manifest_bytes, max_retries=max_retries,
            retry_backoff=retry_backoff,
            request_timeout_seconds=_MANIFEST_REQUEST_TIMEOUT_SECONDS,
        )
        manifest, _ = await _joined_thread(_decode_json, raw, encoding, max_manifest_bytes)
        return manifest, (time.monotonic() - begin) * 1000

    async def process_episode(
        task_id: str, index: int, session_id: str, status: str, ready_ms: float,
        ready_at: float,
    ) -> tuple[SessionResult, Any, EpisodeTiming]:
        async with acquire_slot(fetch_slots, slot_priority):
            begin = time.monotonic()
            fetch_started_at = time.time()
            raw, encoding = await _request_raw(
                bulk_client, "GET",
                f"{bulk_url.rstrip('/')}/bulk/v2/tasks/{_url_component(task_id)}/sessions/"
                f"{_url_component(session_id)}",
                max_wire_bytes=max_wire_bytes, max_retries=max_retries,
                retry_backoff=retry_backoff,
                request_timeout_seconds=_EPISODE_FETCH_TIMEOUT_SECONDS,
            )
            fetched = time.monotonic()
            fetch_finished_at = time.time()
            session, payload_bytes = await _joined_thread(
                _decode_session, raw, encoding, max_session_bytes,
                task_id, session_id, status,
            )
            decoded = time.monotonic()
            decode_finished_at = time.time()
            wire_bytes = len(raw)
            del raw
        async with acquire_slot(conversion_slots, slot_priority):
            callback_started = time.monotonic()
            convert_started_at = time.time()
            callback_result = await on_episode(index, session)
            callback_ms = (time.monotonic() - callback_started) * 1000
            convert_finished_at = time.time()
        return session, callback_result, EpisodeTiming(
            ready_ms=ready_ms, fetch_ms=(fetched - begin) * 1000,
            decode_ms=(decoded - fetched) * 1000, callback_ms=callback_ms,
            wire_bytes=wire_bytes, payload_bytes=payload_bytes,
            ready_at=ready_at, fetch_started_at=fetch_started_at,
            fetch_finished_at=fetch_finished_at, decode_finished_at=decode_finished_at,
            convert_started_at=convert_started_at, convert_finished_at=convert_finished_at,
        )

    def own(coroutine: Awaitable[Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coroutine)
        owned.add(task)
        return task

    deadline = asyncio.timeout(timeout)
    try:
        async with deadline:
            try:
                submitted = await submit_task(control_url, payload)
            except SubmissionError as exc:
                raise EpisodeTransportError("Idempotent submission failed; no replacement task") from exc
            task_id = submitted.task_id
            submit_ms = (time.monotonic() - started) * 1000
            submit_finished_wall = time.time()
            poll: asyncio.Task[Any] | None = own(get_manifest(task_id, 0))
            previous = None
            previous_completed = 0
            terminal_status: str | None = None
            while poll is not None or active:
                waiting = set(active)
                if poll is not None:
                    waiting.add(poll)
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task is poll:
                        continue
                    index = active.pop(task)
                    completed_episodes[index] = task.result()
                    owned.discard(task)
                if poll is not None and poll in done:
                    manifest, duration = poll.result()
                    owned.discard(poll)
                    poll_ms += duration
                    polls += 1
                    slots = _manifest_slots(
                        manifest, task_id, expected_count, previous, previous_completed,
                    )
                    if slots:
                        previous = slots
                    previous_completed = manifest["completed_sessions"]
                    for slot in slots:
                        index = slot["index"]
                        if slot["ready"] and index not in scheduled:
                            scheduled.add(index)
                            task = own(process_episode(
                                task_id, index, slot["session_id"], slot["status"],
                                (time.monotonic() - started) * 1000, time.time(),
                            ))
                            active[task] = index
                    terminal_status = manifest["status"]
                    poll = (
                        own(get_manifest(task_id, poll_interval))
                        if terminal_status == "running" else None
                    )
            if terminal_status not in {"completed", "failed"}:
                raise EpisodeTransportError("collection ended without a terminal task")
            if len(completed_episodes) != expected_count:
                raise EpisodeTransportError("collection ended without all original episodes")
            ordered = [completed_episodes[index] for index in range(expected_count)]
            task_result = await _joined_thread(
                TaskResult, task_id=task_id, status=terminal_status,
                results=[entry[0] for entry in ordered],
            )
            return EpisodeCollectionResult(
                task_result=task_result,
                callback_results=[entry[1] for entry in ordered],
                episode_timings=[entry[2] for entry in ordered],
                submit_ms=submit_ms, poll_ms=poll_ms, polls=polls,
                total_ms=(time.monotonic() - started) * 1000,
                submit_started_at=started_wall, submit_finished_at=submit_finished_wall,
                finished_at=time.time(),
            )
    except TimeoutError as exc:
        if not deadline.expired():
            raise  # A callback's own TimeoutError keeps its contract/error type.
        raise EpisodeTransportError(f"episode collection exceeded overall deadline ({timeout}s)") from exc
    finally:
        for task in owned:
            task.cancel()
        if owned:
            drain = asyncio.gather(*owned, return_exceptions=True)
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    continue
