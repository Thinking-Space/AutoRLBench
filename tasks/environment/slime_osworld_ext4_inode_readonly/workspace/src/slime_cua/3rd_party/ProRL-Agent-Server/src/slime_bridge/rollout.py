"""Slime rollout bridge for Polar-managed agent sessions.

Single entrypoint ``generate_rollout_polar_async`` routes training to a
persistent background worker and evaluation to a one-shot submit+poll batch.
Both paths speak Polar's async-only HTTP surface (``/rollout/task/submit`` +
``/rollout/task/{task_id}``).
"""

from __future__ import annotations

import asyncio
import atexit
import copy
import json
import logging
import math
import queue
import statistics
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from pydantic import ValidationError

from polar.config import TopologyConfig
from polar.platform.compression import encode_json_body, install_gzip_request_middleware
from polar.rollout.models import TaskResult, TaskStatus
from slime_bridge.submission import SubmissionError, submit_task
from slime_bridge.priority_gate import acquire_slot, make_terminal_gate
from slime_bridge.transport_telemetry import emit_episode_transport_record
from slime_bridge.episode_transport import (
    EpisodeTransportError, _joined_thread, submit_and_collect_episodes,
)
from slime_bridge._messages import prompt_to_instruction_text
from slime_bridge.adapter import CpuPreprocessContractError, RolloutLogprobError, session_result_to_samples
from slime_bridge.outcome import POLICY, OUTCOME_POLICIES, OutcomeContractError, sample_outcome, outcome_metrics
from slime_bridge.format_safety import (
    episode_format_quality, dump_format_examples, EpisodeFormatStreak, episode_format_stop_batch_count,
)
from slime_bridge.config import (
    PolarSlimeConfig,
    render_instruction,
    render_task_payload,
    resolve_polar_slime_config,
)

logger = logging.getLogger(__name__)

_POLL_INTERVAL = 2.0  # seconds between task-status polls (eval / no-callback path)
_TERMINAL_POLL_READ_TIMEOUT_SECONDS = 300.0
_CALLBACK_FALLBACK_POLL_SECONDS = 60.0  # defensive backstop for dropped callbacks
_LONGEST_TRACE_ARTIFACT_INTERVAL = 5  # dump longest trace every N rollouts


def _episode_client_limits(config, *, max_connections=100, max_keepalive_connections=20):
    """Keep existing connection caps; v2 GETs never reuse an idle Relay tunnel.

    Both initial GETs and retries use the same bounded, scoped HTTPX pool.
    Closing idle connections avoids new retry clients/private pool mutation.
    Legacy transport keeps its previous HTTPX pooling behavior.
    """
    return httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=(
            0 if getattr(config, "result_transport", "legacy") == "episode-v2"
            else max_keepalive_connections
        ),
    )


class PolarRolloutSchedulerError(RuntimeError):
    """Raised when the async Polar scheduler cannot safely make progress."""


class FormatErrorThresholdExceeded(PolarRolloutSchedulerError):
    """User-authorized hard quality stop, distinct from infrastructure errors."""


def _require_format_quality(config: Any, metrics: dict[str, Any], *,
                            rollout_id: int | None = None,
                            streak_state: EpisodeFormatStreak | None = None) -> None:
    consecutive = episode_format_stop_batch_count(config)
    if consecutive > 1:
        if streak_state is None:
            raise OutcomeContractError("consecutive episode format gate missing stream state")
        episode = streak_state.observe(config, metrics, rollout_id)
        metrics["polar/format/terminal_episode_failure_streak"] = float(episode["consecutive_over_threshold"])
        metrics["polar/format/terminal_episode_required_streak"] = float(consecutive)
        metrics["polar/format/terminal_episode_over_stop_threshold"] = float(episode["over_stop_threshold"])
    else:
        episode = episode_format_quality(config, metrics)
    if episode is not None and episode["stop"]:
        raise FormatErrorThresholdExceeded(
            f"EPISODE_FORMAT_ERROR_THRESHOLD_EXCEEDED: {episode['broken']}/{episode['count']}="
            f"{episode['fraction']:.8f} > {config.episode_format_stop_threshold:.8f}"
            + (f" for {episode['consecutive_over_threshold']}/{consecutive} consecutive batches" if consecutive > 1 else "")
        )
    threshold = getattr(config, "format_stop_threshold", None)
    if threshold is None:
        return
    count = metrics.get("polar/format/normal_generation_attempt_count")
    broken = metrics.get("polar/format/normal_generation_broken_count")
    if count is None or broken is None or not math.isfinite(count) or not math.isfinite(broken) or not (0 <= broken <= count):
        raise OutcomeContractError("format quality gate missing valid raw-attempt counters")
    if count > 0 and broken / count > threshold:
        raise FormatErrorThresholdExceeded(
            f"FORMAT_ERROR_THRESHOLD_EXCEEDED: {int(broken)}/{int(count)}={broken/count:.8f} > {threshold:.8f}"
        )


class PolarLowCompleteAcceptFractionError(PolarRolloutSchedulerError):
    """Raised when a completed task has too few trainable completed sessions."""


@dataclass(slots=True)
class _DeferredGroup:
    group: list[Any]
    retry_count: int = 0
    target_rollout_id: int | None = None
    policy_version: int | None = None


@dataclass(slots=True)
class _PendingGroup:
    group_id: int
    group: list[Any]
    submitted_rollout_id: int
    policy_version: int
    target_rollout_id: int
    session_cost: int
    retry_count: int = 0


@dataclass(slots=True)
class _CompletedGroup:
    group_id: int
    group: list[Any]
    samples: list[Any]
    task_id: str
    submitted_rollout_id: int
    policy_version: int
    target_rollout_id: int
    session_count: int
    completed_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class _EpisodePolicyVersionSummary:
    sessions: int
    mixed_sessions: int
    version_transitions: int
    versions: tuple[int, ...]


def _allow_mixed_policy_episode(config: Any) -> bool:
    return bool(getattr(config, "allow_mixed_policy_episode", False))


def _rollout_admission_window(config: Any) -> int | None:
    """Return ordered rollout lookahead, including legacy macro configs."""

    value = getattr(config, "rollout_admission_window", None)
    if value is None:
        value = getattr(config, "rollouts_per_policy", None)
    return None if value is None else int(value)

# ---------------------------------------------------------------------------
# Global worker singleton
# ---------------------------------------------------------------------------
_global_async_worker: "AsyncPolarRolloutWorker | None" = None
_worker_lock = threading.Lock()


def get_global_async_worker(args: Any, data_source: Any) -> "AsyncPolarRolloutWorker":
    global _global_async_worker
    with _worker_lock:
        if _global_async_worker is None or not _global_async_worker.is_alive():
            if (_global_async_worker is not None
                    and episode_format_stop_batch_count(_global_async_worker.config) > 1):
                raise PolarRolloutSchedulerError(
                    "cannot silently recreate a stopped worker and reset its episode-format streak"
                )
            logger.info("Creating new async Polar rollout worker")
            _global_async_worker = AsyncPolarRolloutWorker(args, data_source)
            _global_async_worker.start()
        return _global_async_worker


def snapshot_ready_pixel_batch(args: Any, rollout_id: int, data_source: Any):
    """Observe an already-started worker. Never start rollout before weight gates."""
    with _worker_lock:
        worker = _global_async_worker
    if worker is None:
        return None
    if worker.data_source is not data_source or worker.args is not args:
        raise ValueError("pixel snapshot belongs to another rollout worker")
    return worker.snapshot_ready_pixel_batch(rollout_id)


def stop_global_worker() -> None:
    global _global_async_worker
    with _worker_lock:
        if _global_async_worker is not None:
            _global_async_worker.stop()
            _global_async_worker = None


def update_policy_version(args: Any, policy_version: int) -> None:
    """Optional hook called by Slime after serving weights are updated."""
    del args
    with _worker_lock:
        if _global_async_worker is not None:
            _global_async_worker.update_policy_version(policy_version)


def prepare_policy_update(args: Any, policy_version: int) -> None:
    """Establish the configured safety boundary before serving weight sync.

    Batch collection deliberately does not call this hook. The Slime driver
    calls it only when it is about to update serving weights; the configured
    mode decides whether already admitted episodes must terminate or may cross
    the update at their next request boundary.

    In the default mode the boundary is episode-granular, so all old-policy
    sessions must terminate.  Mixed-policy mode deliberately keeps those
    sessions alive; only the local admission critical section is drained.  The
    SGLang updater subsequently provides the request-granular pause/flush/load
    barrier, and the next GUI turn resumes on the newly published policy.
    """
    logger.info("Preparing Polar bridge for policy_version=%s weight update", policy_version)
    with _worker_lock:
        worker = _global_async_worker
        if worker is not None:
            worker.pause_admission()

    try:
        if worker is not None:
            quiesce_started = time.monotonic()
            mixed_policy = _allow_mixed_policy_episode(worker.config)
            if mixed_policy:
                worker.wait_until_admission_paused(
                    timeout_seconds=_quiesce_timeout_seconds(args)
                )
            else:
                worker.wait_until_idle(
                    timeout_seconds=_quiesce_timeout_seconds(args)
                )
            worker.record_quiesce_ms(
                max(0.0, time.monotonic() - quiesce_started) * 1000.0
            )
            logger.info(
                "Polar async worker reached %s serving-weight update boundary",
                (
                    "request-granular mixed-policy"
                    if mixed_policy
                    else "episode-granular"
                ),
            )
        _pause_gateway_generation(args)
    except Exception:
        try:
            _resume_gateway_generation(args)
        except Exception:
            logger.warning("Failed to resume Polar gateway after prepare_policy_update error", exc_info=True)
        with _worker_lock:
            worker = _global_async_worker
            if worker is not None:
                worker.resume_admission()
        raise


def commit_policy_update(args: Any, policy_version: int) -> None:
    """Publish the verified policy frontier while admission remains paused.

    RolloutManager calls this after every serving engine reports the committed
    version but before any engine resumes generation. Existing mixed-policy
    episodes can therefore never observe a version that the scheduler would
    still classify as causally future.
    """

    del args
    with _worker_lock:
        worker = _global_async_worker
        if worker is not None:
            worker.update_policy_version(policy_version)
            worker.set_rollout_context(policy_version)
    logger.info("Committed Polar bridge policy_version=%s", policy_version)


def finish_policy_update(args: Any, policy_version: int) -> None:
    """Resume gateway and admission after engines and frontier are committed."""

    with _worker_lock:
        worker = _global_async_worker
    try:
        _resume_gateway_generation(args)
    finally:
        # The driver still performs the final serving-weight sync so the
        # exported serving state matches the trained actor.  There is no next
        # rollout after that boundary, however, so reopening local admission
        # would race disposal and can start an unnecessary extra episode.
        # Always resume the external gateway (it may be shared), but leave this
        # worker paused once the terminal policy version has been published.
        num_rollout = getattr(args, "num_rollout", None)
        has_next_rollout = num_rollout is None or policy_version < int(num_rollout)
        if worker is not None and has_next_rollout:
            worker.resume_admission()
    logger.info("Finished Polar bridge policy_version=%s weight update", policy_version)


def abort_policy_update(args: Any, policy_version: int) -> None:
    """Recover a pre-mutation failure or fail closed after a mixed update."""
    with _worker_lock:
        worker = _global_async_worker
    mixed_policy = (
        _allow_mixed_policy_episode(worker.config)
        if worker is not None
        else str(
            getattr(args, "polar_allow_mixed_policy_episode", False)
        ).strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if mixed_policy:
        # A multi-chunk online update has no rollback. If any chunk or the
        # all-engine commit check fails, some engines may contain a partial
        # actor snapshot. Keep local admission and SGLang generation paused;
        # the supervisor must restart the full serving fleet from a known
        # checkpoint. Resuming here would turn a transport failure into silent
        # corrupted rollout data.
        logger.critical(
            "Mixed-policy serving update failed at policy_version=%s; "
            "leaving admission/generation fail-closed for fleet restart",
            policy_version,
        )
        if worker is not None:
            worker.pause_admission()
        # finish_policy_update may have resumed a configured shared gateway
        # before a later engine-resume failure. Re-close it best-effort; the
        # SGLang actors are independently paused by RolloutManager.abort.
        try:
            _pause_gateway_generation(args)
        except Exception:
            logger.critical(
                "Failed to re-pause gateway after mixed-policy update failure",
                exc_info=True,
            )
        return
    try:
        _resume_gateway_generation(args)
    finally:
        if worker is not None:
            worker.resume_admission()
    logger.warning("Aborted Polar bridge policy_version=%s weight update", policy_version)


def _resolve_gateway_url(args: Any) -> str | None:
    gateway_url = getattr(args, "polar_gateway_url", None)
    if gateway_url:
        return str(gateway_url).rstrip("/")

    topology_path = getattr(args, "polar_topology_path", None)
    if topology_path:
        topology = TopologyConfig.load(topology_path)
        if topology.gateway.nodes:
            return topology.gateway.nodes[0].public_url.rstrip("/")
    return None


def _pause_gateway_generation(args: Any) -> None:
    gateway_url = _resolve_gateway_url(args)
    if not gateway_url:
        # A GPU-side rollout Relay does not necessarily expose the CPU gateway's
        # admin port.  Once admission is paused and all worker-owned episodes are
        # terminal, no request can still reach SGLang, so the direct engine
        # weight updater is already safe.  Use the extra gateway barrier only
        # when that control surface is configured.
        logger.info(
            "No Polar gateway control URL configured; worker quiescence is the "
            "serving-weight update barrier"
        )
        return

    timeout_seconds = float(getattr(args, "polar_weight_update_pause_timeout", 300.0))
    request_timeout = max(timeout_seconds + 5.0, 10.0)
    with httpx.Client(timeout=request_timeout) as client:
        response = client.post(
            f"{gateway_url}/admin/inference/pause",
            params={"timeout_seconds": timeout_seconds},
        )
        response.raise_for_status()
        logger.info("Paused Polar gateway generation for inference weight update: %s", response.json())


def _resume_gateway_generation(args: Any) -> None:
    gateway_url = _resolve_gateway_url(args)
    if not gateway_url:
        return

    request_timeout = float(getattr(args, "polar_gateway_control_timeout", 30.0))
    with httpx.Client(timeout=max(request_timeout, 5.0)) as client:
        response = client.post(f"{gateway_url}/admin/inference/resume")
        response.raise_for_status()
        logger.info("Resumed Polar gateway generation after inference weight update: %s", response.json())


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _build_task_payload(
    *,
    args: Any,
    config: PolarSlimeConfig,
    group: list[Any],
    rollout_id: int,
    task_position: int,
) -> dict[str, Any]:
    first_sample = group[0]
    prompt_text = prompt_to_instruction_text(getattr(first_sample, "prompt", ""))
    instruction = render_instruction(
        args=args,
        config=config,
        sample=first_sample,
        prompt_text=prompt_text,
        rollout_id=rollout_id,
        task_position=task_position,
        num_rollouts=len(group),
    )
    return render_task_payload(
        args=args,
        config=config,
        sample=first_sample,
        instruction=instruction,
        rollout_id=rollout_id,
        task_position=task_position,
        num_rollouts=len(group),
    )


def _attach_scheduler_metadata(
    payload: dict[str, Any],
    *,
    group_id: int,
    policy_version: int,
    rollout_step: int,
) -> None:
    metadata = payload.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("polar task metadata must be a mapping when provided")
    payload["metadata"] = {
        **metadata,
        "group_id": group_id,
        "policy_version": policy_version,
        "rollout_step": rollout_step,
    }


def _accepted_task_status(response, task_id: str) -> TaskStatus:
    """Malformed accepted-task observations never trigger a replacement GUI task."""
    try:
        status = TaskStatus.model_validate_json(response.content)
    except (ValueError, TypeError, AttributeError) as exc:
        raise EpisodeTransportError("Invalid accepted-task result schema") from exc
    if status.task_id != task_id:
        raise EpisodeTransportError("Accepted-task result identity mismatch")
    if status.status not in {"running", "completed", "failed"}:
        raise EpisodeTransportError("Accepted-task result has unknown state")
    return status


async def _submit_and_wait_for_task(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    *,
    poll_interval: float = _POLL_INTERVAL,
    terminal_fetch_semaphore: asyncio.Semaphore | None = None,
    terminal_client: httpx.AsyncClient | None = None,
    terminal_fetch_priority: Any = None,
) -> TaskResult:
    """Idempotently submit, poll the required small status, fetch results once.

    Versioned acceptance requires the new server; a status404 is no longer a
    reason to probe a legacy giant-body route. GUI/terminal budgets are unchanged.
    """
    submit_started = time.monotonic()
    submitted = await submit_task(base_url, payload)
    submit_finished = time.monotonic()
    task_id = submitted.task_id
    polls = 0
    poll_http_ms = terminal_fetch_ms = 0.0
    while True:
        await asyncio.sleep(poll_interval)
        try:
            poll_started = time.monotonic()
            response = await client.get(
                f"{base_url}/rollout/task/{task_id}/status",
                timeout=_TERMINAL_POLL_READ_TIMEOUT_SECONDS,
            )
            poll_http_ms += (time.monotonic()-poll_started)*1000
            polls += 1
            if response.status_code in (404, 410):
                raise EpisodeTransportError("Accepted task disappeared; no legacy fallback/replacement")
            response.raise_for_status()
            try:
                summary = response.json()
                valid = isinstance(summary, dict) and summary.get("task_id") == task_id
                state = summary.get("status") if valid else None
                if not isinstance(state, str) or state not in {"running", "completed", "failed"}:
                    raise ValueError("Invalid task identity/state")
            except (ValueError, TypeError) as exc:
                raise EpisodeTransportError("Invalid accepted-task summary") from exc
            if state == "running":
                continue
            fetch_started = time.monotonic()
            fetch_client = terminal_client or client
            if terminal_fetch_semaphore is None:
                response = await fetch_client.get(
                    f"{base_url}/rollout/task/{task_id}", timeout=_TERMINAL_POLL_READ_TIMEOUT_SECONDS,
                )
            else:
                async with acquire_slot(terminal_fetch_semaphore, terminal_fetch_priority):
                    response = await fetch_client.get(
                        f"{base_url}/rollout/task/{task_id}", timeout=_TERMINAL_POLL_READ_TIMEOUT_SECONDS,
                    )
            terminal_fetch_ms = (time.monotonic()-fetch_started)*1000
            if response.status_code in (404, 410):
                raise EpisodeTransportError("Accepted task results disappeared; no replacement")
            response.raise_for_status()
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            logger.warning("Polling accepted Polar task %s failed; continuing SAME_ID: %s", task_id, type(exc).__name__)
            continue
        status = await asyncio.to_thread(_accepted_task_status, response, task_id)
        if status.status != state or status.status not in {"completed", "failed"}:
            raise EpisodeTransportError("Terminal summary/result state mismatch")
        break
    terminal_payload_bytes = len(response.content)
    try:
        terminal_wire_bytes = int(response.headers.get("content-length", 0) or 0)
    except (TypeError, ValueError):
        terminal_wire_bytes = 0
    logger.info(
        "Polar poll timing task=%s submit_body_bytes=%d submit_http_ms=%.3f "
        "terminal_wait_ms=%.3f polls=%d poll_http_ms=%.3f "
        "terminal_fetch_ms=%.3f terminal_payload_bytes=%d "
        "terminal_wire_bytes=%d lightweight_status=%s",
        task_id, submitted.body_bytes, (submit_finished-submit_started)*1000,
        (time.monotonic()-submit_finished)*1000, polls, poll_http_ms,
        terminal_fetch_ms, terminal_payload_bytes, terminal_wire_bytes, True,
    )
    return TaskResult(task_id=task_id, status=status.status,
                      results=status.results, result_paths=status.result_paths)



def _resolve_max_tokens(args: Any) -> int | None:
    """Per-sample token cap Slime's dynamic batcher can fit on one GPU.

    Megatron asserts every sample length <= max_tokens_per_gpu * cp_size.
    Deep agent trajectories can exceed this (24-turn sessions → 80k+ tokens)
    and must be dropped before they reach the batcher.
    """
    mtpg = getattr(args, "max_tokens_per_gpu", None)
    if not mtpg:
        return None
    cp_size = int(getattr(args, "context_parallel_size", 1) or 1)
    return int(mtpg) * cp_size


def _convert_task_result_to_samples(
    config: PolarSlimeConfig,
    task_result: TaskResult,
    group: list[Any],
    *,
    max_tokens: int | None = None,
) -> list[Any]:
    """Convert one task's session results into flat Slime samples.

    Each session → one trajectory → N traces → N samples, all tagged
    with the same ``Sample.index`` so the reward post-processor groups
    them as one trajectory.  The index is taken from the originating
    group sample at matching position, falling back to the position
    within the task result.
    """
    return [
        sample
        for position, result in enumerate(task_result.results)
        for sample in _convert_episode_to_samples(
            config, result, group, position=position, max_tokens=max_tokens,
        )
    ]


def _convert_episode_to_samples(config, session_result, group, *, position, max_tokens=None):
    """Same adapter as legacy, with stable original dispatch position."""
    source = group[position] if position < len(group) else None
    trajectory_index = int(getattr(source, "index", position) if source is not None else position)
    converted = session_result_to_samples(
        session_result, _group_index_for(group), trajectory_index=trajectory_index,
        reward_key=config.reward_key, max_tokens=max_tokens,
        model_failure_policy=config.model_failure_policy,
        model_failure_penalty=config.model_failure_penalty,
        format_failure_train_entire_trajectory=getattr(config, "format_failure_train_entire_trajectory", False),
        budget_stop_reward=getattr(config, "budget_stop_reward", 0.5),
        success_threshold=config.outcome_success_threshold,
    )
    source_metadata = getattr(source, "metadata", None) if source is not None else None
    frontier_metadata = source_metadata.get("frontier_sampling") if isinstance(source_metadata, dict) else None
    if frontier_metadata is not None:
        for sample in converted:
            metadata = getattr(sample, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
                sample.metadata = metadata
            metadata["frontier_sampling"] = copy.deepcopy(frontier_metadata)
    return converted


async def _cancel_and_drain(tasks):
    """Cancel only owned collectors and join their cancellation-safe threads."""
    tasks = list(tasks)
    for task in tasks:
        if not task.done():
            task.cancel()
    waiter = asyncio.gather(*tasks, return_exceptions=True)
    cancelled = False
    while not waiter.done():
        try:
            await asyncio.shield(waiter)
        except asyncio.CancelledError:
            cancelled = True
    waiter.result()
    if cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def _v2_collector_scope(active, enabled):
    try:
        yield
    finally:
        if enabled:
            # This context exits BEFORE either HTTP client's __aexit__.
            await _cancel_and_drain(active)


async def _collect_episode_v2(config, client, bulk_client, payload, group, *,
                              fetch_semaphore, conversion_semaphore, max_tokens,
                              slot_priority=None):
    async def convert(position, result):
        # The collector owns the conversion semaphore. Join this thread even
        # during cancellation before that permit/data lifetime can be released.
        return await _joined_thread(
            _convert_episode_to_samples, config, result, group,
            position=position, max_tokens=max_tokens,
        )

    collected = await submit_and_collect_episodes(
        client, bulk_client, config.rollout_server_url, config.bulk_result_url,
        payload, len(group), convert,
        poll_interval=config.poll_interval,
        timeout=config.request_timeout if config.request_timeout is not None else 21600.0,
        fetch_semaphore=fetch_semaphore,
        conversion_semaphore=conversion_semaphore,
        max_session_bytes=config.episode_max_bytes,
        max_wire_bytes=config.episode_max_wire_bytes,
        max_retries=config.episode_fetch_retries,
        slot_priority=slot_priority,
    )
    logger.info(
        "Polar episode-v2 timing task=%s episodes=%d total_ms=%.3f "
        "submit_ms=%.3f polls=%d poll_http_ms=%.3f "
        "fetch_episode_sum_ms=%.3f decode_episode_sum_ms=%.3f "
        "convert_episode_sum_ms=%.3f wire_bytes=%d compact_payload_bytes=%d",
        collected.task_result.task_id, len(collected.episode_timings),
        collected.total_ms, collected.submit_ms, collected.polls, collected.poll_ms,
        sum(t.fetch_ms for t in collected.episode_timings),
        sum(t.decode_ms for t in collected.episode_timings),
        sum(t.callback_ms for t in collected.episode_timings),
        sum(t.wire_bytes for t in collected.episode_timings),
        sum(t.payload_bytes for t in collected.episode_timings),
    )
    # All group acceptance, policy validation, quality gates, advantage and
    # Frontier logic stay in their legacy locations AFTER this joins all N.
    return collected


def _validate_episode_policy_versions(
    task_result: TaskResult,
    *,
    expected_weight_version: str | int | None = None,
    maximum_weight_version: str | int | None = None,
    allow_mixed_policy_episode: bool = False,
    require_weight_versions: bool = False,
) -> _EpisodePolicyVersionSummary:
    """Validate request-level behavior-policy labels for every episode.

    Polar records SGLang's ``weight_version`` in every completion trace.  The
    default lifecycle requires a single policy for the whole session. In the
    explicitly enabled mixed-policy mode, different GUI turns may use newer
    versions, but every turn must still report one numeric version and versions
    may never move backwards. A single trace corresponds to one atomic SGLang
    request, so this is the request-level invariant needed by per-turn TIS.
    """
    expected = None if expected_weight_version is None else str(expected_weight_version)
    expected_numeric = None if expected is None else int(expected)
    maximum_numeric = (
        None if maximum_weight_version is None else int(maximum_weight_version)
    )
    all_versions: set[int] = set()
    mixed_sessions = 0
    transitions = 0
    session_count = 0
    for result in task_result.results:
        traces = list(result.trajectory.traces)
        if not traces:
            continue
        session_count += 1
        versions: list[str | None] = []
        for trace in traces:
            metadata = getattr(trace, "metadata", None) or {}
            meta_info = metadata.get("sglang_meta_info") or {}
            version = meta_info.get("weight_version") if isinstance(meta_info, dict) else None
            versions.append(None if version in (None, "") else str(version))
        present = {version for version in versions if version is not None}
        if not present and expected is None and not require_weight_versions:
            continue
        if any(version is None for version in versions):
            raise PolarRolloutSchedulerError(
                "Episode has a turn without a behavior-policy version: "
                f"session={result.session_id} weight_versions={versions}"
            )
        try:
            numeric = [int(version) for version in versions if version is not None]
        except (TypeError, ValueError) as exc:
            raise PolarRolloutSchedulerError(
                "Episode has a non-numeric behavior-policy version: "
                f"session={result.session_id} weight_versions={versions}"
            ) from exc
        if any(right < left for left, right in zip(numeric, numeric[1:], strict=False)):
            raise PolarRolloutSchedulerError(
                "Episode behavior-policy versions moved backwards: "
                f"session={result.session_id} weight_versions={versions}"
            )
        if not allow_mixed_policy_episode and len(present) != 1:
            raise PolarRolloutSchedulerError(
                "Episode crossed a serving policy update boundary: "
                f"session={result.session_id} weight_versions={versions}"
            )
        if len(present) > 1:
            mixed_sessions += 1
        transitions += sum(
            int(right != left)
            for left, right in zip(numeric, numeric[1:], strict=False)
        )
        all_versions.update(numeric)
        if expected_numeric is not None and (
            (not allow_mixed_policy_episode and numeric[0] != expected_numeric)
            or (allow_mixed_policy_episode and min(numeric) < expected_numeric)
        ):
            raise PolarRolloutSchedulerError(
                "Episode used an unexpected serving policy: "
                f"session={result.session_id} expected_weight_version={expected} "
                f"weight_versions={versions}"
            )
        if maximum_numeric is not None and any(
            version > maximum_numeric for version in numeric
        ):
            raise PolarRolloutSchedulerError(
                "Episode reported a future serving policy: "
                f"session={result.session_id} "
                f"maximum_weight_version={maximum_numeric} "
                f"weight_versions={versions}"
            )
    return _EpisodePolicyVersionSummary(
        sessions=session_count,
        mixed_sessions=mixed_sessions,
        version_transitions=transitions,
        versions=tuple(sorted(all_versions)),
    )


def _trainable_token_count(sample: Any) -> int:
    if bool(getattr(sample, "remove_sample", False)):
        return 0
    loss_mask = getattr(sample, "loss_mask", None)
    if loss_mask is None:
        return int(getattr(sample, "response_length", 0) or 0)
    return sum(1 for value in loss_mask if int(value) != 0)


def _has_trainable_tokens(samples: list[Any]) -> bool:
    return any(_trainable_token_count(sample) > 0 for sample in samples)


def _accept_masked_all_error_group(
    config: PolarSlimeConfig,
    task_result: TaskResult,
    samples: list[Any],
) -> bool:
    """Admit only complete, fully masked error outcomes; never invent success.

    The usual task-count and policy-version checks still run before this.
    COMPLETED-but-untrainable groups retain the old rejection path. Each
    failed episode must remain represented for Frontier's denominator audit.
    """
    if not getattr(config, "accept_all_error_groups", False) or not samples:
        return False
    results = task_result.results
    error_statuses = {"ERROR", "TIMEOUT", "CANCELLED", "CANCELED"}
    if not results or any(_status_value(r.status).upper() not in error_statuses for r in results):
        return False
    expected_ids = {str(r.session_id) for r in results}
    if len(expected_ids) != len(results):
        return False
    if {_sample_session_id(s) for s in samples} != expected_ids:
        return False
    statuses = {str(r.session_id): _status_value(r.status).upper() for r in results}

    from slime_bridge.data_source import frontier_outcome_eligibility

    for sample in samples:
        if _trainable_token_count(sample) != 0:
            return False
        mask = getattr(sample, "loss_mask", None)
        if mask is None or any(int(value) != 0 for value in mask):
            return False
        # A zero loss mask alone must not let a failed episode influence the
        # reward baseline through an accidentally COMPLETED Sample status.
        if _status_value(getattr(sample, "status", None)).upper() not in {"FAILED", "ABORTED"}:
            return False
        polar = (getattr(sample, "metadata", None) or {}).get("polar", {})
        if _status_value(polar.get("session_status")).upper() != statuses[_sample_session_id(sample)]:
            return False
        eligible, _ = frontier_outcome_eligibility(sample)
        if eligible:
            return False
    return True


def _require_trainable_batch(groups: list[list[Any]]) -> None:
    """Do not manufacture optimizer progress from a completely masked batch."""
    if not any(_has_trainable_tokens(group) for group in groups):
        raise PolarRolloutSchedulerError(
            "Entire rollout batch has zero trainable tokens; refusing an empty optimizer step"
        )


def _low_complete_accept_fraction_rejection_reason(
    config: PolarSlimeConfig,
    task_result: TaskResult,
    samples: list[Any],
) -> str | None:
    threshold = config.min_complete_accept_fraction
    if threshold <= 0.0:
        return None

    total_sessions = len(task_result.results)
    if total_sessions <= 0:
        return "empty task results"

    completed_trainable = _completed_trainable_session_count(task_result, samples)
    required = math.ceil(total_sessions * threshold)
    if completed_trainable >= required:
        return None

    fraction = completed_trainable / total_sessions
    return (
        f"completed trainable sessions {completed_trainable}/{total_sessions} "
        f"({fraction:.3f}) below polar_min_complete_accept_fraction={threshold:g} "
        f"(requires >= {required})"
    )


def _completed_trainable_session_count(
    task_result: TaskResult,
    samples: list[Any],
) -> int:
    trainable_session_ids: set[str] = set()
    for sample in samples:
        if _trainable_token_count(sample) <= 0:
            continue
        session_id = _sample_session_id(sample)
        if session_id:
            trainable_session_ids.add(session_id)

    count = 0
    for result in task_result.results:
        if (
            _status_value(result.status) == "COMPLETED"
            and result.session_id in trainable_session_ids
        ):
            count += 1
    return count


def _sample_session_id(sample: Any) -> str | None:
    polar_meta = (getattr(sample, "metadata", {}) or {}).get("polar", {})
    session_id = polar_meta.get("session_id") or getattr(sample, "session_id", None)
    return str(session_id) if session_id else None


def _status_value(status: Any) -> str:
    return str(getattr(status, "value", status))


def _is_zero_trainable_error(exc: BaseException) -> bool:
    return "zero trainable tokens" in str(exc)


def _annotate_accepted_samples(
    samples: list[Any],
    *,
    accepted_rollout_id: int,
    staleness: int,
    policy_version: int,
    scheduler_group_id: int,
) -> None:
    for sample in samples:
        behavior_weight_version = _sample_behavior_weight_version(sample)
        behavior_policy_version = (
            int(policy_version)
            if behavior_weight_version is None
            else behavior_weight_version - 1
        )
        sample_staleness = max(
            0, int(accepted_rollout_id) - behavior_policy_version
        )
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            sample.metadata = metadata
        polar_meta = metadata.setdefault("polar", {})
        if not isinstance(polar_meta, dict):
            polar_meta = {}
            metadata["polar"] = polar_meta
        polar_meta.update(
            {
                "accepted_rollout_id": int(accepted_rollout_id),
                "policy_staleness": int(sample_staleness),
                "policy_version": int(behavior_policy_version),
                "admission_policy_version": int(policy_version),
                "scheduler_group_id": int(scheduler_group_id),
            }
        )
        if behavior_weight_version is not None:
            polar_meta["behavior_weight_version"] = int(
                behavior_weight_version
            )
        train_metadata = getattr(sample, "train_metadata", None)
        if train_metadata is None:
            train_metadata = {}
            sample.train_metadata = train_metadata
        train_metadata.update(
            {
                "policy_staleness": int(sample_staleness),
                "policy_version": int(behavior_policy_version),
                "behavior_weight_version": behavior_weight_version,
                "admission_policy_version": int(policy_version),
            }
        )


def _sample_behavior_weight_version(sample: Any) -> int | None:
    versions = list(getattr(sample, "weight_versions", None) or [])
    if not versions:
        metadata = getattr(sample, "metadata", None) or {}
        polar_meta = metadata.get("polar") if isinstance(metadata, dict) else None
        value = (
            polar_meta.get("behavior_weight_version")
            if isinstance(polar_meta, dict)
            else None
        )
        if value not in (None, ""):
            versions = [value]
    if not versions:
        return None
    normalized = {int(value) for value in versions}
    if len(normalized) != 1:
        raise PolarRolloutSchedulerError(
            f"one per-turn training sample contains multiple behavior policies: {versions}"
        )
    return next(iter(normalized))


def _sample_policy_staleness(sample: Any, accepted_rollout_id: int, fallback: int) -> int:
    behavior_weight_version = _sample_behavior_weight_version(sample)
    if behavior_weight_version is None:
        return max(0, int(accepted_rollout_id) - int(fallback))
    return max(0, int(accepted_rollout_id) - (behavior_weight_version - 1))


# ---------------------------------------------------------------------------
# Persistent training worker
# ---------------------------------------------------------------------------
class AsyncPolarRolloutWorker:
    """Persistent background worker that continuously submits Polar tasks.

    Runs in its own thread with a dedicated asyncio event loop.  Pulls
    sample groups from ``data_source``, submits them to the async
    ``/rollout/task/submit`` endpoint, polls until completion, converts
    results, and pushes them into ``output_queue``.  Training loops call
    ``drain_completed()`` to collect finished groups.
    """

    def __init__(self, args: Any, data_source: Any) -> None:
        self.args = args
        self.data_source = data_source
        self.config = resolve_polar_slime_config(args)
        self._episode_format_streak = EpisodeFormatStreak()
        batch_size = int(getattr(args, "rollout_batch_size", 1) or 1)
        # Output queue is a handoff channel; the durable overflow buffer is
        # `_completed_buffer`, which is drained in bounded chunks by training.
        queue_maxsize = max(32, batch_size * self.config.max_async_level * 2)
        self.output_queue: queue.Queue[_CompletedGroup] = queue.Queue(maxsize=queue_maxsize)
        self.deferred_queue: queue.Queue[_DeferredGroup] = queue.Queue()
        self._completed_buffer: deque[_CompletedGroup] = deque()
        # Ordered async mode may complete later rollout batches before an
        # earlier straggling batch.  Bucket them by logical rollout id so one
        # optimizer step never mixes Frontier selection sequences.
        self._completed_by_rollout: dict[int, deque[_CompletedGroup]] = {}
        self._running = True
        self._thread: threading.Thread | None = None
        # Task/group ids must remain monotonic across a checkpoint resume. Each
        # completed rollout consumes exactly ``batch_size`` prompt groups in the
        # strict synchronous configuration.
        self._group_counter = max(
            int(getattr(args, "start_rollout_id", 0) or 0) * batch_size,
            int(getattr(data_source, "sample_group_index", 0) or 0),
        )
        self._batch_size = batch_size
        self._current_rollout_id = int(getattr(args, "start_rollout_id", 0) or 0)
        self._policy_version = self._current_rollout_id
        self._admission_window_start_rollout = self._current_rollout_id
        self._policy_admitted_groups = 0
        self._fatal_error: BaseException | None = None
        self._state_lock = threading.RLock()
        self._metrics: dict[str, float] = {}
        self._consecutive_dropped_groups = 0
        self._active_groups = 0
        self._active_sessions = 0
        self._completed_buffer_size = 0
        # Completed groups handed to the current Slime generate() call remain
        # part of the worker's bounded ownership until the *next* collection
        # starts.  Without this lease, draining one ready group immediately
        # frees an admission slot and creates an unnecessary next-next batch;
        # the policy-update barrier then has to wait a full extra OSWorld
        # episode even though the requested lookahead batch is already ready.
        self._handoff_leased_groups = 0
        self._admission_paused = False
        # Closes the pause-vs-admit race: pause_admission may run after the async
        # loop has passed its capacity check but before it publishes the new task
        # in _active_groups. wait_until_idle also waits for this counter to reach
        # zero, so an episode cannot slip across a policy update boundary.
        self._admission_in_progress = 0
        # Per-task callback plumbing: event fires when the rollout server POSTs
        # the terminal TaskResult to our local listener.
        self._task_events: dict[str, asyncio.Event] = {}
        self._task_results: dict[str, TaskResult] = {}
        self._callback_url: str | None = None
        # asyncio.Semaphore (fifo, default) or PrioritySlots (oldest_batch_first).
        self._terminal_fetch_semaphore: Any = None
        self._terminal_conversion_semaphore: Any = None

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="polar-async-rollout")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10)
            if (getattr(self.config, "result_transport", "legacy") == "episode-v2"
                    and self._thread.is_alive()):
                # stop_global_worker retains this singleton on failure: no
                # second worker/new semaphores while old CPU work is alive.
                raise RuntimeError("Episode-v2 worker is still draining; stop did not complete")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- results ---------------------------------------------------------------

    def set_rollout_context(self, rollout_id: int) -> None:
        with self._state_lock:
            self._current_rollout_id = max(self._current_rollout_id, int(rollout_id))

    def update_policy_version(self, policy_version: int) -> None:
        with self._state_lock:
            policy_version = int(policy_version)
            if policy_version > self._policy_version:
                self._policy_version = policy_version
                window = _rollout_admission_window(self.config)
                if not _allow_mixed_policy_episode(self.config):
                    # Legacy macro mode: every update publishes the next
                    # immutable episode policy and opens its complete macro.
                    self._admission_window_start_rollout = policy_version
                    self._policy_admitted_groups = 0
                elif window is not None:
                    # Mixed-policy mode is a rolling ordered window.  At
                    # startup, ``window`` batches are admitted.  Every newly
                    # committed policy slides the left edge by the exact
                    # version delta and releases the same number of batches on
                    # the right.  Subtracting already-admitted groups instead
                    # of resetting the counter is what makes policy 1 open
                    # only target batch ``start + window`` rather than another
                    # complete ``window``-batch wave.  Partial target batches
                    # are preserved by the same arithmetic.
                    current_start = self._admission_window_start_rollout
                    advance = policy_version - current_start
                    if advance > 0:
                        self._admission_window_start_rollout = policy_version
                        self._policy_admitted_groups = max(
                            0,
                            self._policy_admitted_groups
                            - advance * self._batch_size,
                        )

    def pause_admission(self) -> None:
        with self._state_lock:
            self._admission_paused = True
            self._metrics["polar/scheduler/admission_pauses"] = (
                self._metrics.get("polar/scheduler/admission_pauses", 0.0) + 1.0
            )

    def resume_admission(self) -> None:
        with self._state_lock:
            self._admission_paused = False

    def begin_batch_collection(self, rollout_id: int) -> None:
        """Release the previous handoff lease when its successor is requested.

        The async driver requests rollout N+1 immediately before training on
        rollout N.  Releasing here preserves that useful one-batch overlap,
        while retaining the just-collected batch as capacity until a real
        consumer asks for the successor.  It therefore prevents speculative
        N+2 episodes from becoming quiesce debt.
        """
        with self._state_lock:
            released = self._handoff_leased_groups
            self._handoff_leased_groups = 0
            if released:
                self._metrics["polar/scheduler/handoff_lease_releases"] = (
                    self._metrics.get(
                        "polar/scheduler/handoff_lease_releases", 0.0
                    )
                    + float(released)
                )
        if released:
            logger.info(
                "Released %d rollout handoff leases for rollout_id=%s",
                released,
                rollout_id,
            )

    def wait_until_idle(self, *, timeout_seconds: float | None) -> None:
        """Block until all submitted Polar tasks have reached a terminal state.

        Slime can colocate rollout engines and trainer on the same GPUs.  In
        that mode it offloads SGLang immediately after ``generate`` returns.
        The background Polar worker may otherwise keep speculative/async tasks
        running and send new ``/generate`` calls into engines whose tensors have
        been moved to CPU by SGLang's memory saver, which has caused Triton
        "cpu tensor" scheduler crashes.  Pausing admission plus waiting for the
        active set to drain gives Slime a quiescent point before GPU ownership
        moves back to Megatron.
        """
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while True:
            self.raise_if_failed()
            with self._state_lock:
                active_groups = self._active_groups
                active_sessions = self._active_sessions
                admission_in_progress = self._admission_in_progress
            if (
                active_groups <= 0
                and active_sessions <= 0
                and admission_in_progress <= 0
            ):
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise PolarRolloutSchedulerError(
                    "Timed out waiting for Polar async worker to quiesce "
                    f"(active_groups={active_groups}, active_sessions={active_sessions}, "
                    f"admission_in_progress={admission_in_progress})"
                )
            time.sleep(0.1)

    def wait_until_admission_paused(
        self, *, timeout_seconds: float | None
    ) -> None:
        """Wait only for the local submit critical section to close.

        Existing remote episodes deliberately remain live. The subsequent
        SGLang pause_generation barrier serializes each individual model call
        against the weight mutation; after resume, an episode's next GUI turn
        may use the new policy.
        """

        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + timeout_seconds
        )
        while True:
            self.raise_if_failed()
            with self._state_lock:
                admission_in_progress = self._admission_in_progress
            if admission_in_progress <= 0:
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise PolarRolloutSchedulerError(
                    "Timed out waiting for Polar admission to pause "
                    f"(admission_in_progress={admission_in_progress})"
                )
            time.sleep(0.01)

    def raise_if_failed(self) -> None:
        if self._fatal_error is not None:
            raise PolarRolloutSchedulerError(str(self._fatal_error)) from self._fatal_error

    def _buffer_completed_locked(self, admission_window):
        # Queue -> buffer transfer only; ownership/admission count is unchanged.
        while True:
            try:
                completed = self.output_queue.get_nowait()
            except queue.Empty:
                break
            if admission_window is None:
                self._completed_buffer.append(completed)
            else:
                self._completed_by_rollout.setdefault(completed.target_rollout_id, deque()).append(completed)
        self._completed_buffer_size = len(self._completed_buffer) + sum(
            len(groups) for groups in self._completed_by_rollout.values())

    def snapshot_ready_pixel_batch(self, rollout_id):
        """Peek an entire ordered batch WITHOUT consuming or annotating it.

        Caller must finish/cancel this read before ordinary collection begins.
        Immutable pixel_batch copies never share accepted Sample metadata.
        """
        if not _allow_mixed_policy_episode(self.config) or _rollout_admission_window(self.config) is None:
            return None
        self.raise_if_failed()
        with self._state_lock:
            self._buffer_completed_locked(_rollout_admission_window(self.config))
            groups = list(self._completed_by_rollout.get(int(rollout_id), ()))
            if len(groups) != self._batch_size:
                return None
            # Preserve arrival order, including groups whose IDs sort differently.
            for completed in groups:
                stale = max((_sample_policy_staleness(sample, rollout_id, completed.policy_version)
                             for sample in completed.samples if _trainable_token_count(sample) > 0),
                            default=max(0, rollout_id - completed.policy_version))
                if stale > self.config.max_off_policy_steps:
                    return None  # don't speculate filtering/replacement or alter admission
            samples = [sample for completed in groups for sample in completed.samples]
        from slime.utils.early_mm import pixel_batch
        return pixel_batch(samples)

    def drain_completed(
        self,
        *,
        max_groups: int,
        rollout_id: int,
    ) -> list[_CompletedGroup]:
        self.raise_if_failed()
        admission_window = _rollout_admission_window(self.config)

        # Keep queue-to-buffer ownership transfer atomic with respect to
        # _begin_admission. Otherwise qsize has already fallen while
        # _completed_buffer_size is still stale, briefly opening excess slots.
        with self._state_lock:
            self._buffer_completed_locked(admission_window)

        accepted: list[_CompletedGroup] = []
        if admission_window is None:
            source = self._completed_buffer
        else:
            source = self._completed_by_rollout.setdefault(int(rollout_id), deque())
        while source and len(accepted) < max_groups:
            completed = source.popleft()
            if _allow_mixed_policy_episode(self.config):
                per_turn_staleness = [
                    _sample_policy_staleness(
                        sample,
                        accepted_rollout_id=rollout_id,
                        fallback=completed.policy_version,
                    )
                    for sample in completed.samples
                    if _trainable_token_count(sample) > 0
                ]
                staleness = max(
                    per_turn_staleness,
                    default=max(
                        0, int(rollout_id) - completed.policy_version
                    ),
                )
            else:
                staleness = max(
                    0, int(rollout_id) - completed.policy_version
                )
            if staleness > self.config.max_off_policy_steps:
                self._inc_metric("polar/stale_groups")
                reason = (
                    f"staleness {staleness} exceeded max_off_policy_steps="
                    f"{self.config.max_off_policy_steps}"
                )
                self._inc_metric("polar/dropped_groups")
                self._inc_metric("polar/dropped_stale_groups")
                self._inc_metric("polar/dropped_sessions", completed.session_count)
                logger.warning(
                    "Dropping stale Polar group %s task=%s: %s",
                    completed.group_id,
                    completed.task_id,
                    reason,
                )
                continue

            _annotate_accepted_samples(
                completed.samples,
                accepted_rollout_id=rollout_id,
                staleness=staleness,
                policy_version=completed.policy_version,
                scheduler_group_id=completed.group_id,
            )
            accepted.append(completed)

        if admission_window is not None and not source:
            self._completed_by_rollout.pop(int(rollout_id), None)
        with self._state_lock:
            self._completed_buffer_size = len(self._completed_buffer) + sum(
                len(groups) for groups in self._completed_by_rollout.values()
            )
            self._handoff_leased_groups += len(accepted)
        return accepted

    def queue_size(self) -> int:
        with self._state_lock:
            return (
                self.output_queue.qsize()
                + self._completed_buffer_size
                + self.deferred_queue.qsize()
            )

    def snapshot_metrics(self) -> dict[str, float]:
        with self._state_lock:
            out = dict(self._metrics)
            out["polar/scheduler/active_groups"] = float(self._active_groups)
            out["polar/scheduler/active_sessions"] = float(self._active_sessions)
            out["polar/scheduler/completed_buffer"] = float(self._completed_buffer_size)
            out["polar/scheduler/output_queue"] = float(self.output_queue.qsize())
            out["polar/scheduler/deferred_queue"] = float(self.deferred_queue.qsize())
            out["polar/scheduler/handoff_leased_groups"] = float(
                self._handoff_leased_groups
            )
            out["polar/scheduler/policy_version"] = float(self._policy_version)
            out["polar/scheduler/admission_paused"] = float(self._admission_paused)
            out["polar/scheduler/admission_in_progress"] = float(
                self._admission_in_progress
            )
            out["polar/scheduler/policy_admitted_groups"] = float(
                self._policy_admitted_groups
            )
            return out

    def record_quiesce_ms(self, duration_ms: float) -> None:
        with self._state_lock:
            duration_ms = max(0.0, float(duration_ms))
            self._metrics["polar/quiesce_ms"] = duration_ms
            self._metrics["polar/quiesce_ms_total"] = (
                self._metrics.get("polar/quiesce_ms_total", 0.0) + duration_ms
            )
            self._metrics["polar/quiesce_count"] = (
                self._metrics.get("polar/quiesce_count", 0.0) + 1.0
            )

    # -- internal --------------------------------------------------------------

    def _run_loop(self) -> None:
        asyncio.run(self._async_loop())

    async def _async_loop(self) -> None:
        logger.info("Async Polar rollout worker started")
        active: dict[asyncio.Task[None], _PendingGroup] = {}
        active_session_cost = 0
        wakeup = asyncio.Event()

        callback_server: uvicorn.Server | None = None
        callback_task: asyncio.Task[None] | None = None
        if self.config.callback_enabled:
            callback_server, callback_task = await self._start_callback_listener()
        else:
            logger.info(
                "Polar callback disabled; polling terminal tasks every %.3fs",
                self.config.poll_interval,
            )
        timeout = None if self.config.request_timeout is None else httpx.Timeout(self.config.request_timeout)
        try:
            terminal_limits = _episode_client_limits(
                self.config,
                max_connections=self.config.max_terminal_fetch_concurrency,
                max_keepalive_connections=self.config.max_terminal_fetch_concurrency,
            )
            async with (
                httpx.AsyncClient(timeout=timeout, limits=_episode_client_limits(self.config)) as client,
                httpx.AsyncClient(timeout=timeout, limits=terminal_limits) as terminal_client,
                _v2_collector_scope(active, getattr(self.config, "result_transport", "legacy") == "episode-v2"),
            ):
                # "fifo" (default) builds the historical asyncio.Semaphore
                # gates; "oldest_batch_first" builds PrioritySlots keyed by
                # each group's target rollout id.
                fetch_order = getattr(self.config, "terminal_fetch_order", "fifo")
                self._terminal_fetch_semaphore = make_terminal_gate(
                    fetch_order, self.config.max_terminal_fetch_concurrency
                )
                self._terminal_conversion_semaphore = make_terminal_gate(
                    fetch_order, self.config.max_terminal_conversion_concurrency
                )
                if fetch_order != "fifo":
                    logger.info(
                        "Polar terminal fetch/conversion order=%s fetch_slots=%d "
                        "conversion_slots=%d",
                        fetch_order,
                        self.config.max_terminal_fetch_concurrency,
                        self.config.max_terminal_conversion_concurrency,
                    )
                while self._running:
                    done = [t for t in active if t.done()]
                    for t in done:
                        pending = active.pop(t)
                        active_session_cost -= pending.session_cost
                        try:
                            t.result()
                        except Exception as exc:
                            logger.exception("Polar async task failed")
                            self._set_fatal(exc)
                            self._running = False
                    self._record_active_counts(active, active_session_cost)

                    while self._running and self._begin_admission(active, active_session_cost):
                        try:
                            try:
                                next_group = self._next_group_for_submission()
                            except Exception as exc:
                                self._set_fatal(exc)
                                self._running = False
                                break
                            if next_group is None:
                                break
                            session_cost = len(next_group.group)
                            if session_cost > self.config.max_session_concurrency:
                                self._set_fatal(
                                    PolarRolloutSchedulerError(
                                        f"Prompt group needs {session_cost} sessions but "
                                        f"derived max_session_concurrency is "
                                        f"{self.config.max_session_concurrency}"
                                    )
                                )
                                self._running = False
                                break
                            if active_session_cost + session_cost > self.config.max_session_concurrency:
                                self.deferred_queue.put(next_group)
                                break

                            gid = self._group_counter
                            self._group_counter += 1
                            submitted_rollout_id, policy_version = self._rollout_context()
                            admission_window = _rollout_admission_window(
                                self.config
                            )
                            if admission_window is None:
                                target_rollout_id = submitted_rollout_id
                            elif next_group.target_rollout_id is not None:
                                target_rollout_id = int(next_group.target_rollout_id)
                                policy_version = int(next_group.policy_version)
                                submitted_rollout_id = target_rollout_id
                            else:
                                with self._state_lock:
                                    policy_version = self._policy_version
                                    window_start = (
                                        self._admission_window_start_rollout
                                        if _allow_mixed_policy_episode(
                                            self.config
                                        )
                                        else policy_version
                                    )
                                    target_rollout_id = window_start + (
                                        self._policy_admitted_groups // self._batch_size
                                    )
                                    self._policy_admitted_groups += 1
                                submitted_rollout_id = target_rollout_id
                            pending = _PendingGroup(
                                group_id=gid,
                                group=next_group.group,
                                submitted_rollout_id=submitted_rollout_id,
                                policy_version=policy_version,
                                target_rollout_id=target_rollout_id,
                                session_cost=session_cost,
                                retry_count=next_group.retry_count,
                            )
                            task = asyncio.create_task(
                                self._submit_and_collect(
                                    client,
                                    pending,
                                    terminal_client=terminal_client,
                                ),
                                name=f"polar-rollout-task-{gid}",
                            )
                            task.add_done_callback(lambda _: wakeup.set())
                            active[task] = pending
                            active_session_cost += session_cost
                            # Publish active counts before clearing
                            # _admission_in_progress in the finally block.
                            self._record_active_counts(active, active_session_cost)
                        finally:
                            self._end_admission()

                    if self._running:
                        try:
                            await asyncio.wait_for(wakeup.wait(), timeout=0.5)
                        except asyncio.TimeoutError:
                            pass
                        wakeup.clear()

            if active:
                logger.info("Waiting for %d in-flight Polar tasks", len(active))
                await asyncio.gather(*active.keys(), return_exceptions=True)
        finally:
            if callback_server is not None and callback_task is not None:
                callback_server.should_exit = True
                try:
                    await asyncio.wait_for(callback_task, timeout=5.0)
                except asyncio.TimeoutError:
                    logger.warning("Callback listener did not shut down within 5s")
        logger.info("Async Polar rollout worker stopped")

    async def _start_callback_listener(self) -> tuple[uvicorn.Server, asyncio.Task[None]]:
        """Bind a FastAPI listener for TaskResult callbacks."""
        app = FastAPI()
        install_gzip_request_middleware(app)

        @app.post("/callback/task_result")
        async def on_task_result(request: Request) -> dict[str, Any]:
            payload = await request.json()
            task_id = payload.get("task_id") if isinstance(payload, dict) else None
            if not task_id:
                return {"ok": False, "reason": "missing task_id"}
            try:
                result = TaskResult.model_validate(payload)
            except Exception:
                logger.exception("Invalid callback payload for task %s", task_id)
                return {"ok": False, "reason": "invalid payload"}
            self._task_results[task_id] = result
            event = self._task_events.get(task_id)
            if event is not None:
                event.set()
            return {"ok": True}

        config = uvicorn.Config(
            app=app, host=self.config.callback_host, port=0,
            log_level="warning", lifespan="on",
        )
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(), name="polar-callback-listener")
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        self._callback_url = f"http://{self.config.callback_host}:{port}/callback/task_result"
        logger.info("Polar trainer callback listener bound to %s", self._callback_url)
        return server, task

    async def _submit_and_collect(
        self,
        client: httpx.AsyncClient,
        pending: _PendingGroup,
        *,
        terminal_client: httpx.AsyncClient | None = None,
    ) -> None:
        last_error: BaseException | None = None

        if self._running:
            try:
                completed = await self._submit_attempt(
                    client,
                    pending,
                    terminal_client=terminal_client,
                )
                with self._state_lock:
                    self._consecutive_dropped_groups = 0
                await self._emit_completed(completed)
                return
            except (CpuPreprocessContractError, OutcomeContractError, EpisodeTransportError,
                    SubmissionError, httpx.RequestError, httpx.HTTPStatusError, TimeoutError):
                # A malformed preprocessing contract is not an environment
                # failure: never retry the GUI task or silently discard it.
                raise
            except RolloutLogprobError as exc:
                if self.config.model_failure_policy in OUTCOME_POLICIES:
                    raise OutcomeContractError("new outcome policy requires aligned finite behavior logprobs") from exc
                last_error = exc
            except ValidationError as exc:
                # Native Trace/TaskStatus validation precedes the adapter.
                # Invalid token/logprob/mask lengths must not become an
                # ordinary GUI task retry under the new learning contract.
                if self.config.model_failure_policy in OUTCOME_POLICIES:
                    raise OutcomeContractError("invalid terminal rollout payload schema") from exc
                last_error = exc
            except Exception as exc:
                last_error = exc

        if last_error is None:
            return

        if _is_zero_trainable_error(last_error):
            category_metric = "polar/dropped_zero_trainable_groups"
            reason = "zero trainable tokens"
        elif isinstance(last_error, PolarLowCompleteAcceptFractionError):
            category_metric = "polar/dropped_low_complete_fraction_groups"
            reason = "low complete accept fraction"
        elif isinstance(last_error, RolloutLogprobError):
            category_metric = "polar/dropped_logprob_error_groups"
            reason = "rollout logprob error"
        else:
            category_metric = "polar/dropped_failed_groups"
            reason = "task failure"

        self._inc_metric("polar/dropped_groups")
        self._inc_metric(category_metric)
        self._inc_metric("polar/dropped_sessions", pending.session_cost)
        with self._state_lock:
            self._consecutive_dropped_groups += 1
            consecutive_drops = self._consecutive_dropped_groups
            self._metrics["polar/consecutive_dropped_groups"] = float(consecutive_drops)
        logger.warning(
            "Dropping Polar group %s because of %s: %s",
            pending.group_id,
            reason,
            last_error,
        )
        if consecutive_drops >= self.config.max_consecutive_dropped_groups:
            raise PolarRolloutSchedulerError(
                "Aborting after "
                f"{consecutive_drops} consecutive dropped Polar groups; "
                f"last error: {last_error}"
            )
        retry_count = pending.retry_count + 1
        if retry_count >= self.config.max_consecutive_dropped_groups:
            raise PolarRolloutSchedulerError(
                f"Aborting group after {retry_count} failed attempts; "
                f"last error: {last_error}"
            )
        # Preserve the original data-source group on retry. Pulling a fresh
        # group here crosses a Frontier Sampling batch boundary and mixes two
        # task-selection distributions in one optimizer step.
        self.deferred_queue.put(
            _DeferredGroup(
                group=pending.group,
                retry_count=retry_count,
                target_rollout_id=pending.target_rollout_id,
                policy_version=pending.policy_version,
            )
        )
        self._inc_metric("polar/retried_groups")
        # A dead Relay listener used to turn this path into an unbounded hot
        # loop (thousands of retries per second).  Keep retry pressure bounded.
        await asyncio.sleep(1.0)
        return

    async def _submit_attempt(
        self,
        client: httpx.AsyncClient,
        pending: _PendingGroup,
        *,
        terminal_client: httpx.AsyncClient | None = None,
    ) -> _CompletedGroup:
        attempt_started = time.monotonic()
        attempt_started_wall = time.time()  # telemetry only
        payload = _build_task_payload(
            args=self.args, config=self.config, group=pending.group,
            rollout_id=pending.group_id, task_position=0,
        )
        payload["task_id"] = str(payload["task_id"])
        _attach_scheduler_metadata(
            payload,
            group_id=pending.group_id,
            policy_version=pending.policy_version,
            rollout_step=pending.submitted_rollout_id,
        )
        payload_finished = time.monotonic()
        incremental = None
        if getattr(self.config, "result_transport", "legacy") == "episode-v2":
            incremental = await _collect_episode_v2(
                self.config, client, terminal_client or client, payload, pending.group,
                fetch_semaphore=self._terminal_fetch_semaphore,
                conversion_semaphore=self._terminal_conversion_semaphore,
                max_tokens=_resolve_max_tokens(self.args),
                slot_priority=pending.target_rollout_id,
            )
            task_result = incremental.task_result
        elif self.config.callback_enabled:
            task_result = await self._submit_with_callback(client, payload)
        else:
            task_result = await _submit_and_wait_for_task(
                client,
                self.config.rollout_server_url,
                payload,
                poll_interval=self.config.poll_interval,
                terminal_fetch_semaphore=self._terminal_fetch_semaphore,
                terminal_client=terminal_client,
                terminal_fetch_priority=pending.target_rollout_id,
            )
        result_received = time.monotonic()

        rejection_reason = self._task_rejection_reason(task_result, pending.group)
        if rejection_reason is not None:
            raise PolarRolloutSchedulerError(
                f"Task {task_result.task_id} cannot be accepted: {rejection_reason}"
            )

        # SGLang starts at weight_version=0 and Slime performs one mandatory
        # actor-to-serving synchronization before logical rollout version 0.
        # The distributed updater publishes the logical actor version + 1;
        # macro-policy updates advance that transport label by K at a time.
        with self._state_lock:
            # A target batch cannot causally contain a policy newer than the
            # target itself, nor one the scheduler has not yet committed.
            maximum_weight_version = min(
                self._policy_version + 1,
                pending.target_rollout_id + 1,
            )
        policy_summary = _validate_episode_policy_versions(
            task_result,
            expected_weight_version=pending.policy_version + 1,
            maximum_weight_version=maximum_weight_version,
            allow_mixed_policy_episode=self.config.allow_mixed_policy_episode,
            require_weight_versions=self.config.allow_mixed_policy_episode,
        )
        if policy_summary.mixed_sessions:
            self._inc_metric(
                "polar/mixed_policy_sessions",
                policy_summary.mixed_sessions,
            )
            self._inc_metric(
                "polar/policy_version_transitions",
                policy_summary.version_transitions,
            )
            logger.info(
                "Polar mixed-policy task=%s sessions=%d mixed_sessions=%d "
                "version_transitions=%d versions=%s",
                task_result.task_id,
                policy_summary.sessions,
                policy_summary.mixed_sessions,
                policy_summary.version_transitions,
                policy_summary.versions,
            )

        conversion_started = time.monotonic()
        conversion_semaphore = self._terminal_conversion_semaphore
        if incremental is not None:
            group_samples = [sample for episode in incremental.callback_results for sample in episode]
        elif conversion_semaphore is None:
            group_samples = await asyncio.to_thread(
                _convert_task_result_to_samples,
                self.config,
                task_result,
                pending.group,
                max_tokens=_resolve_max_tokens(self.args),
            )
        else:
            async with acquire_slot(conversion_semaphore, pending.target_rollout_id):
                group_samples = await asyncio.to_thread(
                    _convert_task_result_to_samples,
                    self.config,
                    task_result,
                    pending.group,
                    max_tokens=_resolve_max_tokens(self.args),
                )
        conversion_finished = time.monotonic()
        if not group_samples:
            raise PolarRolloutSchedulerError(f"Task {task_result.task_id} converted to zero samples")
        all_error_group = _accept_masked_all_error_group(
            self.config, task_result, group_samples
        )
        if not _has_trainable_tokens(group_samples) and not all_error_group:
            raise PolarRolloutSchedulerError(
                f"Task {task_result.task_id} produced zero trainable tokens"
            )
        rejection_reason = _low_complete_accept_fraction_rejection_reason(
            self.config, task_result, group_samples
        )
        if rejection_reason is not None and not all_error_group:
            raise PolarLowCompleteAcceptFractionError(
                f"Task {task_result.task_id} cannot be accepted: {rejection_reason}"
            )
        if all_error_group:
            self._inc_metric("polar/accepted_all_error_groups")
            self._inc_metric("polar/accepted_all_error_sessions", len(task_result.results))
            logger.warning(
                "Accepting fully masked all-error Polar group %s (%d sessions): "
                "no policy gradient or Frontier outcome update for these episodes",
                pending.group_id,
                len(task_result.results),
            )
            for sample in group_samples:
                sample.metadata["polar"]["accepted_all_error_group"] = True

        bridge_timing_ms = {
            "payload_render": round(
                max(0.0, payload_finished - attempt_started) * 1000.0,
                3,
            ),
            "task_submit_and_terminal_wait": round(
                max(0.0, result_received - payload_finished) * 1000.0,
                3,
            ),
            "task_result_to_samples": round(
                max(0.0, conversion_finished - conversion_started) * 1000.0,
                3,
            ),
        }
        if incremental is not None:
            # New explicit keys: conversion sums overlap rollout/each other;
            # don't mistake the tiny final gather for all conversion work.
            bridge_timing_ms["episode_conversion_sum"] = round(
                sum(t.callback_ms for t in incremental.episode_timings), 3,
            )
            bridge_timing_ms["episode_fetch_sum"] = round(
                sum(t.fetch_ms for t in incremental.episode_timings), 3,
            )
        for sample in group_samples:
            metadata = getattr(sample, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
                sample.metadata = metadata
            polar_meta = metadata.setdefault("polar", {})
            if isinstance(polar_meta, dict):
                polar_meta["bridge_timing_ms"] = dict(bridge_timing_ms)
        logger.info(
            "Polar bridge timing task=%s callback=%s payload_render_ms=%.3f "
            "submit_wait_ms=%.3f result_to_samples_ms=%.3f samples=%d",
            task_result.task_id,
            self.config.callback_enabled,
            bridge_timing_ms["payload_render"],
            bridge_timing_ms["task_submit_and_terminal_wait"],
            bridge_timing_ms["task_result_to_samples"],
            len(group_samples),
        )
        if incremental is not None:
            # Additive JSONL telemetry; fail-open, never mutates results/samples.
            emit_episode_transport_record(
                collected=incremental,
                group_id=pending.group_id,
                target_rollout_id=pending.target_rollout_id,
                submitted_rollout_id=pending.submitted_rollout_id,
                policy_version=pending.policy_version,
                retry_count=pending.retry_count,
                fetch_order=getattr(self.config, "terminal_fetch_order", "fifo"),
                fetch_slots=getattr(self.config, "max_terminal_fetch_concurrency", None),
                conversion_slots=getattr(
                    self.config, "max_terminal_conversion_concurrency", None
                ),
                attempt_started_at=attempt_started_wall,
                group_converted_at=time.time(),
            )

        return _CompletedGroup(
            group_id=pending.group_id,
            group=pending.group,
            samples=group_samples,
            task_id=task_result.task_id,
            submitted_rollout_id=pending.submitted_rollout_id,
            policy_version=pending.policy_version,
            target_rollout_id=pending.target_rollout_id,
            session_count=len(task_result.results),
        )

    async def _emit_completed(self, completed: _CompletedGroup) -> None:
        while self._running:
            try:
                self.output_queue.put_nowait(completed)
                self._inc_metric("polar/completed_groups")
                return
            except queue.Full:
                self._inc_metric("polar/output_queue_full_waits")
                await asyncio.sleep(0.1)

    def _next_group_for_submission(self) -> _DeferredGroup | None:
        try:
            deferred = self.deferred_queue.get_nowait()
            self._inc_metric("polar/deferred_queue_dequeues")
            return deferred
        except queue.Empty:
            pass

        groups = self.data_source.get_samples(1)
        if not groups:
            return None
        group = groups[0]
        if not group:
            raise PolarRolloutSchedulerError("Slime data source returned an empty sample group")
        return _DeferredGroup(group=group)

    def _begin_admission(
        self,
        active: dict[asyncio.Task[None], _PendingGroup],
        active_session_cost: int,
    ) -> bool:
        """Reserve one admission slot atomically with pause_admission()."""
        with self._state_lock:
            if self._admission_paused:
                return False
            if len(active) >= self.config.max_concurrency:
                return False
            if active_session_cost >= self.config.max_session_concurrency:
                return False
            # A retry already consumed one slot in the per-policy admission
            # budget.  It must be allowed to run even when the new-group
            # budget is full, otherwise one transient failure deadlocks the
            # macro at its weight-update boundary.
            retry_waiting = not self.deferred_queue.empty()
            admission_window = _rollout_admission_window(self.config)
            if (
                admission_window is not None
                and not retry_waiting
                and self._policy_admitted_groups
                >= self._batch_size * admission_window
            ):
                return False
            if admission_window is not None and not retry_waiting:
                window_start = (
                    self._admission_window_start_rollout
                    if _allow_mixed_policy_episode(self.config)
                    else self._policy_version
                )
                next_target = window_start + (
                    self._policy_admitted_groups // self._batch_size
                )
                num_rollout = getattr(
                    getattr(self, "args", None), "num_rollout", None
                )
                if num_rollout is not None and next_target >= int(num_rollout):
                    # A rolling lookahead near the end of a finite run must
                    # shrink instead of launching batches the trainer will
                    # never consume. Otherwise normal completion can leave up
                    # to ``window - 1`` remote OSWorld batches behind.
                    return False
            owned_groups = (
                len(active)
                + self.output_queue.qsize()
                + self._completed_buffer_size
                + self._handoff_leased_groups
            )
            if owned_groups >= (self._batch_size * self.config.max_async_level):
                return False
            self._admission_in_progress += 1
            return True

    def _end_admission(self) -> None:
        with self._state_lock:
            if self._admission_in_progress <= 0:
                raise RuntimeError("Polar admission reservation underflow")
            self._admission_in_progress -= 1

    def _task_rejection_reason(self, task_result: TaskResult, group: list[Any]) -> str | None:
        if task_result.status != "completed":
            return f"task status={task_result.status}"
        if not task_result.results:
            return "empty task results"
        if len(task_result.results) != len(group):
            return f"session count {len(task_result.results)} != expected {len(group)}"
        return None

    def _rollout_context(self) -> tuple[int, int]:
        with self._state_lock:
            return self._current_rollout_id, self._policy_version

    def _shared_completed_buffer_size(self) -> int:
        with self._state_lock:
            return self._completed_buffer_size

    def _record_active_counts(
        self,
        active: dict[asyncio.Task[None], _PendingGroup],
        active_session_cost: int,
    ) -> None:
        with self._state_lock:
            self._active_groups = len(active)
            self._active_sessions = active_session_cost

    def _inc_metric(self, key: str, amount: float = 1.0) -> None:
        with self._state_lock:
            self._metrics[key] = self._metrics.get(key, 0.0) + amount

    def _set_fatal(self, exc: BaseException) -> None:
        with self._state_lock:
            if self._fatal_error is None:
                self._fatal_error = exc

    async def _submit_with_callback(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> TaskResult:
        """Submit a task, wait on its completion event, and fall back to polling."""
        task_id = payload["task_id"]
        # Register event BEFORE submit so a fast callback cannot arrive first.
        event = asyncio.Event()
        self._task_events[task_id] = event
        payload["callback_url"] = self._callback_url
        base_url = self.config.rollout_server_url
        try:
            await submit_task(base_url, payload)
            return await self._await_task_result(client, task_id, event)
        finally:
            self._task_events.pop(task_id, None)
            self._task_results.pop(task_id, None)

    async def _await_task_result(
        self,
        client: httpx.AsyncClient,
        task_id: str,
        event: asyncio.Event,
    ) -> TaskResult:
        """Wait on the completion event with a defensive 60s fallback poll."""
        base_url = self.config.rollout_server_url
        while True:
            try:
                await asyncio.wait_for(event.wait(), timeout=_CALLBACK_FALLBACK_POLL_SECONDS)
            except asyncio.TimeoutError:
                status_resp = await client.get(
                    f"{base_url}/rollout/task/{task_id}",
                    timeout=_TERMINAL_POLL_READ_TIMEOUT_SECONDS,
                )
                status_resp.raise_for_status()
                status = await asyncio.to_thread(_accepted_task_status, status_resp, task_id)
                if status.status in ("completed", "failed"):
                    return TaskResult(
                        task_id=task_id, status=status.status,
                        results=status.results, result_paths=status.result_paths,
                    )
                continue
            result = self._task_results.get(task_id)
            if result is not None:
                if result.task_id != task_id or result.status not in {"completed", "failed"}:
                    raise EpisodeTransportError("Invalid callback terminal identity/state")
                return result
            # Race: event set but result missing — re-poll once.
            status_resp = await client.get(
                f"{base_url}/rollout/task/{task_id}",
                timeout=_TERMINAL_POLL_READ_TIMEOUT_SECONDS,
            )
            status_resp.raise_for_status()
            status = await asyncio.to_thread(_accepted_task_status, status_resp, task_id)
            if status.status == "running":
                event.clear()
                continue
            return TaskResult(
                task_id=task_id, status=status.status,
                results=status.results, result_paths=status.result_paths,
            )


# ---------------------------------------------------------------------------
# One-shot eval rollout
# ---------------------------------------------------------------------------
async def _run_eval_rollout(
    args: Any,
    rollout_id: int,
    data_source: Any,
) -> Any:
    config = resolve_polar_slime_config(args)
    eval_datasets = list(getattr(args, "eval_datasets", []) or [])
    if eval_datasets:
        data: dict[str, dict[str, Any]] = {}
        metrics: dict[str, Any] = {}
        for dataset_cfg in eval_datasets:
            dataset_name, dataset_data, dataset_metrics = await _run_eval_dataset(
                args=args,
                config=config,
                rollout_id=rollout_id,
                dataset_cfg=dataset_cfg,
            )
            data[dataset_name] = dataset_data
            metrics.update(_prefix_eval_metrics(dataset_name, dataset_metrics))

        RolloutFnEvalOutput = _load_rollout_eval_output_type()
        return RolloutFnEvalOutput(data=data, metrics=metrics)

    logger.warning(
        "Polar eval called without args.eval_datasets; falling back to the training data source. "
        "Pass --eval-prompt-data to evaluate validation prompts."
    )
    sample_groups = _pull_sample_groups(data_source, args.rollout_batch_size)
    dataset_data, metrics = await _submit_eval_groups(
        args=args,
        config=config,
        dataset_name=config.eval_dataset_name,
        rollout_id=rollout_id,
        sample_groups=sample_groups,
    )
    RolloutFnEvalOutput = _load_rollout_eval_output_type()
    return RolloutFnEvalOutput(
        data={config.eval_dataset_name: dataset_data},
        metrics=metrics,
    )


async def _run_eval_dataset(
    *,
    args: Any,
    config: PolarSlimeConfig,
    rollout_id: int,
    dataset_cfg: Any,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    dataset_name = str(getattr(dataset_cfg, "name", "") or config.eval_dataset_name)
    sample_groups = _load_eval_sample_groups(args, dataset_cfg)
    dataset_data, metrics = await _submit_eval_groups(
        args=args,
        config=config,
        dataset_name=dataset_name,
        rollout_id=rollout_id,
        sample_groups=sample_groups,
    )
    return dataset_name, dataset_data, metrics


async def _submit_eval_groups(
    *,
    args: Any,
    config: PolarSlimeConfig,
    dataset_name: str,
    rollout_id: int,
    sample_groups: list[list[Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not sample_groups:
        raise ValueError("Polar eval dataset produced no sample groups")

    timeout = None if config.request_timeout is None else httpx.Timeout(config.request_timeout)
    semaphore = asyncio.Semaphore(config.max_concurrency)
    fetch_semaphore = asyncio.Semaphore(config.max_terminal_fetch_concurrency)
    conversion_semaphore = asyncio.Semaphore(config.max_terminal_conversion_concurrency)
    converted_episodes = {}

    async def _run_one(position: int, group: list[Any]) -> TaskResult:
        async with semaphore:
            payload = _build_task_payload(
                args=args, config=config, group=group,
                rollout_id=rollout_id, task_position=position,
            )
            payload["task_id"] = _eval_task_id(
                payload["task_id"],
                dataset_name=dataset_name,
                rollout_id=rollout_id,
                position=position,
            )
            _attach_scheduler_metadata(
                payload,
                group_id=position,
                policy_version=rollout_id,
                rollout_step=rollout_id,
            )
            if getattr(config, "result_transport", "legacy") == "episode-v2":
                result = await _collect_episode_v2(
                    config, client, bulk_client, payload, group,
                    fetch_semaphore=fetch_semaphore,
                    conversion_semaphore=conversion_semaphore,
                    max_tokens=_resolve_max_tokens(args),
                )
                converted_episodes[position] = [s for ep in result.callback_results for s in ep]
                return result.task_result
            return await _submit_and_wait_for_task(client, config.rollout_server_url, payload)

    async with (httpx.AsyncClient(timeout=timeout, limits=_episode_client_limits(config)) as client,
                httpx.AsyncClient(timeout=timeout, limits=_episode_client_limits(config)) as bulk_client):
        if getattr(config, "result_transport", "legacy") == "episode-v2":
            owned = [asyncio.create_task(_run_one(pos, g)) for pos, g in enumerate(sample_groups)]
            async with _v2_collector_scope(owned, True):
                task_results = await asyncio.gather(*owned)
        else:
            task_results = await asyncio.gather(
                *(_run_one(pos, g) for pos, g in enumerate(sample_groups))
            )

    output_groups: list[list[Any]] = []
    max_tokens = _resolve_max_tokens(args)
    for position, (group, task_result) in enumerate(zip(sample_groups, task_results, strict=True)):
        output_groups.append(
            converted_episodes[position] if position in converted_episodes else _convert_task_result_to_samples(
                config, task_result, group,
                max_tokens=max_tokens,
            )
        )

    metrics = _build_metrics(
        config,
        task_results,
        output_groups,
        reward_filter="completed",
    )
    flat_samples = [sample for group in output_groups for sample in group]
    reward_samples = _completed_session_samples(flat_samples)

    return {
        "rewards": [_extract_sample_reward(s, config.reward_key) for s in reward_samples],
        "all_rewards": [_extract_sample_reward(s, config.reward_key) for s in flat_samples],
        "truncated": [_is_truncated(s) for s in reward_samples],
        "all_truncated": [_is_truncated(s) for s in flat_samples],
        "samples": flat_samples,
    }, metrics


def _eval_task_id(base_task_id: Any, *, dataset_name: str, rollout_id: int, position: int) -> str:
    """Namespace eval task ids away from train task ids.

    Training ids commonly use ``{rollout_id}-{sample.group_index}``; eval uses
    ``position`` as group index, so eval 11 / item 11 would collide with train
    group 11. A suffix keeps task polling and persisted result dirs separate.
    """
    safe_dataset = "".join(
        ch if ch.isalnum() or ch in "._-" else "_" for ch in dataset_name
    )
    return f"{base_task_id}-eval-{safe_dataset}-{rollout_id}-{position}"


def _completed_session_samples(samples: list[Any]) -> list[Any]:
    return [
        sample for sample in samples
        if _sample_session_status(sample) == "COMPLETED"
        and not bool(
            (getattr(sample, "metadata", {}) or {})
            .get("polar", {})
            .get("placeholder")
        )
    ]


def _sample_session_status(sample: Any) -> str | None:
    polar_meta = (getattr(sample, "metadata", {}) or {}).get("polar", {})
    status = polar_meta.get("session_status")
    return getattr(status, "value", status)


def _load_eval_sample_groups(args: Any, dataset_cfg: Any) -> list[list[Any]]:
    Sample = _load_sample_type()
    path = str(getattr(dataset_cfg, "path"))
    input_key = getattr(dataset_cfg, "input_key", None) or getattr(args, "input_key", "prompt")
    label_key = getattr(dataset_cfg, "label_key", None) or getattr(args, "label_key", None)
    metadata_key = getattr(dataset_cfg, "metadata_key", None) or getattr(args, "metadata_key", "metadata")
    tool_key = getattr(dataset_cfg, "tool_key", None) or getattr(args, "tool_key", None)
    group_size = int(
        getattr(dataset_cfg, "n_samples_per_eval_prompt", None)
        or getattr(args, "n_samples_per_eval_prompt", None)
        or 1
    )
    if group_size <= 0:
        raise ValueError("n_samples_per_eval_prompt must be positive")

    groups: list[list[Any]] = []
    sample_index = 0
    for prompt_index, row in enumerate(_read_jsonl_rows(path)):
        if input_key not in row:
            raise KeyError(f"Eval row {prompt_index} in {path} missing input key {input_key!r}")

        metadata = _inject_eval_metadata(dataset_cfg, row.get(metadata_key))
        if tool_key and tool_key in row:
            tools = row[tool_key]
            if isinstance(tools, str):
                tools = json.loads(tools)
            metadata["tools"] = tools

        group: list[Any] = []
        for _ in range(group_size):
            sample = Sample(
                prompt=copy.deepcopy(row[input_key]),
                label=row.get(label_key) if label_key else None,
                metadata=copy.deepcopy(metadata),
                group_index=prompt_index,
                index=sample_index,
            )
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            group.append(sample)
            sample_index += 1
        groups.append(group)

    return groups


def _read_jsonl_rows(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Eval row {line_number} in {path} is not a JSON object")
            rows.append(row)
    return rows


def _inject_eval_metadata(dataset_cfg: Any, sample_metadata: Any) -> dict[str, Any]:
    inject = getattr(dataset_cfg, "inject_metadata", None)
    if callable(inject):
        metadata = inject(sample_metadata)
    elif isinstance(sample_metadata, dict):
        metadata = dict(sample_metadata)
    else:
        metadata = {}
    return metadata


def _prefix_eval_metrics(dataset_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    prefixed: dict[str, Any] = {}
    for key, value in metrics.items():
        if key.startswith("polar/"):
            prefixed[f"polar/eval/{dataset_name}/{key.removeprefix('polar/')}"] = value
        else:
            prefixed[f"polar/eval/{dataset_name}/{key}"] = value
    return prefixed


def _pull_sample_groups(data_source: Any, batch_size: int) -> list[list[Any]]:
    getter = getattr(data_source, "get_samples", None)
    if callable(getter):
        groups = getter(batch_size)
    elif callable(data_source):
        groups = data_source(batch_size)
    else:
        raise ValueError("data_source must expose get_samples(num_samples) or be callable")
    if not isinstance(groups, list):
        raise ValueError("data_source.get_samples must return a list of sample groups")
    for group in groups:
        if not group:
            raise ValueError("Slime data source returned an empty sample group")
    return groups


def _build_metrics(
    config: PolarSlimeConfig,
    task_results: list[TaskResult],
    output_groups: list[list[Any]],
    *,
    reward_filter: str = "all",
) -> dict[str, Any]:
    flat_samples = [sample for group in output_groups for sample in group]
    all_rewards = [_extract_sample_reward(s, config.reward_key) for s in flat_samples]
    completed_rewards = [
        _extract_sample_reward(s, config.reward_key)
        for s in _completed_session_samples(flat_samples)
    ]
    if reward_filter == "all":
        rewards = all_rewards
    elif reward_filter == "completed":
        rewards = completed_rewards
    else:
        raise ValueError("reward_filter must be 'all' or 'completed'")
    metrics: dict[str, Any] = {}
    metrics.update(_polar_extra_metrics(flat_samples, rewards, config.reward_key))
    return metrics


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def generate_rollout_polar_async(args: Any, rollout_id: int, data_source: Any, evaluation: bool = False) -> Any:
    """Slime-compatible async rollout entrypoint.

    Training runs are served by a persistent background worker that pulls
    from ``data_source`` and drains completed groups on each call.
    Evaluation runs are served by a one-shot submit+poll batch over the
    same async HTTP surface.
    """
    if evaluation:
        return asyncio.run(_run_eval_rollout(args, rollout_id, data_source))

    async_worker = get_global_async_worker(args, data_source)
    async_worker.set_rollout_context(rollout_id)
    async_worker.begin_batch_collection(rollout_id)
    target = getattr(args, "rollout_batch_size", 1)

    data: list[list[Any]] = []
    start = time.monotonic()
    last_progress = start

    while len(data) < target:
        made_progress = False
        completed_groups = async_worker.drain_completed(
            max_groups=target - len(data),
            rollout_id=rollout_id,
        )
        for completed in completed_groups:
            data.append(completed.samples)
            made_progress = True

        now = time.monotonic()
        if made_progress:
            last_progress = now
        elif now - last_progress > 60:
            logger.warning(
                "No progress for 60s. Queue=%d, accepted=%d/%d",
                async_worker.queue_size(), len(data), target,
            )
            last_progress = now

        if len(data) < target:
            time.sleep(0.05)

    elapsed = time.monotonic() - start
    logger.info("Async rollout collected %d groups in %.1fs (queue=%d)", len(data), elapsed, async_worker.queue_size())

    flat = [s for g in data for s in g]
    rewards = [_extract_sample_reward(s, async_worker.config.reward_key) for s in flat]
    metrics: dict[str, Any] = {}
    metrics.update(_polar_extra_metrics(flat, rewards, async_worker.config.reward_key))
    metrics.update(async_worker.snapshot_metrics())
    metrics["polar/rollout_collect_ms"] = max(0.0, elapsed * 1000.0)
    episode_quality = episode_format_quality(async_worker.config, metrics)
    if episode_quality is not None:
        metrics["polar/format/terminal_episode_failure_fraction"] = episode_quality["fraction"]
        metrics["polar/format/episode_quality_warning"] = float(episode_quality["warning"])
        if episode_quality["warning"]:
            logger.warning("EPISODE_FORMAT_QUALITY_WARNING rollout_id=%s counts=%s", rollout_id, episode_quality)
    # Bounded observer only: no images, extra model forward, sample mutation,
    # or reward/Frontier update. Diagnostic IO failure never disables the gate.
    try:
        dump_format_examples(args, flat, rollout_id)
    except Exception:
        logger.exception("Bounded format diagnostic failed; quality gate remains active")
    try:
        _require_format_quality(async_worker.config, metrics, rollout_id=rollout_id,
                                streak_state=getattr(async_worker, "_episode_format_streak", None))
    except FormatErrorThresholdExceeded as exc:
        from slime.observability.lightweight_debug import append_lightweight_debug, build_rollout_group_records
        for record in build_rollout_group_records(flat, args, rollout_id):
            append_lightweight_debug(record)
        append_lightweight_debug({"record_type": "format_threshold_stop", "component": "polar_rollout",
            "rollout_id": rollout_id, "threshold": async_worker.config.format_stop_threshold,
            "episode_threshold": getattr(async_worker.config, "episode_format_stop_threshold", None),
            "metrics": metrics, "batch_not_handed_to_trainer": True})
        try:
            from slime.observability import logging_utils
            from slime.observability.metric_utils import compute_rollout_step
            if getattr(args, "use_wandb", False) or getattr(args, "use_tensorboard", False):
                logging_utils.log(args, {**metrics, "polar/format/quality_stop": 1.0,
                    "rollout/step": compute_rollout_step(args, rollout_id)}, step_key="rollout/step")
        except Exception:
            logger.exception("Quality-stop metric upload failed; hard stop remains in force")
        # Stop new admissions immediately. Existing remote requests are cleaned
        # up by the run controller; do not relabel their outcomes or train this batch.
        with async_worker._state_lock:
            async_worker._admission_paused = True
            async_worker._fatal_error = exc
            async_worker._running = False
        logger.error("FORMAT_ERROR_THRESHOLD_EXCEEDED rollout_id=%s metrics=%s", rollout_id, metrics)
        raise
    if getattr(async_worker.config, "accept_all_error_groups", False):
        try:
            _require_trainable_batch(data)
        except PolarRolloutSchedulerError:
            # A rejected batch never reaches normal rollout/W&B logging. Keep
            # its compact quality evidence without recording a fake step.
            logger.error("Rejected all-zero rollout_id=%s quality_metrics=%s", rollout_id, metrics)
            raise
    _maybe_dump_longest_trace_artifact(rollout_id, data)
    RolloutFnTrainOutput = _load_rollout_train_output_type()
    return RolloutFnTrainOutput(samples=data, metrics=metrics)


def _quiesce_timeout_seconds(args: Any) -> float | None:
    value = getattr(args, "polar_quiesce_timeout", None)
    if value is None:
        value = getattr(args, "polar_request_timeout", None)
    if value is None:
        return None
    value = float(value)
    return value if value > 0 else None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    return text not in {"", "0", "false", "no", "off", "none"}


def _maybe_dump_longest_trace_artifact(
    rollout_id: int, data: list[list[Any]], *, interval: int = _LONGEST_TRACE_ARTIFACT_INTERVAL
) -> None:
    """Dump the longest session in this rollout's batch as a wandb artifact.

    Groups samples by ``session_id``, picks the session with the largest
    aggregated assistant tokens, and writes its full message chain (per
    trace) to a JSON artifact. Silently no-ops if wandb isn't initialized.
    """
    if interval <= 0 or rollout_id % interval != 0:
        return
    try:
        import wandb
    except ImportError:
        return
    if getattr(wandb, "run", None) is None:
        return

    by_session: dict[str, list[Any]] = {}
    for group in data:
        for sample in group:
            sid = getattr(sample, "session_id", None) or "unknown"
            by_session.setdefault(sid, []).append(sample)
    if not by_session:
        return

    def _session_tokens(samples: list[Any]) -> int:
        return sum(int(getattr(s, "response_length", 0) or 0) for s in samples)

    longest_sid, longest_samples = max(by_session.items(), key=lambda kv: _session_tokens(kv[1]))
    total_tokens = _session_tokens(longest_samples)
    if total_tokens <= 0:
        return

    longest_samples = sorted(
        longest_samples,
        key=lambda s: int((s.metadata.get("polar") or {}).get("trace_index", 0) or 0),
    )
    traces = []
    for sample in longest_samples:
        polar_meta = sample.metadata.get("polar") or {}
        trace_debug = polar_meta.get("trace_debug") or {}
        status = getattr(sample, "status", None)
        traces.append({
            "trace_index": polar_meta.get("trace_index"),
            "finish_reason": trace_debug.get("finish_reason"),
            "response_length": int(getattr(sample, "response_length", 0) or 0),
            "status": getattr(status, "value", None) if status is not None else None,
            "prompt_messages": sample.prompt if isinstance(sample.prompt, list) else [],
            "response_messages": trace_debug.get("response_messages") or [],
        })

    first = longest_samples[0]
    first_meta = first.metadata.get("polar") or {}
    reward = getattr(first, "reward", None)
    if isinstance(reward, dict):
        session_reward = float(reward.get("score", 0.0))
    elif isinstance(reward, (int, float)):
        session_reward = float(reward)
    else:
        session_reward = 0.0

    payload = {
        "rollout_id": int(rollout_id),
        "session_id": longest_sid,
        "task_id": first_meta.get("task_id"),
        "node_id": first_meta.get("node_id"),
        "total_assistant_tokens": int(total_tokens),
        "session_reward": session_reward,
        "num_traces": len(traces),
        "traces": traces,
    }

    try:
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / f"longest_trace_r{rollout_id}.json"
            fpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
            artifact = wandb.Artifact(
                name=f"longest_trace_r{rollout_id}", type="rollout-trace"
            )
            artifact.add_file(str(fpath))
            wandb.run.log_artifact(artifact)
    except Exception:
        logger.exception("Failed to log longest-trace wandb artifact")
        return

    logger.info(
        "Logged longest-trace artifact rollout=%d session=%s traces=%d tokens=%d",
        rollout_id, longest_sid, len(traces), total_tokens,
    )


def _group_index_for(group: list[Any]) -> int:
    if group and getattr(group[0], "group_index", None) is not None:
        return int(group[0].group_index)
    return -1


def _extract_sample_reward(sample: Any, reward_key: str) -> float:
    reward = getattr(sample, "reward", None)
    if isinstance(reward, dict):
        if reward_key in reward:
            return float(reward[reward_key])
        if "score" in reward:
            return float(reward["score"])
    if isinstance(reward, (int, float)):
        return float(reward)
    return 0.0


def _trace_format_outcome(metadata: dict[str, Any]) -> tuple[str, bool] | None:
    """Read canonical format metadata, with compatibility for older agents."""
    for status_key, broken_key in (
        ("format_parse_status", "format_broken"),
        ("mage_parse_status", "mage_broken"),
        ("qwen3vl_parse_status", "qwen3vl_broken"),
        ("fara15_parse_status", "fara15_broken"),
    ):
        if status_key in metadata:
            status = str(metadata.get(status_key) or "unknown")
            broken = metadata.get("format_broken")
            if broken is None:
                broken = metadata.get(broken_key, status != "ok")
            if broken is None:
                broken = status != "ok"
            return status, bool(broken)
    return None


def _polar_extra_metrics(
    flat_samples: list[Any],
    rewards: list[float],
    reward_key: str,
) -> dict[str, float]:
    """Compact user-facing Polar metrics for W&B."""
    out: dict[str, float] = {}
    seen: set[str] = set()
    register_to_init_queue_ms: list[float] = []
    init_ms: list[float] = []
    run_ms: list[float] = []
    postrun_ms: list[float] = []
    session_is_placeholder: dict[str, bool] = {}
    session_report: dict[str, dict[str, Any]] = {}
    completed_session_rewards: list[float] = []
    policy_staleness: list[float] = []
    session_status_counts: dict[str, int] = {}
    trainable_sessions: set[str] = set()
    common_format_total = 0
    common_format_broken = 0
    common_format_status_counts: dict[str, int] = {}
    format_total = 0
    format_broken = 0
    format_status_counts: dict[str, int] = {}
    format_response_tokens = 0
    format_broken_masked_tokens = 0
    rollout_logprob_abs_values: list[float] = []
    for sample in flat_samples:
        polar_meta = sample.metadata.get("polar", {})
        if "policy_staleness" in polar_meta:
            policy_staleness.append(float(polar_meta["policy_staleness"]))
        trace_metadata = polar_meta.get("trace_metadata") or {}
        if isinstance(trace_metadata, dict):
            outcome = _trace_format_outcome(trace_metadata)
            if outcome is not None:
                status, broken = outcome
                common_format_total += 1
                common_format_broken += int(broken)
                common_format_status_counts[status] = (
                    common_format_status_counts.get(status, 0) + 1
                )
        # Preserve the historical Qwen-only keys, without mislabelling Mage
        # or Hybrid traces as Qwen. Common keys below cover every agent.
        if isinstance(trace_metadata, dict) and "qwen3vl_parse_status" in trace_metadata:
            format_total += 1
            status = str(trace_metadata.get("qwen3vl_parse_status") or "unknown")
            format_status_counts[status] = format_status_counts.get(status, 0) + 1
            if bool(trace_metadata.get("qwen3vl_broken")):
                format_broken += 1
                format_broken_masked_tokens += int(getattr(sample, "response_length", 0) or 0)
            format_response_tokens += int(getattr(sample, "response_length", 0) or 0)
        rollout_lps = getattr(sample, "rollout_log_probs", None)
        if rollout_lps:
            rollout_logprob_abs_values.extend(abs(float(x)) for x in rollout_lps)
        session_id = polar_meta.get("session_id")
        is_placeholder = bool(polar_meta.get("placeholder"))
        if not session_id:
            continue
        if not is_placeholder and _trainable_token_count(sample) > 0:
            trainable_sessions.add(session_id)
        if session_id not in seen:
            seen.add(session_id)
            session_status = _sample_session_status(sample)
            session_status_counts[session_status] = (
                session_status_counts.get(session_status, 0) + 1
            )
            timing = polar_meta.get("timing") or {}
            if timing:
                register_to_init_queue_ms.append(
                    float(timing.get("register_to_init_queue_ms", 0.0))
                )
                init_ms.append(float(timing.get("init_ms", 0.0)))
                run_ms.append(float(timing.get("run_ms", 0.0)))
                postrun_ms.append(float(timing.get("postrun_ms", 0.0)))
            session_is_placeholder[session_id] = is_placeholder
            evaluation = (polar_meta.get("trajectory_metadata") or {}).get("evaluation") or {}
            report = evaluation.get("report") or {}
            if isinstance(report, dict) and report:
                session_report[session_id] = report
            if _sample_session_status(sample) == "COMPLETED" and not is_placeholder:
                completed_session_rewards.append(
                    _extract_sample_reward(sample, reward_key)
                )

    if init_ms:
        out["polar/session_ms/register_to_init_queue_mean"] = (
            sum(register_to_init_queue_ms) / len(register_to_init_queue_ms)
        )
        out["polar/session_ms/init_mean"] = sum(init_ms) / len(init_ms)
        out["polar/session_ms/run_mean"] = sum(run_ms) / len(run_ms)
        out["polar/session_ms/postrun_mean"] = sum(postrun_ms) / len(postrun_ms)
    if rewards:
        out["polar/reward_mean"] = sum(rewards) / len(rewards)
    if len(rewards) > 1:
        out["polar/reward_std"] = statistics.pstdev(rewards)
    if completed_session_rewards:
        out["polar/reward_mean_completed"] = (
            sum(completed_session_rewards) / len(completed_session_rewards)
        )
    if policy_staleness:
        out["polar/staleness/mean"] = sum(policy_staleness) / len(policy_staleness)
    if format_total:
        out["polar/format/qwen3vl_total"] = float(format_total)
        out["polar/format/qwen3vl_broken"] = float(format_broken)
        out["polar/format/qwen3vl_broken_fraction"] = format_broken / format_total
        for status, count in format_status_counts.items():
            safe_status = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in status)
            out[f"polar/format/qwen3vl_status/{safe_status}"] = float(count)
            out[f"polar/format/qwen3vl_status_fraction/{safe_status}"] = count / format_total
        if format_response_tokens:
            out["polar/format/qwen3vl_broken_masked_token_fraction"] = (
                format_broken_masked_tokens / format_response_tokens
            )
    if common_format_total:
        out["polar/format/trace_count"] = float(common_format_total)
        out["polar/format/broken_count"] = float(common_format_broken)
        out["polar/format/broken_fraction"] = common_format_broken / common_format_total
        for status, count in common_format_status_counts.items():
            safe_status = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in status)
            out[f"polar/format/status/{safe_status}"] = float(count)
            out[f"polar/format/status_fraction/{safe_status}"] = count / common_format_total
    if rollout_logprob_abs_values:
        out["polar/logprob/rollout_abs_mean"] = (
            sum(rollout_logprob_abs_values) / len(rollout_logprob_abs_values)
        )

    total_sessions = len(seen)
    empty_sessions = sum(1 for p in session_is_placeholder.values() if p)
    if total_sessions > 0:
        # Legacy "rollout_success_rate" is capture availability, NOT episode
        # success. Publish explicit terminal-status and trainability rates so
        # an all-ERROR nonempty rollout cannot appear healthy on dashboards.
        out["polar/rollout_success_rate"] = (
            total_sessions - empty_sessions
        ) / total_sessions
        out["polar/session/nonempty_capture_rate"] = out["polar/rollout_success_rate"]
        out["polar/session/count"] = float(total_sessions)
        out["polar/session/completed_rate"] = session_status_counts.get("COMPLETED", 0) / total_sessions
        out["polar/session/error_rate"] = session_status_counts.get("ERROR", 0) / total_sessions
        out["polar/session/timeout_rate"] = session_status_counts.get("TIMEOUT", 0) / total_sessions
        out["polar/session/trainable_rate"] = len(trainable_sessions) / total_sessions
    if session_report:
        graded_sessions = len(session_report)
        resolved = sum(1 for r in session_report.values() if r.get("resolved"))
        out["polar/eval/resolved_rate"] = resolved / graded_sessions
    out.update(outcome_metrics(flat_samples))
    return out


def _is_truncated(sample: Any) -> bool:
    status = getattr(sample, "status", None)
    return getattr(status, "value", status) == "truncated"


def _load_rollout_train_output_type() -> Any:
    try:
        from slime.rollout.base_types import RolloutFnTrainOutput
    except ImportError as exc:
        raise ImportError(
            "Slime is required to run Polar rollouts from a Slime trainer."
        ) from exc
    return RolloutFnTrainOutput


def _load_rollout_eval_output_type() -> Any:
    try:
        from slime.rollout.base_types import RolloutFnEvalOutput
    except ImportError as exc:
        raise ImportError(
            "Slime is required to run Polar evaluation rollouts from a Slime trainer."
        ) from exc
    return RolloutFnEvalOutput


def _load_sample_type() -> Any:
    try:
        from slime.utils.types import Sample
    except ImportError as exc:
        raise ImportError(
            "Slime is required to build Polar evaluation samples from eval datasets."
        ) from exc
    return Sample


atexit.register(stop_global_worker)
