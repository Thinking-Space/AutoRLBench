"""Additive, fail-open transport telemetry for episode-v2 groups.

One ``polar_episode_transport_timing`` record per collected group, appended via
``slime.observability.lightweight_debug`` (a no-op unless
``SLIME_CUA_LIGHT_DEBUG_JSONL`` is set). Building or writing the record never
raises into training and never mutates results or samples. Every value comes
from data the bridge already holds; no extra HTTP request is made.
"""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

EPISODE_TRANSPORT_RECORD_TYPE = "polar_episode_transport_timing"
EPISODE_TRANSPORT_SCHEMA_VERSION = 1
# Duration PROXIES for tool timeouts: the runtime does not flag them per turn.
# A Bash call is killed at 180 s; a GUI action at 30 s (a multi-action GUI turn
# can legitimately exceed 30 s, so that count is an upper bound).
BASH_TIMEOUT_PROXY_MS = 178_000.0
GUI_TIMEOUT_PROXY_MS = 29_500.0
_warned = False


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _ms_between(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return round(max(0.0, end - start) * 1000.0, 3)


def turn_timing_aggregates(result: Any) -> dict[str, Any]:
    """Sum per-turn timing already attached to trace metadata by the runtime."""

    traces = list(getattr(getattr(result, "trajectory", None), "traces", None) or [])
    sums = {
        "generate_http_roundtrip_ms_sum": 0.0,
        "generate_client_total_ms_sum": 0.0,
        "prediction_total_ms_sum": 0.0,
        "action_execution_ms_sum": 0.0,
        "observation_ms_sum": 0.0,
        "step_total_ms_sum": 0.0,
    }
    turns_with_generate_timing = 0
    turns_with_step_timing = 0
    prediction_attempts = 0
    action_max = 0.0
    bash_proxy = 0
    gui_proxy = 0
    for trace in traces:
        metadata = getattr(trace, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        generate = metadata.get("generate_timing_ms")
        if isinstance(generate, dict):
            turns_with_generate_timing += 1
            for key, target in (("generate_http_roundtrip", "generate_http_roundtrip_ms_sum"),
                                ("client_total", "generate_client_total_ms_sum")):
                value = _finite(generate.get(key))
                if value is not None:
                    sums[target] += value
        step = metadata.get("runtime_step_timing_ms")
        if isinstance(step, dict):
            turns_with_step_timing += 1
            for key, target in (("prediction_total", "prediction_total_ms_sum"),
                                ("action_execution", "action_execution_ms_sum"),
                                ("observation_and_screenshot", "observation_ms_sum"),
                                ("step_total", "step_total_ms_sum")):
                value = _finite(step.get(key))
                if value is not None:
                    sums[target] += value
            attempts = step.get("prediction_attempts")
            if isinstance(attempts, list):
                prediction_attempts += len(attempts)
            action = _finite(step.get("action_execution"))
            if action is not None:
                action_max = max(action_max, action)
                bash_proxy += action >= BASH_TIMEOUT_PROXY_MS
                gui_proxy += action >= GUI_TIMEOUT_PROXY_MS
    return {
        "turns": len(traces),
        "turns_with_generate_timing": turns_with_generate_timing,
        "turns_with_step_timing": turns_with_step_timing,
        **{key: round(value, 3) for key, value in sums.items()},
        "prediction_attempts": prediction_attempts,
        "action_execution_ms_max": round(action_max, 3),
        "action_ge_178s_turns": bash_proxy,
        "action_ge_29_5s_turns": gui_proxy,
    }


def build_episode_transport_record(
    *,
    collected: Any,
    group_id: Any,
    target_rollout_id: Any,
    submitted_rollout_id: Any,
    policy_version: Any,
    retry_count: Any,
    fetch_order: str,
    fetch_slots: Any,
    conversion_slots: Any,
    attempt_started_at: float | None,
    group_converted_at: float | None,
) -> dict[str, Any]:
    task_result = collected.task_result
    episodes = []
    for index, (result, timing) in enumerate(
        zip(task_result.results, collected.episode_timings)
    ):
        trajectory = getattr(result, "trajectory", None)
        trajectory_metadata = getattr(trajectory, "metadata", None) or {}
        session_timing = getattr(result, "timing", None)
        episodes.append({
            "index": index,
            "session_id": result.session_id,
            "status": str(result.status),
            "node_id": result.node_id,
            "end_reason": trajectory_metadata.get("end_reason"),
            "timeout_source": trajectory_metadata.get("timeout_source"),
            "session_timing_ms": (
                session_timing.model_dump(mode="python") if session_timing is not None else None
            ),
            "ready_ms": round(timing.ready_ms, 3),
            "fetch_ms": round(timing.fetch_ms, 3),
            "decode_ms": round(timing.decode_ms, 3),
            "convert_ms": round(timing.callback_ms, 3),
            "wire_bytes": timing.wire_bytes,
            "payload_bytes": timing.payload_bytes,
            "ready_at": timing.ready_at,
            "fetch_started_at": timing.fetch_started_at,
            "fetch_finished_at": timing.fetch_finished_at,
            "decode_finished_at": timing.decode_finished_at,
            "convert_started_at": timing.convert_started_at,
            "convert_finished_at": timing.convert_finished_at,
            "fetch_wait_ms": _ms_between(timing.ready_at, timing.fetch_started_at),
            "convert_wait_ms": _ms_between(timing.decode_finished_at, timing.convert_started_at),
            **turn_timing_aggregates(result),
        })
    ready = [item["ready_at"] for item in episodes if item["ready_at"] is not None]
    converted = [
        item["convert_finished_at"] for item in episodes if item["convert_finished_at"] is not None
    ]
    return {
        "record_type": EPISODE_TRANSPORT_RECORD_TYPE,
        "schema_version": EPISODE_TRANSPORT_SCHEMA_VERSION,
        "component": "polar_rollout_bridge",
        "task_id": task_result.task_id,
        "task_status": task_result.status,
        "group_id": group_id,
        "target_rollout_id": target_rollout_id,
        "submitted_rollout_id": submitted_rollout_id,
        "policy_version": policy_version,
        "retry_count": retry_count,
        "fetch_order": fetch_order,
        "fetch_slots": fetch_slots,
        "conversion_slots": conversion_slots,
        "attempt_started_at": attempt_started_at,
        "submit_started_at": collected.submit_started_at,
        "submit_finished_at": collected.submit_finished_at,
        "collection_finished_at": collected.finished_at,
        "group_converted_at": group_converted_at,
        "first_ready_at": min(ready, default=None),
        "last_ready_at": max(ready, default=None),
        "last_convert_finished_at": max(converted, default=None),
        "submit_ms": round(collected.submit_ms, 3),
        "poll_http_ms": round(collected.poll_ms, 3),
        "polls": collected.polls,
        "total_ms": round(collected.total_ms, 3),
        "episode_count": len(episodes),
        "episodes": episodes,
    }


def emit_episode_transport_record(**kwargs: Any) -> bool:
    """Build and append the record; return False (never raise) on any failure."""

    global _warned
    try:
        from slime.observability.lightweight_debug import append_lightweight_debug

        append_lightweight_debug(build_episode_transport_record(**kwargs))
        return True
    except Exception as exc:
        if not _warned:
            logger.warning(
                "Polar episode transport telemetry failed (training unaffected; "
                "further errors logged at DEBUG): %s", exc,
            )
            _warned = True
        else:
            logger.debug("Polar episode transport telemetry error", exc_info=True)
        return False
