"""Bounded JSONL diagnostics for long-running RL jobs.

The tensor debug dumps are intentionally useful but can be several GiB per
rollout for multimodal agent trajectories.  This module provides a much
smaller, best-effort event sink for scalar summaries.  A diagnostic write must
never make training fail.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)
_ENV_NAME = "SLIME_CUA_LIGHT_DEBUG_JSONL"
_warned = False


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def append_lightweight_debug(record: dict[str, Any]) -> None:
    """Append one bounded JSON object when ``SLIME_CUA_LIGHT_DEBUG_JSONL`` is set.

    ``O_APPEND`` plus one ``os.write`` keeps records from colocated Ray workers
    from interleaving.  Callers should only pass scalar/short-list summaries;
    the size guard prevents an accidental tensor or prompt from recreating the
    large-dump problem in JSON form.
    """

    path_value = os.environ.get(_ENV_NAME, "").strip()
    if not path_value:
        return

    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pid": os.getpid(),
        **record,
    }
    try:
        line = json.dumps(
            _json_safe(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ) + "\n"
        encoded = line.encode("utf-8")
        if len(encoded) > 256 * 1024:
            raise ValueError(f"lightweight debug record is unexpectedly large: {len(encoded)} bytes")
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, encoded)
        finally:
            os.close(fd)
    except Exception as exc:  # pragma: no cover - diagnostics must be fail-open
        global _warned
        if not _warned:
            logger.warning("Could not append lightweight debug JSONL: %s", exc)
            _warned = True


def _polar_metadata_value(polar: dict[str, Any], key: str) -> Any:
    """Read task identity from current and older Polar metadata nesting."""

    queue = [
        polar.get("result_metadata"),
        polar.get("trace_metadata"),
        polar.get("trajectory_metadata"),
    ]
    seen: set[int] = set()
    while queue:
        source = queue.pop(0)
        if not isinstance(source, dict) or id(source) in seen:
            continue
        seen.add(id(source))
        if source.get(key) is not None:
            return source[key]
        # Polar versions have used both names; accept either without copying
        # the potentially large trace metadata into the lightweight record.
        queue.extend((source.get("metadata"), source.get("task_metadata")))
    return None


def build_rollout_group_records(
    samples: list[Any], args: Any, rollout_id: int
) -> list[dict[str, Any]]:
    """Build task/group/episode summaries without retaining prompts or tensors."""

    groups: dict[tuple[Any, Any], dict[str, Any]] = {}
    for sample in samples:
        metadata = getattr(sample, "metadata", None) or {}
        polar = metadata.get("polar")
        if not isinstance(polar, dict) or not polar:
            continue
        task_id = polar.get("task_id")
        scheduler_group_id = polar.get("group_id", getattr(sample, "group_index", None))
        key = (scheduler_group_id, task_id)
        group = groups.setdefault(
            key,
            {
                "record_type": "rollout_group",
                "component": "slime_rollout_manager",
                "rollout_id": rollout_id,
                "rollout_step": polar.get("rollout_step"),
                "policy_version": polar.get("policy_version"),
                "group_id": scheduler_group_id,
                "prompt_group_index": getattr(sample, "group_index", None),
                "task_id": task_id,
                "domain": _polar_metadata_value(polar, "domain"),
                "example_id": _polar_metadata_value(polar, "example_id"),
                "osworld_task_id": _polar_metadata_value(polar, "osworld_task_id"),
                "episodes": {},
                "bridge_timing_ms": polar.get("bridge_timing_ms") or {},
            },
        )
        session_id = polar.get("session_id") or getattr(sample, "session_id", None)
        if not session_id:
            continue
        trajectory_metadata = polar.get("trajectory_metadata") or {}
        trace_count = trajectory_metadata.get("trace_count")
        episode = group["episodes"].setdefault(
            session_id,
            {
                "episode_id": session_id,
                "status": polar.get("session_status"),
                "node_id": polar.get("node_id"),
                "reward": float(sample.get_reward_value(args)),
                "trace_count": int(trace_count) if trace_count is not None else 0,
                "observed_trace_indices": set(),
                "session_timing_ms": polar.get("timing") or {},
            },
        )
        trace_index = polar.get("trace_index")
        if polar.get("outcome") is not None:
            episode["outcome"] = dict(polar["outcome"])
        if isinstance(trace_index, int) and trace_index >= 0:
            episode["observed_trace_indices"].add(trace_index)

    records = []
    for group in groups.values():
        episodes = []
        rewards = []
        for episode in group.pop("episodes").values():
            observed = sorted(episode.pop("observed_trace_indices"))
            if not episode["trace_count"]:
                episode["trace_count"] = len(observed)
            episode["observed_trace_count"] = len(observed)
            rewards.append(episode["reward"])
            episodes.append(episode)
        group["episodes"] = episodes
        group["episode_count"] = len(episodes)
        group["trace_count"] = sum(item["trace_count"] for item in episodes)
        group["reward_values"] = rewards
        group["reward_mean"] = sum(rewards) / len(rewards) if rewards else None
        records.append(group)
    return records
