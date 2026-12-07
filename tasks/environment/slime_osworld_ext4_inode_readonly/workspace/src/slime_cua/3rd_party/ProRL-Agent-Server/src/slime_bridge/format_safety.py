"""Opt-in pre-handoff episode quality counters and bounded text-only evidence."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from slime_bridge.outcome import OutcomeContractError


def episode_format_stop_batch_count(config: Any) -> int:
    count = getattr(config, "episode_format_stop_consecutive_batches", 1)
    if type(count) is not int or count < 1:
        raise OutcomeContractError("episode format consecutive batch count must be a positive integer")
    if count > 1 and getattr(config, "episode_format_stop_threshold", None) is None:
        raise OutcomeContractError("consecutive episode format gate requires a stop threshold")
    return count


class EpisodeFormatStreak:
    """One ordered training stream; duplicates never advance the streak.

    Each new experiment starts at zero. A live stream cannot silently skip a
    batch, change its rule, or retry an id with different counters.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_id: int | None = None
        self._last_counts: tuple[int, int] | None = None
        self._rule: tuple[float, int] | None = None
        self._streak = 0

    def observe(self, config: Any, metrics: dict[str, Any], rollout_id: int) -> dict[str, Any]:
        required = episode_format_stop_batch_count(config)
        quality = episode_format_quality(config, metrics)
        if quality is None or getattr(config, "episode_format_stop_threshold", None) is None:
            raise OutcomeContractError("streak observer requires an enabled episode format gate")
        if type(rollout_id) is not int or rollout_id < 0:
            raise OutcomeContractError("invalid episode format streak rollout id")
        rule = (float(config.episode_format_stop_threshold), required)
        counts = (quality["count"], quality["broken"])
        with self._lock:
            if self._rule is not None and self._rule != rule:
                raise OutcomeContractError("episode format streak rule changed during a stream")
            if rollout_id == self._last_id:
                if counts != self._last_counts:
                    raise OutcomeContractError("duplicate episode format batch has different counters")
            else:
                if self._last_id is not None and rollout_id != self._last_id + 1:
                    raise OutcomeContractError("episode format streak batches are not consecutive")
                self._streak = self._streak + 1 if quality["stop"] else 0
                self._last_id, self._last_counts, self._rule = rollout_id, counts, rule
            return {**quality, "over_stop_threshold": quality["stop"],
                    "stop": self._streak >= required, "consecutive_over_threshold": self._streak,
                    "required_consecutive_batches": required, "rollout_id": rollout_id}


def episode_format_quality(config: Any, metrics: dict[str, Any]) -> dict[str, Any] | None:
    warn = getattr(config, "episode_format_warn_threshold", None)
    stop = getattr(config, "episode_format_stop_threshold", None)
    if warn is None and stop is None:
        return None
    for threshold in (warn, stop):
        if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise OutcomeContractError("invalid episode format threshold")
    n = metrics.get("polar/outcome/episode_count")
    b = metrics.get("polar/outcome/model_format_failure/episodes", 0)
    if any(type(v) not in (int, float) or not math.isfinite(v) or int(v) != v for v in (n, b)) or not 0 <= b <= n or n <= 0:
        raise OutcomeContractError("episode quality gate missing valid episode counters")
    ratio = b / n
    return {"count": int(n), "broken": int(b), "fraction": ratio,
            "warning": warn is not None and ratio > warn,
            "stop": stop is not None and ratio > stop}


DIAGNOSTIC_ROOT = Path("/workspace/diagnostics")


def dump_format_examples(args: Any, samples: list[Any], rollout_id: int) -> None:
    """At most16 bad turns +4 ordinary controls; deterministic, not representative.

    Response text/IDs are bounded prefixes of existing Sample fields, never
    decoded/re-tokenized or extracted from screenshots. Truncation is explicit.
    """
    directory = getattr(args, "polar_format_diagnostic_dir", None)
    if not directory:
        return
    root = Path(directory).resolve()
    if not root.is_relative_to(DIAGNOSTIC_ROOT):
        raise ValueError("format diagnostic path must stay under /workspace/diagnostics")
    if type(rollout_id) is not int or rollout_id < 0:
        raise ValueError("invalid diagnostic rollout id")
    selected, seen = [], set()
    used = {True: 0, False: 0}
    for sample in samples:
        polar = (getattr(sample, "metadata", None) or {}).get("polar", {})
        tm = polar.get("trace_metadata") or {}
        status = tm.get("format_parse_status")
        if status is None or polar.get("placeholder"):
            continue
        bad = tm.get("format_broken") is True
        sid = polar.get("session_id") or getattr(sample, "session_id", None)
        key = (sid, bad)
        if key in seen or used[bad] >= (16 if bad else 4):
            continue
        text = getattr(sample, "response", "")
        if not isinstance(text, str):
            continue
        length = int(getattr(sample, "response_length", 0))
        tokens = getattr(sample, "tokens", [])
        if length <= 0 or length > len(tokens):
            continue
        # Slice directly; never copy a full prompt or a full long response.
        start = len(tokens) - length
        ids = [int(v) for v in tokens[start:start + min(length, 2048)]]
        mask = getattr(sample, "loss_mask", None) or []
        selected.append({
            "session_id": sid, "task_id": polar.get("task_id"), "node_id": polar.get("node_id"),
            "group_index": getattr(sample, "group_index", None), "sample_index": getattr(sample, "index", None),
            "trace_index": polar.get("trace_index"), "format_parse_status": status, "format_broken": bad,
            "response_text_prefix": text[:16384], "response_char_count": len(text), "text_truncated": len(text) > 16384,
            "response_token_ids_prefix": ids, "response_token_count": length, "tokens_truncated": length > 2048,
            "response_source": "existing Sample.response (not raw HTTP body)",
            "finish_reason": polar.get("finish_reason"),
            "native_finish_reason": (tm.get("sglang_meta_info") or {}).get("finish_reason"),
            "behavior_weight_version": polar.get("behavior_weight_version"),
            "admission_policy_version": polar.get("policy_version"),
            "rollout_step": polar.get("rollout_step"),
            "trainable_tokens_before_reward_postprocess": sum(mask),
            "outcome": polar.get("outcome"),
        })
        seen.add(key)
        used[bad] += 1
    payload = {"schema_version": 1, "rollout_id": rollout_id,
               "selection": "first at most16 bad turns/4 controls, one per session per class; not representative",
               "examples": selected, "counts": {"bad": used[True], "control": used[False]}}
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    if len(raw.encode()) > 4 * 1024**2:
        raise ValueError("bounded diagnostic unexpectedly exceeds4MiB")
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"batch_{rollout_id:07d}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as f:
            temporary = Path(f.name)
            f.write(raw)
        # Exclusive publication preserves an earlier diagnostic on retries.
        os.link(temporary, final)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
