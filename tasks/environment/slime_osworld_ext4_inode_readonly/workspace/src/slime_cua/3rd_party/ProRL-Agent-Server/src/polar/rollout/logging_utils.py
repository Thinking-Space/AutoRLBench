"""Small helpers for rollout/gateway lifecycle logging."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_METADATA_LOG_KEYS = (
    "suite",
    "batch_id",
    "batch_index",
    "domain",
    "example_id",
    "osworld_task_id",
    "num_env",
    "rollout_id",
    "group_id",
    "sample_index",
)


def short_metadata(metadata: Mapping[str, object] | None) -> dict[str, object]:
    """Return a small, log-safe subset of task metadata.

    Task metadata can contain benchmark payloads or other large objects.  Stage
    logs only need stable correlation keys, so keep a whitelist and stringify
    non-scalar values defensively.
    """

    if not metadata:
        return {}

    short: dict[str, object] = {}
    for key in _METADATA_LOG_KEYS:
        if key not in metadata:
            continue
        value = metadata[key]
        if value is None or isinstance(value, (str, int, float, bool)):
            short[key] = value
        else:
            short[key] = shorten_text(value, max_chars=120)
    return short


def shorten_text(value: Any, *, max_chars: int = 240) -> str | None:
    """Render a compact single-line value for logs."""

    if value is None:
        return None
    text = str(value).replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return f"{text[: max(0, max_chars - 3)]}..."
