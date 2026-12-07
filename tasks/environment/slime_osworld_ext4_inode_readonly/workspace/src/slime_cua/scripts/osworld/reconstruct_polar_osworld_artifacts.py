#!/usr/bin/env python3
"""Reconstruct compact OSWorld traj.jsonl files and screenshots from Polar results.

Polar persists the full trajectory payload in ``ses_*.json`` after the gateway
removes its temporary runtime directory.  Each VLM trace keeps the prompt image
history in ``trace.metadata.images``; the last image is the current observation.
This utility writes one current screenshot per trace and a trace-aligned JSONL
without duplicating base64 image data.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser.parse_args()


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


def response_text(trace: dict[str, Any]) -> str:
    return "\n".join(
        message_text(message)
        for message in trace.get("response_messages") or []
        if isinstance(message, dict)
    ).strip()


def parse_tool_calls(response: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(response):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            calls.append(value)
    return calls


def current_image(trace: dict[str, Any]) -> tuple[bytes | None, str | None]:
    metadata = trace.get("metadata") or {}
    images = metadata.get("images") or []
    if not images or not isinstance(images[-1], str):
        return None, None
    raw = base64.b64decode(images[-1], validate=True)
    fmt = str(metadata.get("image_data_format") or "").lower()
    if "jpeg" in fmt or raw.startswith(b"\xff\xd8\xff"):
        return raw, "jpg"
    if "png" in fmt or raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return raw, "png"
    return raw, "bin"


def end_reason(document: dict[str, Any], traces: list[dict[str, Any]]) -> str | None:
    error = str(document.get("error") or "")
    match = re.search(r"end_reason=([^\s]+)", error)
    if match:
        return match.group(1)
    if traces:
        calls = parse_tool_calls(response_text(traces[-1]))
        if any(
            isinstance(call.get("arguments"), dict)
            and call["arguments"].get("action") == "terminate"
            for call in calls
        ):
            return "model_done"
    if len(traces) >= 50:
        return "max_steps"
    return None


def reconstruct(source: Path, output_root: Path) -> dict[str, Any]:
    document = json.loads(source.read_text(encoding="utf-8"))
    metadata = document.get("metadata") or {}
    domain = str(metadata.get("domain") or "unknown")
    example_id = str(metadata.get("example_id") or metadata.get("osworld_task_id") or source.stem)
    session_id = str(document.get("session_id") or source.stem.removeprefix("ses_"))
    task_id = str(document.get("task_id") or "")
    all_traces = list((document.get("trajectory") or {}).get("traces") or [])
    # The gateway emits one trace per completion, so a step the runtime resampled
    # after a rejected generation contributes extra traces. Drop them here:
    # step indices, ``trace_count`` and the >=50 max_steps heuristic below all
    # mean "environment steps", not "generations".
    traces = [
        trace
        for trace in all_traces
        if not (trace.get("metadata") or {}).get("format_error_discarded")
        and not (trace.get("metadata") or {}).get("empty_action_discarded")  # legacy input
    ]
    discarded_trace_count = len(all_traces) - len(traces)
    output = output_root / domain / example_id
    screenshots = output / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    image_manifest: list[dict[str, Any]] = []
    for index, trace in enumerate(traces):
        response = response_text(trace)
        image, extension = current_image(trace)
        screenshot_file = None
        if image is not None and extension is not None:
            screenshot_file = f"screenshots/step_{index:03d}.{extension}"
            image_path = output / screenshot_file
            image_path.write_bytes(image)
            image_manifest.append(
                {
                    "trace_index": index,
                    "file": screenshot_file,
                    "bytes": len(image),
                    "sha256": hashlib.sha256(image).hexdigest(),
                }
            )
        trace_metadata = trace.get("metadata") or {}
        rows.append(
            {
                "step_num": index + 1,
                "trace_index": index,
                "response": response,
                "tool_calls": parse_tool_calls(response),
                "screenshot_file": screenshot_file,
                "finish_reason": trace.get("finish_reason"),
                "reward": trace.get("reward"),
                "format_parse_status": trace_metadata.get("format_parse_status"),
                "format_action_count": trace_metadata.get("format_action_count"),
                "completion_id": trace_metadata.get("completion_id"),
            }
        )

    with (output / "traj.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = {
        "schema": "polar_osworld_trace_reconstruction_v1",
        "source_session_json": str(source),
        "session_id": session_id,
        "task_id": task_id,
        "domain": domain,
        "example_id": example_id,
        "status": document.get("status"),
        "error": document.get("error"),
        "end_reason": end_reason(document, traces),
        "osworld_score": (((document.get("trajectory") or {}).get("metadata") or {}).get("evaluation") or {}).get("osworld_score"),
        "trace_count": len(traces),
        "format_error_discarded_traces": discarded_trace_count,
        "screenshot_count": len(image_manifest),
        "screenshots": image_manifest,
        "note": (
            "Reconstructed from the Azure-downloaded Polar session result. "
            "The gateway deletes its temporary runtime artifacts after callback; "
            "screenshots are the exact JPEG/PNG observations persisted in each VLM trace."
        ),
    }
    (output / "reconstruction.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    args = parse_args()
    sources = sorted(args.input_root.rglob("ses_*.json"))
    if not sources:
        raise SystemExit(f"no ses_*.json found under {args.input_root}")
    summaries = [reconstruct(source, args.output_root) for source in sources]
    task_keys = [(item["domain"], item["example_id"]) for item in summaries]
    if len(task_keys) != len(set(task_keys)):
        raise SystemExit("duplicate domain/example_id in reconstructed sessions")
    manifest = {
        "schema": "polar_osworld_artifact_reconstruction_manifest_v1",
        "source_root": str(args.input_root),
        "output_root": str(args.output_root),
        "tasks": len(summaries),
        "traces": sum(item["trace_count"] for item in summaries),
        "screenshots": sum(item["screenshot_count"] for item in summaries),
        "results": summaries,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in ("tasks", "traces", "screenshots")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
