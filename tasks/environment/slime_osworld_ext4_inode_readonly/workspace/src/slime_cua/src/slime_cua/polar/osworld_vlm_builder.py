"""OSWorld/Qwen3-VL trajectory builder.

The Qwen3-VL GUI agent emits one native SGLang ``/generate`` request per GUI
turn.  This builder keeps those turns as separate trainable traces, while
carrying multimodal prompt data and zeroing the loss mask for responses that the
golden parser could not turn into an executable GUI action.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

from polar.trajectory.builder.base import BaseTrajectoryBuilder
from polar.trajectory.builder.record_utils import build_trace_from_completion, strip_image_data_urls
from polar.trajectory.models import CompletionRecord, CompletionSession, Trace, Trajectory


class OSWorldVLMBuilder(BaseTrajectoryBuilder):
    """Per-turn VLM traces with parser-aware loss masks.

    A malformed model response is still preserved for observability, but all of
    its response-token loss positions are masked out.  That makes parser status
    a forward/metadata signal first, not a hidden rollout failure.
    """

    def __init__(self, *, drop_empty_traces: bool = False) -> None:
        self.drop_empty_traces = bool(drop_empty_traces)

    async def build(self, session: CompletionSession) -> Trajectory:
        if not session.completions:
            return Trajectory(
                status="ERROR",
                metadata={
                    "builder": "osworld_vlm",
                    "session_id": session.session_id,
                    "task_metadata": dict(session.metadata),
                    "record_count": 0,
                    "raw_completion_count": 0,
                    **_top_level_scheduler_metadata(session.metadata),
                },
                traces=[],
                error="no completions",
            )

        traces: list[Trace] = []
        status_counts: Counter[str] = Counter()
        broken_count = 0
        image_count = 0
        masked_token_count = 0
        response_token_count = 0

        for completion in session.completions:
            trace = _build_osworld_trace(completion)
            # Save the exact native generation mask BEFORE parser masking.
            # A later terminal-outcome policy can learn from verified model
            # failures without unmasking prompt/fixed-prefix token positions.
            # Overwrite any inbound value: only the builder owns provenance.
            trace.metadata["generation_mask_contract"] = 1
            trace.metadata["generation_loss_mask"] = list(trace.loss_mask)
            status = str(
                trace.metadata.get("format_parse_status")
                or trace.metadata.get("qwen3vl_parse_status")
                or trace.metadata.get("mage_parse_status")
                or "unknown"
            )
            status_counts[status] += 1
            response_token_count += len(trace.response_ids)
            images = trace.metadata.get("images")
            if isinstance(images, list):
                image_count += len(images)

            has_broken_flag = any(
                key in trace.metadata
                for key in (
                    "format_broken",
                    "qwen3vl_broken",
                    "mage_broken",
                )
            )
            broken = bool(
                trace.metadata.get(
                    "format_broken",
                    trace.metadata.get(
                        "qwen3vl_broken",
                        trace.metadata.get("mage_broken", status == "unknown"),
                    ),
                )
            )
            if not has_broken_flag or status == "unknown":
                broken = True
                trace.metadata["format_parse_status"] = status
                trace.metadata["format_broken"] = True
                trace.metadata["format_broken_reason"] = "missing_parser_metadata"
            if broken:
                broken_count += 1
                masked_token_count += len(trace.loss_mask)
                trace.loss_mask = [0] * len(trace.response_ids)
                if trace.response_logprobs is not None:
                    trace.response_logprobs = [float(x) for x in trace.response_logprobs]
            if self.drop_empty_traces and not trace.response_ids:
                continue
            traces.append(trace)

        return Trajectory(
            status="COMPLETED" if traces else "ERROR",
            metadata={
                "builder": "osworld_vlm",
                "session_id": session.session_id,
                "task_id": session.task_id,
                "api_type": session.api_type,
                "model_requested": session.model_requested,
                "model_used": session.model_used,
                "record_count": len(session.completions),
                "raw_completion_count": len(session.completions),
                "trace_count": len(traces),
                "task_metadata": dict(session.metadata),
                "format_parse_status_counts": dict(status_counts),
                "format_broken_count": broken_count,
                "format_broken_fraction": broken_count / len(session.completions),
                "qwen3vl_parse_status_counts": dict(status_counts),
                "qwen3vl_broken_count": broken_count,
                "qwen3vl_broken_fraction": broken_count / len(session.completions),
                "qwen3vl_image_count": image_count,
                "qwen3vl_response_token_count": response_token_count,
                "qwen3vl_broken_masked_token_count": masked_token_count,
                **_top_level_scheduler_metadata(session.metadata),
            },
            traces=traces,
            error=None if traces else "no usable traces",
        )


def _build_osworld_trace(completion: CompletionRecord) -> Trace:
    trace = build_trace_from_completion(completion)
    original_request = completion.original_request if isinstance(completion.original_request, dict) else {}
    request = completion.request if isinstance(completion.request, dict) else {}
    response = completion.response if isinstance(completion.response, dict) else {}

    metadata = deepcopy(trace.metadata)
    metadata.setdefault("api_type", "sglang_generate")
    metadata["completion_id"] = completion.completion_id
    metadata["prompt_text"] = original_request.get("text") or request.get("text") or ""
    metadata["sampling_params"] = deepcopy(
        original_request.get("sampling_params") or request.get("sampling_params") or {}
    )
    # The raw image bytes are stored once under ``metadata["images"]``; keep the
    # message structure for dashboards but elide the base64 data URIs so payloads
    # don't ship the same screenshots three times.
    messages_source = original_request.get("messages") or request.get("messages") or []
    metadata["messages"] = strip_image_data_urls(messages_source) if isinstance(messages_source, list) else []
    metadata["images"] = _image_data_list(original_request)
    meta_info = response.get("meta_info") if isinstance(response.get("meta_info"), dict) else {}
    metadata["sglang_meta_info"] = deepcopy(meta_info)

    trace.metadata = metadata
    # Keep the full OpenAI-style messages for dashboard/human debugging.
    if not trace.prompt_messages and isinstance(metadata["messages"], list):
        trace.prompt_messages = deepcopy(metadata["messages"])
    return trace


def _image_data_list(original_request: dict[str, Any]) -> list[str]:
    image_data = original_request.get("image_data")
    if not isinstance(image_data, list):
        return []
    return [str(item) for item in image_data if isinstance(item, str) and item]


def _top_level_scheduler_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = {"group_id", "policy_version", "rollout_step"}
    return {key: metadata[key] for key in keys if key in metadata}
