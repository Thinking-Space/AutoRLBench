"""Helpers for converting completion records into trajectory traces."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from polar.trajectory.models import CompletionRecord, Trace

# Trace payloads travel over HTTP as JSON; VLM screenshots are already stored
# once as raw base64 in ``metadata["images"]``, so keeping another copy inside
# every ``prompt_messages`` entry inflates payloads several-fold. Replace image
# URLs with a short placeholder while preserving message structure so parsers
# that iterate content parts still see the ``image_url`` block.
_IMAGE_PLACEHOLDER = "<image bytes elided; see trace.metadata['images']>"

# This pinned OV2/Qwen3-VL serving path emits the assistant/thinking header as
# forced (non-sampled) output ids, while ``output_token_logprobs`` starts at the
# first sampled token.  Accept only the exact, audited header; arbitrary prefix
# stripping would silently re-align corrupted behavior logprobs.
_OV2_QWEN3VL_FORCED_OUTPUT_PREFIX = (151644, 77091, 198, 151667, 198)


def align_sglang_sampled_token_ids(
    output_ids: list[int], sampled_logprob_ids: list[int]
) -> list[int]:
    """Return sampled ids after strict SGLang output/logprob alignment.

    Exact equality is the normal case.  The sole allowed unequal shape is the
    audited OV2 forced assistant/thinking prefix followed by a suffix exactly
    equal to every sampled-logprob token id.
    """
    output = [int(value) for value in output_ids]
    sampled = [int(value) for value in sampled_logprob_ids]
    if output and not sampled:
        raise ValueError(
            "SGLang output_ids are non-empty but sampled-logprob token ids are empty"
        )
    if output == sampled:
        return sampled
    prefix = list(_OV2_QWEN3VL_FORCED_OUTPUT_PREFIX)
    if len(output) == len(prefix) + len(sampled):
        if output[: len(prefix)] == prefix and output[len(prefix) :] == sampled:
            return sampled
    raise ValueError(
        "SGLang output_ids differ: response token ids differ from sampled-logprob "
        "token ids outside the "
        "audited OV2 forced assistant/thinking prefix: "
        f"output_ids={output[:16]} logprob_ids={sampled[:16]}"
    )


def _extract_response_ids(response: dict[str, Any], choice: dict[str, Any]) -> list[int]:
    token_ids = choice.get("token_ids", response.get("token_ids"))
    logprobs = choice.get("logprobs")
    logprob_token_ids: list[int] = []
    if isinstance(logprobs, dict):
        content = logprobs.get("content")
        if isinstance(content, list):
            for position, item in enumerate(content):
                if not isinstance(item, dict) or item.get("token_id") is None:
                    raise ValueError(
                        "missing sampled-logprob token id at response position "
                        f"{position}"
                    )
                logprob_token_ids.append(int(item["token_id"]))
    if isinstance(token_ids, list) and token_ids:
        if logprob_token_ids:
            return align_sglang_sampled_token_ids(token_ids, logprob_token_ids)
        return list(token_ids)

    if logprob_token_ids:
        return logprob_token_ids
    return []


def _extract_response_logprobs(choice: dict[str, Any]) -> list[float] | None:
    """Sampled-token logprob per position, aligned 1:1 with response_ids.

    The token id is intentionally dropped -- it is already in ``response_ids``
    at the same index; only the float is needed for training.
    """
    logprobs = choice.get("logprobs")
    if isinstance(logprobs, dict):
        content = logprobs.get("content")
        if isinstance(content, list):
            values: list[float] = []
            for position, item in enumerate(content):
                if not isinstance(item, dict) or item.get("logprob") is None:
                    raise ValueError(
                        "missing sampled-token logprob at response position "
                        f"{position}"
                    )
                value = float(item["logprob"])
                if not math.isfinite(value):
                    raise ValueError(
                        "non-finite sampled-token logprob at response position "
                        f"{position}: {value}"
                    )
                values.append(value)
            return values
    return None


def _strip_image_payload(content_part: dict[str, Any]) -> None:
    """Replace inline base64 image URLs with a placeholder, in place."""
    if content_part.get("type") != "image_url":
        return
    image_url = content_part.get("image_url")
    if isinstance(image_url, dict):
        url = image_url.get("url")
        if isinstance(url, str) and url.startswith("data:"):
            image_url["url"] = _IMAGE_PLACEHOLDER
    elif isinstance(image_url, str) and image_url.startswith("data:"):
        content_part["image_url"] = _IMAGE_PLACEHOLDER


def strip_image_data_urls(messages: list[Any]) -> list[dict[str, Any]]:
    """Deep-copy a message list and elide any base64 image_url data URIs.

    Public helper reused by trajectory builders that also mirror the message
    list into their own ``metadata`` fields (e.g. VLM builders) so both copies
    share a single image storage location in ``metadata["images"]``.
    """
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        copied = deepcopy(message)
        content = copied.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    _strip_image_payload(part)
        cleaned.append(copied)
    return cleaned


def _extract_prompt_messages(request: dict[str, Any]) -> list[dict[str, Any]]:
    messages = request.get("messages")
    if not isinstance(messages, list):
        return []
    return strip_image_data_urls(messages)


def _extract_tools(request: dict[str, Any]) -> list[dict[str, Any]] | None:
    tools = request.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    extracted = [deepcopy(tool) for tool in tools if isinstance(tool, dict)]
    return extracted or None


def build_trace_from_completion(completion: CompletionRecord) -> Trace:
    """Normalize one stored completion record into a trajectory trace."""

    request = completion.request if isinstance(completion.request, dict) else {}
    response = completion.response if isinstance(completion.response, dict) else {}
    choices = response.get("choices")
    first_choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else {}
    )
    meta_info = response.get("meta_info") if isinstance(response.get("meta_info"), dict) else {}
    prompt_ids = (
        first_choice.get("input_token_ids")
        or response.get("prompt_token_ids")
        or meta_info.get("input_token_ids")
    )
    response_message = first_choice.get("message")
    finish_reason = first_choice.get("finish_reason")

    response_ids = _extract_response_ids(response, first_choice)

    return Trace(
        prompt_ids=list(prompt_ids) if isinstance(prompt_ids, list) else [],
        response_ids=response_ids,
        loss_mask=[1] * len(response_ids),
        prompt_messages=_extract_prompt_messages(request),
        response_messages=[deepcopy(response_message)] if isinstance(response_message, dict) else [],
        tools=_extract_tools(request),
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        response_logprobs=_extract_response_logprobs(first_choice),
        metadata=deepcopy(completion.metadata),
    )
