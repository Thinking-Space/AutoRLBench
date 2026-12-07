"""Qwen3-VL HF-processor -> SGLang ``/generate`` client for Polar rollouts.

This module intentionally lives outside OSWorld's golden
``mm_agents.qwen3vl_agent.Qwen3VLAgent``.  The runtime monkey-patches one agent
instance to call this client, while keeping the upstream prompt construction and
parser/action logic unchanged.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Callable

import requests
from PIL import Image
from transformers import AutoProcessor

from polar.trajectory.builder.record_utils import align_sglang_sampled_token_ids

logger = logging.getLogger(__name__)

_DATA_URI_RE = re.compile(r"^data:(?P<mime>[^;,]+)?(?:;[^,]*)?;base64,(?P<data>.*)$", re.DOTALL)
_PROCESSOR_PROMPT_KEYS = {"input_ids", "attention_mask"}
_MIN_TIMEOUT_MARGIN_SECONDS = 0.5
_PROCESSOR_LOAD_LOCK = threading.RLock()
_PROCESSOR_CACHE: dict[str, Any] = {}


def _ns_to_ms(value: int) -> float:
    """Convert a monotonic nanosecond duration to a stable JSON number."""
    return round(max(0, int(value)) / 1_000_000.0, 3)


class GenerateDeadlineExceeded(TimeoutError):
    """Raised when a GUI-agent generation would exceed its rollout deadline."""


@dataclass(slots=True)
class ImagePayload:
    """One image extracted from OpenAI-style chat messages."""

    base64_data: str
    data_url: str
    original_size: tuple[int, int] | None = None
    sent_size: tuple[int, int] | None = None
    resized: bool = False


@dataclass(slots=True)
class GenerateCallResult:
    """Metadata for the last successful ``/generate`` request."""

    text: str
    completion_id: str | None
    prompt_text: str
    prompt_token_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    output_logprobs: list[float] = field(default_factory=list)
    image_payloads: list[ImagePayload] = field(default_factory=list)
    raw_response: dict[str, Any] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    metadata_update_error: str | None = None


class Qwen3VLGenerateClient:
    """Synchronous client used by ``Qwen3VLAgent._call_llm_openai``.

    It renders the already-constructed Qwen3-VL agent messages with the HF
    processor, then calls Polar gateway's native ``/generate`` endpoint.  The
    gateway forwards this to SGLang and stores the completion for trajectory
    building.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        processor_model_name: str,
        max_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.8,
        enable_thinking: bool = True,
        thinking_budget: int | None = None,
        image_max_long_side: int | None = None,
        prompt_format: str = "hf_processor_generate",
        metadata_extra: dict[str, Any] | None = None,
        image_output_format: str = "PNG",
        image_jpeg_quality: int = 95,
        timeout_seconds: float = 900.0,
        max_retries: int = 2,
        max_503_retries: int | None = None,
        retry_503_interval_seconds: float = 10.0,
        deadline_fn: Callable[[], float | None] | None = None,
        cancel_event: Any | None = None,
        timeout_margin_seconds: float = 5.0,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self.base_url = base_url.rstrip("/")
        self.gateway_root = _gateway_root_from_openai_base(self.base_url)
        self.api_key = api_key
        self.processor_model_name = processor_model_name
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.enable_thinking = bool(enable_thinking)
        self.thinking_budget = int(thinking_budget) if thinking_budget is not None else None
        self.image_max_long_side = _positive_int_or_none(image_max_long_side)
        self.prompt_format = str(prompt_format)
        self.metadata_extra = dict(metadata_extra or {})
        self.image_output_format = str(image_output_format or "PNG").upper()
        self.image_jpeg_quality = int(image_jpeg_quality)
        self.timeout_seconds = float(timeout_seconds)
        # Legacy max_retries counts total attempts. The optional 503 budget
        # instead counts additional retries; None keeps the legacy policy.
        self.max_retries = int(max_retries)
        self.max_503_retries = None if max_503_retries is None else int(max_503_retries)
        self.retry_503_interval_seconds = float(retry_503_interval_seconds)
        if self.max_503_retries is not None and self.max_503_retries < 0:
            raise ValueError("max_503_retries must be non-negative")
        if not math.isfinite(self.retry_503_interval_seconds) or self.retry_503_interval_seconds < 0:
            raise ValueError("retry_503_interval_seconds must be finite and non-negative")
        self.deadline_fn = deadline_fn
        self.cancel_event = cancel_event
        self.timeout_margin_seconds = max(
            _MIN_TIMEOUT_MARGIN_SECONDS,
            float(timeout_margin_seconds),
        )
        self.last_result: GenerateCallResult | None = None

    def generate(self, messages: list[dict[str, Any]], model: str) -> str:
        """Render ``messages`` and return SGLang's generated text."""
        if not isinstance(messages, list):
            raise TypeError("messages must be a list of chat-message dicts")

        total_started = time.perf_counter_ns()
        self._raise_if_cancelled()
        self._request_timeout_seconds()
        image_started = time.perf_counter_ns()
        image_payloads = _extract_image_payloads(
            messages,
            image_max_long_side=self.image_max_long_side,
            image_output_format=self.image_output_format,
            image_jpeg_quality=self.image_jpeg_quality,
        )
        image_finished = time.perf_counter_ns()
        self._raise_if_cancelled()
        self._request_timeout_seconds()
        render_started = time.perf_counter_ns()
        hf_messages = _to_hf_processor_messages(messages)
        prompt_text = self._render_prompt(hf_messages)
        render_finished = time.perf_counter_ns()
        self._raise_if_cancelled()
        self._request_timeout_seconds()

        sampling_params: dict[str, Any] = {
            "max_new_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        request_payload: dict[str, Any] = {
            "model": model,
            "text": prompt_text,
            "image_data": [payload.base64_data for payload in image_payloads],
            "sampling_params": sampling_params,
            "return_logprob": True,
            "logprob_start_len": -1,
            "stream": False,
            # Harness-only fields stripped before SGLang, but captured by Polar.
            "messages": messages,
            "metadata": {
                "qwen3vl_prompt_format": self.prompt_format,
                "prompt_format": self.prompt_format,
                "processor_model_name": self.processor_model_name,
                "enable_thinking": self.enable_thinking,
                "thinking_budget": self.thinking_budget,
                "image_count": len(image_payloads),
                "image_data_format": f"base64_{self.image_output_format.lower()}",
                "image_output_format": self.image_output_format,
                "image_jpeg_quality": (
                    self.image_jpeg_quality
                    if self.image_output_format in {"JPEG", "JPG"}
                    else None
                ),
                "image_max_long_side": self.image_max_long_side,
                "image_sizes": [
                    {
                        "original": list(p.original_size) if p.original_size else None,
                        "sent": list(p.sent_size) if p.sent_size else None,
                        "resized": p.resized,
                    }
                    for p in image_payloads
                ],
                **self.metadata_extra,
            },
        }
        request_timeout = self._request_timeout_seconds()
        request_payload["_polar_request_timeout_seconds"] = request_timeout
        request_payload["_polar_deadline_epoch_ms"] = int((time.time() + request_timeout) * 1000)

        http_started = time.perf_counter_ns()
        response = self._post_generate(request_payload)
        http_finished = time.perf_counter_ns()
        parse_started = time.perf_counter_ns()
        meta = response.get("meta_info") if isinstance(response.get("meta_info"), dict) else {}
        output_logprobs: list[float] = []
        output_ids_from_logprobs: list[int] = []
        raw_output_lps = meta.get("output_token_logprobs")
        if not isinstance(raw_output_lps, list):
            raise ValueError(
                "SGLang response is missing meta_info.output_token_logprobs"
            )
        for pos, item in enumerate(raw_output_lps):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise ValueError(
                    "Malformed SGLang output_token_logprobs entry "
                    f"at position {pos}: {item!r}"
                )
            logprob = float(item[0])
            if not math.isfinite(logprob):
                raise ValueError(
                    f"Non-finite SGLang output logprob at position {pos}: {logprob}"
                )
            output_logprobs.append(logprob)
            output_ids_from_logprobs.append(int(item[1]))
        output_ids = response.get("output_ids")
        if not isinstance(output_ids, list) or not output_ids:
            output_ids = output_ids_from_logprobs
        else:
            output_ids = align_sglang_sampled_token_ids(
                output_ids, output_ids_from_logprobs
            )
        if len(output_ids) != len(output_logprobs):
            raise ValueError(
                "SGLang output token/logprob length mismatch: "
                f"tokens={len(output_ids)} logprobs={len(output_logprobs)}"
            )

        parse_finished = time.perf_counter_ns()
        timing_ms = {
            "image_extract_encode": _ns_to_ms(image_finished - image_started),
            "prompt_render": _ns_to_ms(render_finished - render_started),
            # Includes CPU gateway, Azure Relay, SGLang queue/forward/decode,
            # and the response transfer back to the CPU rollout worker.
            "generate_http_roundtrip": _ns_to_ms(http_finished - http_started),
            "response_parse": _ns_to_ms(parse_finished - parse_started),
            "client_total": _ns_to_ms(parse_finished - total_started),
        }
        result = GenerateCallResult(
            text=str(response.get("text") or ""),
            completion_id=_as_str_or_none(meta.get("_polar_completion_id")),
            prompt_text=prompt_text,
            prompt_token_ids=[int(x) for x in (meta.get("input_token_ids") or [])],
            output_ids=[int(x) for x in (output_ids or [])],
            output_logprobs=output_logprobs,
            image_payloads=image_payloads,
            raw_response=response,
            timing_ms=timing_ms,
        )
        self.last_result = result
        return result.text

    def update_completion_metadata(
        self,
        completion_id: str,
        metadata: dict[str, Any],
        *,
        require_ack: bool = False,
    ) -> None:
        """Attach metadata; learning receipts require an identity-matched ACK.

        Strict receipts get at most a separate 3s control-plane grace even after
        generation cancellation/deadline. No more model calls/actions are run.
        Existing optional metadata/timing retains legacy best-effort behavior.
        """
        url = f"{self.gateway_root}/sessions/{self.api_key}/completions/{completion_id}/metadata"
        headers = self._headers()
        timeout = min(self.timeout_seconds, 3.0) if require_ack else min(self._metadata_timeout_seconds(), self.timeout_seconds, 60.0)
        try:
            resp = requests.post(
                url,
                json={"metadata": metadata},
                headers=headers,
                timeout=timeout,
            )
        except requests.exceptions.Timeout as exc:
            if not require_ack and self._metadata_deadline_expired():
                return
            raise GenerateDeadlineExceeded(
                "Polar completion metadata update timed out"
            ) from exc
        if not resp.ok:
            if not require_ack and resp.status_code in {404, 408, 409, 499, 504} and self._metadata_deadline_expired():
                return
            raise RuntimeError(
                f"Polar completion metadata update failed: HTTP {resp.status_code}: {resp.text[:500]}"
            )

        if require_ack:
            try:
                ack = resp.json()
            except (ValueError, TypeError) as exc:
                raise RuntimeError("Polar learning metadata receipt lacks JSON ACK") from exc
            if (not isinstance(ack, dict) or ack.get("ok") is not True
                    or ack.get("session_id") != self.api_key or ack.get("completion_id") != completion_id):
                raise RuntimeError("Polar learning metadata receipt identity mismatch")

    def _render_prompt(self, hf_messages: list[dict[str, Any]]) -> str:
        processor = _load_processor(self.processor_model_name)
        # Transformers/Qwen variants have used more than one keyword shape for
        # thinking mode.  Try the current API first, then fall back.
        attempts = [
            {
                "tokenize": False,
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            },
            {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": self.enable_thinking,
            },
            {"tokenize": False, "add_generation_prompt": True},
        ]
        last_exc: Exception | None = None
        for kwargs in attempts:
            try:
                text = processor.apply_chat_template(hf_messages, **kwargs)
                if isinstance(text, list):
                    if not text:
                        raise ValueError("processor.apply_chat_template returned an empty list")
                    text = text[0]
                if not isinstance(text, str) or not text:
                    raise ValueError("processor.apply_chat_template returned empty/non-string prompt")
                return text
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("failed to render prompt with HF processor")

    def _post_generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.gateway_root}/generate"
        headers = self._headers()
        last_exc: Exception | None = None
        attempt = 0
        ordinary_attempt = 1
        retries_503 = 0
        while ordinary_attempt <= self.max_retries:
            attempt += 1
            dedicated_503 = False
            try:
                request_timeout = self._request_timeout_seconds()
                payload["_polar_request_timeout_seconds"] = request_timeout
                payload["_polar_deadline_epoch_ms"] = int((time.time() + request_timeout) * 1000)
                logger.info(
                    "Calling Polar /generate via HF-rendered Qwen3VL prompt "
                    "(attempt %s, ordinary_attempt=%s, images=%s, prompt_chars=%s, timeout=%.3fs)",
                    attempt,
                    ordinary_attempt,
                    len(payload.get("image_data") or []),
                    len(str(payload.get("text") or "")),
                    request_timeout,
                )
                resp = requests.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=request_timeout,
                )
                if resp.ok:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise RuntimeError("Polar /generate returned non-object JSON")
                    return data
                if resp.status_code in {404, 408, 409, 499, 504}:
                    raise GenerateDeadlineExceeded(
                        f"Polar /generate deadline/session error: HTTP {resp.status_code}: {resp.text[:500]}"
                    )
                last_exc = RuntimeError(
                    f"HTTP {resp.status_code}: {resp.text[:1000]}"
                )
                dedicated_503 = resp.status_code == 503 and self.max_503_retries is not None
            except GenerateDeadlineExceeded:
                raise
            except requests.exceptions.Timeout as exc:
                raise GenerateDeadlineExceeded("Polar /generate request timed out") from exc
            except Exception as exc:  # pragma: no cover - integration retry path
                last_exc = exc
            logger.error("Polar /generate attempt %s failed: %s", attempt, last_exc)
            if dedicated_503:
                if retries_503 >= self.max_503_retries:
                    break
                # Never extend the existing rollout deadline for backoff.
                delay = self.retry_503_interval_seconds
                if self.deadline_fn is not None and self._request_timeout_seconds() <= delay:
                    raise GenerateDeadlineExceeded("GUI-agent deadline cannot accommodate HTTP503 retry")
                retries_503 += 1
                logger.warning("Polar /generate HTTP503 retry %s/%s in %.3fs",
                               retries_503, self.max_503_retries, delay)
                self._sleep_or_raise(delay)
            else:
                if ordinary_attempt < self.max_retries:
                    self._sleep_or_raise(min(5.0, 1.5 * ordinary_attempt))
                ordinary_attempt += 1
        raise RuntimeError(f"Polar /generate failed after {attempt} attempts: {last_exc}")

    def _request_timeout_seconds(self) -> float:
        self._raise_if_cancelled()
        timeout = self.timeout_seconds
        deadline = self.deadline_fn() if self.deadline_fn is not None else None
        if deadline is not None:
            remaining = float(deadline) - time.monotonic() - self.timeout_margin_seconds
            timeout = min(timeout, remaining)
        if timeout <= 0.05:
            raise GenerateDeadlineExceeded("GUI-agent generation deadline expired")
        return max(0.05, float(timeout))

    def _metadata_timeout_seconds(self) -> float:
        self._raise_if_cancelled()
        timeout = min(self.timeout_seconds, 60.0)
        deadline = self.deadline_fn() if self.deadline_fn is not None else None
        if deadline is not None:
            timeout = min(timeout, float(deadline) - time.monotonic())
        if timeout <= 0.05:
            raise GenerateDeadlineExceeded("GUI-agent metadata deadline expired")
        return max(0.05, float(timeout))

    def _metadata_deadline_expired(self) -> bool:
        if self.cancel_event is not None and self.cancel_event.is_set():
            return True
        deadline = self.deadline_fn() if self.deadline_fn is not None else None
        return deadline is not None and time.monotonic() >= float(deadline)

    def _raise_if_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise GenerateDeadlineExceeded("GUI-agent generation cancelled")

    def _sleep_or_raise(self, seconds: float) -> None:
        self._raise_if_cancelled()
        if self.cancel_event is not None:
            if self.cancel_event.wait(max(0.0, float(seconds))):
                raise GenerateDeadlineExceeded("GUI-agent generation cancelled")
        else:
            time.sleep(max(0.0, float(seconds)))
        self._raise_if_cancelled()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "X-Session-Id": self.api_key,
            "Content-Type": "application/json",
        }


def _load_processor(name_or_path: str) -> Any:
    key = str(name_or_path)
    with _PROCESSOR_LOAD_LOCK:
        processor = _PROCESSOR_CACHE.get(key)
        if processor is None:
            processor = AutoProcessor.from_pretrained(key, trust_remote_code=True)
            _PROCESSOR_CACHE[key] = processor
        return processor


def _gateway_root_from_openai_base(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base[:-3].rstrip("/")
    return base


def _positive_int_or_none(value: Any) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


def _as_str_or_none(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value)


def _to_hf_processor_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI ``image_url`` parts to Qwen/HF ``image`` parts."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            new_content: Any = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            new_content = []
            for part in content:
                if isinstance(part, str):
                    new_content.append({"type": "text", "text": part})
                    continue
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image_url":
                    url = (part.get("image_url") or {}).get("url")
                    if url:
                        new_content.append({"type": "image", "image": url})
                elif ptype == "video_url":
                    url = (part.get("video_url") or {}).get("url")
                    if url:
                        new_content.append({"type": "video", "video": url})
                else:
                    new_content.append(dict(part))
        else:
            new_content = []
        converted.append({"role": message.get("role", "user"), "content": new_content})
    return converted


def _extract_image_payloads(
    messages: list[dict[str, Any]],
    *,
    image_max_long_side: int | None,
    image_output_format: str = "PNG",
    image_jpeg_quality: int = 95,
) -> list[ImagePayload]:
    payloads: list[ImagePayload] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            value: Any | None = None
            if part.get("type") == "image_url":
                value = (part.get("image_url") or {}).get("url")
            elif part.get("type") == "image":
                value = part.get("image")
            if value is None:
                continue
            payloads.append(
                _normalize_image_payload(
                    value,
                    image_max_long_side=image_max_long_side,
                    image_output_format=image_output_format,
                    image_jpeg_quality=image_jpeg_quality,
                )
            )
    return payloads


def _normalize_image_payload(
    value: Any,
    *,
    image_max_long_side: int | None,
    image_output_format: str = "PNG",
    image_jpeg_quality: int = 95,
) -> ImagePayload:
    if isinstance(value, Image.Image):
        return _pil_to_payload(
            value,
            image_max_long_side=image_max_long_side,
            image_output_format=image_output_format,
            image_jpeg_quality=image_jpeg_quality,
        )
    if not isinstance(value, str):
        raise TypeError(f"Unsupported image payload type: {type(value)!r}")

    # SGLang can fetch http/file URLs, but OSWorld/Qwen3VL uses data URLs and
    # training needs base64 to travel with the trajectory.  Keep URL strings if
    # they are not base64 data; decode/resize only direct images.
    raw = _decode_base64_image(value)
    if raw is None:
        return ImagePayload(base64_data=value, data_url=value)
    image = Image.open(BytesIO(raw)).convert("RGB")
    return _pil_to_payload(
        image,
        image_max_long_side=image_max_long_side,
        image_output_format=image_output_format,
        image_jpeg_quality=image_jpeg_quality,
    )


def _decode_base64_image(value: str) -> bytes | None:
    match = _DATA_URI_RE.match(value)
    if match:
        return base64.b64decode(match.group("data"), validate=False)
    # Bare base64 image: be conservative so ordinary URLs are not misdecoded.
    if value.startswith(("http://", "https://", "file://", "/")):
        return None
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception:
        return None
    if raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")):
        return raw
    return None


def _pil_to_payload(
    image: Image.Image,
    *,
    image_max_long_side: int | None,
    image_output_format: str = "PNG",
    image_jpeg_quality: int = 95,
) -> ImagePayload:
    original_size = image.size
    resized = False
    out = image.convert("RGB")
    if image_max_long_side and max(out.size) > image_max_long_side:
        scale = image_max_long_side / float(max(out.size))
        new_size = (max(1, int(round(out.width * scale))), max(1, int(round(out.height * scale))))
        out = out.resize(new_size, Image.Resampling.LANCZOS)
        resized = True
    buffer = BytesIO()
    fmt = str(image_output_format or "PNG").upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt == "JPEG":
        out.save(buffer, format="JPEG", quality=int(image_jpeg_quality))
        mime = "image/jpeg"
    else:
        fmt = "PNG"
        out.save(buffer, format="PNG")
        mime = "image/png"
    base64_data = base64.b64encode(buffer.getvalue()).decode("ascii")
    data_url = f"data:{mime};base64," + base64_data
    return ImagePayload(
        base64_data=base64_data,
        data_url=data_url,
        original_size=original_size,
        sent_size=out.size,
        resized=resized,
    )
