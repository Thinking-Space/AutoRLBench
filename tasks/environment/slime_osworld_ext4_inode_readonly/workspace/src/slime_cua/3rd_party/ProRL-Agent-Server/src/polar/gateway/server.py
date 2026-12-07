"""FastAPI gateway proxy server and gateway-node lifecycle entry point."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from polar.config import GatewayNodeConfig, TopologyConfig
from polar.gateway.completion_writer import CompletionWriter
from polar.gateway.detection import APIType, detect, extract_model
from polar.gateway.engine import get_engine
from polar.gateway.node import GatewayNodeManager
from polar.gateway.proxy import (
    InferenceClient,
    UpstreamError,
    UpstreamHTTPError,
    UpstreamTimeoutError,
)
from polar.gateway.session import (
    InvalidSessionIdError,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionRegistry,
    SessionStatusResponse,
    clean_session_id,
    extract_api_key,
    generate_session_id,
    resolve_session_id,
)
from polar.gateway.storage import SessionStore
from polar.gateway.transform import TransformManager
from polar.gateway.transform.base import BaseTransformer
from polar.platform.events import SSE_HEADERS, EventBus
from polar.rollout.models import SessionDispatchRequest, SessionDispatchResponse, SessionStatus
from polar.runtime.models import RuntimeSpec
from polar.trajectory.registry import default_builder_registry, default_evaluator_registry
from polar.trajectory.builder.record_utils import align_sglang_sampled_token_ids

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GatewayState:
    topology: TopologyConfig
    node: GatewayNodeConfig
    inference: InferenceClient
    storage: SessionStore
    transform_manager: TransformManager
    session_registry: SessionRegistry
    node_manager: GatewayNodeManager
    completion_writer: CompletionWriter
    event_bus: EventBus


_state: GatewayState | None = None
_configured_topology_path: str | None = None
_configured_node_id: str | None = None


def configure_server(topology_path: str = "topology.yaml", *, node_id: str | None = None) -> None:
    global _configured_topology_path, _configured_node_id, _state
    _configured_topology_path = topology_path
    _configured_node_id = node_id
    _state = None


def _build_state(topology: TopologyConfig, node_id: str | None) -> GatewayState:
    node = topology.select_gateway_node(node_id)
    inference = InferenceClient(node.inference_base_url, get_engine(node.engine))
    persistence_config = topology.gateway.completion_persistence
    save_dir = topology.rollout.save_dir
    completion_writer = CompletionWriter(
        save_dir=save_dir if save_dir else None,
        max_field_bytes=persistence_config.max_field_bytes,
        queue_size=persistence_config.queue_size,
        enabled=persistence_config.enabled and bool(save_dir),
    )
    storage = SessionStore(completion_writer=completion_writer)
    transform_manager = TransformManager()
    session_registry = SessionRegistry()
    builder_registry = default_builder_registry()
    evaluator_registry = default_evaluator_registry()
    event_bus = EventBus()
    # Wrap session_registry methods to emit events on state changes.
    _wrap_registry_for_events(session_registry, event_bus)
    node_manager = GatewayNodeManager(
        node_id=node.id,
        gateway_url=node.public_url,
        max_init_workers=node.max_init_workers,
        max_run_workers=node.max_run_workers,
        max_postrun_workers=node.max_postrun_workers,
        ready_buffer_target=node.effective_ready_buffer_target,
        storage=storage,
        session_registry=session_registry,
        builders=builder_registry,
        evaluators=evaluator_registry,
        default_runtime=node.default_runtime,
        rollout_server_url=topology.gateway.rollout_server_url or None,
        heartbeat_interval_seconds=topology.gateway.heartbeat_interval_seconds,
    )
    return GatewayState(
        topology=topology,
        node=node,
        inference=inference,
        storage=storage,
        transform_manager=transform_manager,
        session_registry=session_registry,
        node_manager=node_manager,
        completion_writer=completion_writer,
        event_bus=event_bus,
    )


def _wrap_registry_for_events(registry: SessionRegistry, bus: EventBus) -> None:
    """Monkey-patch set_status / set_result so changes emit events to the bus."""
    original_set_status = registry.set_status
    original_set_result = registry.set_result

    def _bus_publish(event_type: str, payload: dict[str, Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        bus.publish_threadsafe(loop, event_type, payload)

    def patched_set_status(session_id: str, status: str):
        info = original_set_status(session_id, status)
        if info is not None:
            _bus_publish(
                "session.state_changed",
                {
                    "session_id": session_id,
                    "task_id": info.task_id,
                    "status": status,
                },
            )
        return info

    def patched_set_result(session_id: str, result):
        info = original_set_result(session_id, result)
        if info is not None:
            _bus_publish(
                "session.state_changed",
                {
                    "session_id": session_id,
                    "task_id": info.task_id,
                    "status": str(info.status),
                },
            )
        return info

    registry.set_status = patched_set_status  # type: ignore[assignment]
    registry.set_result = patched_set_result  # type: ignore[assignment]


def get_state() -> GatewayState:
    global _state
    if _state is None:
        topology_path = _configured_topology_path or os.environ.get(
            "POLAR_TOPOLOGY",
            "topology.yaml",
        )
        node_id = _configured_node_id or os.environ.get("POLAR_GATEWAY_NODE_ID")
        _state = _build_state(TopologyConfig.load(topology_path), node_id)
    return _state


@asynccontextmanager
async def _lifespan(_: FastAPI):
    state = get_state()
    await state.completion_writer.start()
    await state.node_manager.start()
    try:
        yield
    finally:
        await state.node_manager.close()
        await state.inference.close()
        state.storage.close()
        await state.completion_writer.close()


app = FastAPI(title="Polar Gateway", version="0.1.0", lifespan=_lifespan)


@app.api_route("/", methods=["GET", "HEAD"])
async def root() -> dict[str, str]:
    return {"status": "ok", "service": "polar-gateway"}


def _format_anthropic_events(events: list[dict[str, Any]]) -> str:
    parts = []
    for event in events:
        event_type = event.get("type", "unknown")
        parts.append(f"event: {event_type}\ndata: {json.dumps(event)}\n\n")
    return "".join(parts)


def _format_openai_sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk, default=str)}\n\n"


def _format_responses_events(events: list[dict[str, Any]]) -> str:
    parts = []
    for event in events:
        event_type = event.get("type", "unknown")
        parts.append(f"event: {event_type}\ndata: {json.dumps(event)}\n\n")
    return "".join(parts)


def _format_google_sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk)}\n\n"


def _error_type_name(exc: Exception) -> str:
    if isinstance(exc, UpstreamTimeoutError):
        return "timeout_error"
    if isinstance(exc, UpstreamHTTPError):
        return "upstream_http_error"
    if isinstance(exc, UpstreamError):
        return "upstream_error"
    return type(exc).__name__


def _build_error_body(
    api_type: APIType,
    message: str,
    *,
    error_type: str,
    upstream_body: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    if api_type == APIType.ANTHROPIC:
        if isinstance(upstream_body, dict):
            if upstream_body.get("type") == "error" and isinstance(upstream_body.get("error"), dict):
                return upstream_body
            error = upstream_body.get("error")
            if isinstance(error, dict):
                return {
                    "type": "error",
                    "error": {
                        "type": error.get("type", "api_error"),
                        "message": error.get("message", message),
                    },
                }
        return {"type": "error", "error": {"type": "api_error", "message": message}}

    if isinstance(upstream_body, dict) and "error" in upstream_body:
        return upstream_body

    if api_type == APIType.GOOGLE:
        status = "DEADLINE_EXCEEDED" if error_type == "timeout_error" else "INTERNAL"
        return {"error": {"message": message, "status": status}}

    return {"error": {"message": message, "type": error_type}}


def _upstream_error_response(api_type: APIType, exc: Exception) -> JSONResponse:
    if isinstance(exc, UpstreamHTTPError):
        status_code = exc.status_code
        upstream_body = exc.body
    elif isinstance(exc, UpstreamTimeoutError):
        status_code = 504
        upstream_body = None
    elif isinstance(exc, UpstreamError):
        status_code = 502
        upstream_body = None
    else:
        status_code = 502
        upstream_body = None

    return JSONResponse(
        _build_error_body(
            api_type,
            str(exc),
            error_type=_error_type_name(exc),
            upstream_body=upstream_body,
        ),
        status_code=status_code,
    )


def _stream_error_output(api_type: APIType, exc: Exception) -> str:
    message = str(exc)
    error_type = _error_type_name(exc)

    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events([{
            "type": "error",
            "error": {"type": error_type, "message": message},
        }])
    if api_type == APIType.OPENAI_RESPONSES:
        return _format_responses_events([{"type": "error", "message": message}])
    if api_type == APIType.GOOGLE:
        status = "DEADLINE_EXCEEDED" if error_type == "timeout_error" else "INTERNAL"
        return _format_google_sse({"error": {"message": message, "status": status}})
    return _format_openai_sse({"error": {"message": message, "type": error_type}})


def _resolve_session_id(
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    query_session_id: str | None = None,
    registry: SessionRegistry | None = None,
) -> str:
    return resolve_session_id(
        registry or get_state().session_registry,
        headers,
        body,
        query_session_id=query_session_id,
    )


def _resolve_existing_session_id(
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    query_session_id: str | None = None,
) -> str | None:
    """Resolve a session id without auto-registering unknown callers."""
    registry = get_state().session_registry
    lower_headers = {k.lower(): v for k, v in headers.items()}
    explicit_session_id = (
        clean_session_id(lower_headers.get("x-session-id"))
        or clean_session_id(lower_headers.get("x_session_id"))
        or clean_session_id(lower_headers.get("proxy-x-session-id"))
        or clean_session_id(lower_headers.get("proxy_x_session_id"))
        or clean_session_id(query_session_id)
        or clean_session_id(body.get("_proxy_session_id"))
    )
    if explicit_session_id:
        if registry.get(explicit_session_id) is None:
            return None
        registry.update_activity(explicit_session_id)
        return explicit_session_id

    api_key = extract_api_key(headers)
    if api_key and registry.get(api_key) is not None:
        registry.update_activity(api_key)
        return api_key
    return None


def _coerce_datetime(value: str | None) -> datetime:
    if value:
        return datetime.fromisoformat(value)
    return datetime.now(timezone.utc)


def _positive_float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _generate_request_timeout_seconds(body: dict[str, Any]) -> float | None:
    timeout = _positive_float_or_none(body.get("_polar_request_timeout_seconds"))
    deadline_ms = _positive_float_or_none(body.get("_polar_deadline_epoch_ms"))
    if deadline_ms is not None:
        remaining = (deadline_ms / 1000.0) - datetime.now(timezone.utc).timestamp()
        timeout = remaining if timeout is None else min(timeout, remaining)
    return timeout


def _session_response(session_id: str) -> SessionStatusResponse:
    state = get_state()
    metadata = state.storage.get_session_metadata(session_id)
    info = state.session_registry.get(session_id)
    result = info.result if info is not None else None
    if info is None and metadata is None and result is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if info is not None:
        task_id = info.task_id
        created_at = info.created_at
        status = info.status
    else:
        task_id = (metadata or {}).get("task_id") or (result.task_id if result else None)
        created_at = _coerce_datetime((metadata or {}).get("created_at"))
        status = result.status if result is not None else SessionStatus.REGISTERED

    completion_count = int((metadata or {}).get("completion_count", 0))
    return SessionStatusResponse(
        session_id=session_id,
        task_id=task_id,
        created_at=created_at,
        completion_count=completion_count,
        status=status,
        result=result,
    )


def _format_stream_events(api_type: APIType, events: list[dict[str, Any]]) -> str:
    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events(events)
    if api_type == APIType.OPENAI_RESPONSES:
        return _format_responses_events(events)
    if api_type == APIType.GOOGLE:
        return _format_google_sse(events[0]) if events else ""
    return _format_openai_sse(events[0]) if events else ""


def _completion_metadata(session_info: Any | None) -> dict[str, Any]:
    metadata = dict(getattr(session_info, "metadata", None) or {})
    if session_info is not None:
        metadata.setdefault("session_id", session_info.session_id)
        if session_info.task_id is not None:
            metadata.setdefault("task_id", session_info.task_id)
    return metadata


def _sglang_generate_to_openai_record_response(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize SGLang ``/generate`` output into Polar's trace-builder shape."""
    meta = data.get("meta_info") if isinstance(data.get("meta_info"), dict) else {}
    output_ids = data.get("output_ids")
    if not isinstance(output_ids, list):
        output_ids = []

    logprob_entries: list[dict[str, Any]] = []
    raw_lps = meta.get("output_token_logprobs")
    if not isinstance(raw_lps, list):
        raise ValueError(
            "SGLang response is missing meta_info.output_token_logprobs"
        )
    for pos, item in enumerate(raw_lps):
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
        logprob_entries.append(
            {
                "token_id": int(item[1]),
                "logprob": logprob,
                "token": item[2] if len(item) >= 3 else None,
            }
        )
    logprob_ids = [int(item["token_id"]) for item in logprob_entries]
    if output_ids:
        output_ids = align_sglang_sampled_token_ids(output_ids, logprob_ids)
    else:
        # Some SGLang /generate builds expose generated ids only alongside
        # their sampled-token logprobs. That representation is authoritative.
        output_ids = logprob_ids
    if len(output_ids) != len(logprob_entries):
        raise ValueError(
            "SGLang output token/logprob length mismatch: "
            f"tokens={len(output_ids)} logprobs={len(logprob_entries)}"
        )

    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish_reason = finish.get("type")
    else:
        finish_reason = finish

    return {
        "id": meta.get("id") or data.get("id") or "sglang-generate",
        "object": "chat.completion",
        "model": data.get("model", "sglang-generate"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": data.get("text", "") or "",
                },
                "finish_reason": str(finish_reason) if finish_reason is not None else None,
                "input_token_ids": list(meta.get("input_token_ids") or []),
                "token_ids": [int(token_id) for token_id in output_ids],
                "logprobs": {"content": logprob_entries},
            }
        ],
        "prompt_token_ids": list(meta.get("input_token_ids") or []),
        "token_ids": [int(token_id) for token_id in output_ids],
        "meta_info": meta,
    }


def format_stream_output(
    api_type: APIType,
    transformer: BaseTransformer,
    chunk: dict[str, Any],
    original_request: dict[str, Any],
    is_first: bool,
) -> str:
    transformed = transformer.transform_stream_chunk(chunk, original_request, is_first=is_first)
    if api_type == APIType.ANTHROPIC:
        return _format_anthropic_events(transformed)
    if api_type == APIType.OPENAI_RESPONSES:
        if isinstance(transformed, list):
            return _format_responses_events(transformed)
        return _format_responses_events([transformed]) if transformed else ""
    if api_type == APIType.GOOGLE:
        return _format_google_sse(transformed)
    return _format_openai_sse(transformed)


@app.get("/v1/models")
async def list_models():
    state = get_state()
    try:
        return await state.inference.list_models()
    except Exception as exc:
        logger.error("Failed to list models: %s", exc)
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/health")
async def health():
    state = get_state()
    metrics = await state.node_manager.stage_metrics()
    try:
        upstream = await state.inference.health()
    except Exception as exc:
        upstream = {"status": "error", "error": str(exc)}
    return {
        "status": "ok",
        "node_id": state.node.id,
        "gateway_url": state.node.public_url,
        "inference": upstream,
        "metrics": metrics.model_dump(mode="json"),
        "active_status_counts": state.session_registry.active_status_counts(),
        "active_sessions": state.session_registry.active_sessions(),
        "available_init": max(0, state.node.max_init_workers - metrics.init_inflight),
        "available_run": max(0, state.node.max_run_workers - metrics.run_inflight),
        "available_postrun": max(0, state.node.max_postrun_workers - metrics.postrun_inflight),
    }


@app.get("/admin/inference/status")
async def inference_generation_status():
    return get_state().inference.generation_status()


@app.post("/admin/inference/pause")
async def pause_inference_generation(timeout_seconds: float = 300.0):
    state = get_state()
    try:
        status = await state.inference.pause_generation(timeout_seconds=timeout_seconds)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Timed out waiting for inference requests to drain after {timeout_seconds}s",
        ) from exc
    logger.info(
        "Paused inference generation proxy for weight update; inflight=%s",
        status["inflight"],
    )
    return status


@app.post("/admin/inference/resume")
async def resume_inference_generation():
    status = await get_state().inference.resume_generation()
    logger.info("Resumed inference generation proxy")
    return status


@app.get("/sessions")
async def list_sessions(
    status: str | None = Query(default=None),
    task_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    """List sessions on this gateway (active + recently terminal)."""
    state = get_state()
    active = state.session_registry.active_sessions()
    rows: list[dict[str, Any]] = []
    for entry in active:
        if status and entry.get("status") != status:
            continue
        if task_id and entry.get("task_id") != task_id:
            continue
        metadata = state.storage.get_session_metadata(entry["session_id"]) or {}
        rows.append({
            **entry,
            "completion_count": int(metadata.get("completion_count") or 0),
            "model_requested": metadata.get("model_requested"),
            "model_used": metadata.get("model_used"),
            "api_type": metadata.get("api_type"),
            "created_at": metadata.get("created_at"),
            "node_id": state.node.id,
        })
    return {"sessions": rows[:limit], "node_id": state.node.id}


@app.get("/sessions/{session_id}/completions")
async def list_session_completions(session_id: str) -> dict[str, Any]:
    """In-memory completions for an active or recently-completed session."""
    state = get_state()
    try:
        safe = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe is None:
        raise HTTPException(status_code=400, detail="Session id required")
    completions = state.storage.get_completions(safe)
    return {
        "session_id": safe,
        "completions": completions,
        "node_id": state.node.id,
    }


@app.get("/events")
async def stream_events(request: Request):
    state = get_state()

    async def iterator():
        async for chunk in state.event_bus.stream_events(heartbeat_seconds=15.0):
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(
        iterator(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.post("/sessions", response_model=SessionCreateResponse | SessionDispatchResponse)
async def create_session(request: Request):
    state = get_state()
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if "agent" in body and "session_id" in body:
        dispatch_request = SessionDispatchRequest.model_validate(body)
        try:
            await state.node_manager.dispatch(dispatch_request)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return SessionDispatchResponse(
            session_id=dispatch_request.session_id,
            task_id=dispatch_request.task_id,
            status=SessionStatus.REGISTERED,
            node_id=state.node.id,
        )

    create_request = SessionCreateRequest.model_validate(body)
    try:
        session_id = clean_session_id(create_request.session_id) or generate_session_id()
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info = state.session_registry.register(
        session_id,
        task_id=create_request.task_id,
        registered=True,
        status=SessionStatus.REGISTERED,
    )
    metadata = state.storage.ensure_session(
        info.session_id,
        model_requested=None,
        model_used=None,
        api_type=None,
        task_id=info.task_id,
        created_at=info.created_at.isoformat(),
    )
    return SessionCreateResponse(
        session_id=info.session_id,
        task_id=info.task_id,
        created_at=info.created_at,
        completion_count=int(metadata.get("completion_count", 0)),
        status=info.status,
    )


@app.get("/sessions/{session_id}", response_model=SessionStatusResponse)
async def get_session(session_id: str):
    try:
        safe_session_id = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe_session_id is None:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty")
    return _session_response(safe_session_id)


@app.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str):
    state = get_state()
    try:
        safe_session_id = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe_session_id is None:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty")

    await state.node_manager.cancel(safe_session_id)
    info = state.session_registry.get(safe_session_id)
    deleted_count = state.storage.delete_session(safe_session_id)
    if info is None and deleted_count == 0:
        raise HTTPException(status_code=404, detail="Session not found")

    state.session_registry.remove(safe_session_id)
    return SessionDeleteResponse(
        session_id=safe_session_id,
        deleted=True,
        messages_deleted=deleted_count,
    )


@app.post("/generate")
async def generate_request(request: Request):
    """Forward native SGLang ``/generate`` and capture it for trajectory build."""
    state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "JSON body must be an object"}, status_code=400)

    headers = {k: v for k, v in request.headers.items()}
    try:
        session_id = _resolve_existing_session_id(
            headers,
            body,
            query_session_id=(
                request.query_params.get("session_id")
                or request.query_params.get("key")
            ),
        )
    except InvalidSessionIdError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if session_id is None:
        return JSONResponse({"error": "session not found"}, status_code=404)

    session_info = state.session_registry.get(session_id)
    if (
        session_info is None
        or session_info.status in SessionStatus.terminal()
        or str(session_info.status) != str(SessionStatus.RUNNING)
    ):
        return JSONResponse(
            {
                "error": "session is not accepting generation",
                "session_id": session_id,
                "status": None if session_info is None else str(session_info.status),
            },
            status_code=409,
        )
    trace_messages = body.get("messages")
    trace_metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    image_data = body.get("image_data") or []
    request_timeout = _generate_request_timeout_seconds(body)
    if request_timeout is not None and request_timeout <= 0.05:
        return JSONResponse(
            {"error": "session request deadline expired", "session_id": session_id},
            status_code=504,
        )
    deadline_monotonic = (
        asyncio.get_running_loop().time() + request_timeout
        if request_timeout is not None
        else None
    )

    upstream_request = {
        key: value
        for key, value in body.items()
        if not key.startswith("_polar_") and key not in {"messages", "metadata", "model"}
    }
    upstream_request["stream"] = False

    try:
        response = await state.inference.generate(
            upstream_request,
            timeout_seconds=request_timeout,
            deadline_monotonic=deadline_monotonic,
        )
    except UpstreamError as exc:
        logger.warning("SGLang /generate upstream error for session %s: %s", session_id, exc)
        return _upstream_error_response(APIType.OPENAI_CHAT, exc)

    if (
        deadline_monotonic is not None
        and asyncio.get_running_loop().time() >= deadline_monotonic
    ):
        logger.warning(
            "Dropping /generate response that arrived after request deadline for session %s",
            session_id,
        )
        return JSONResponse(
            {"error": "session request deadline expired", "session_id": session_id},
            status_code=504,
        )

    session_info = state.session_registry.get(session_id)
    if (
        session_info is None
        or session_info.status in SessionStatus.terminal()
        or str(session_info.status) != str(SessionStatus.RUNNING)
    ):
        logger.warning(
            "Dropping late /generate response for inactive session %s", session_id
        )
        return JSONResponse(
            {
                "error": "session is no longer accepting generation",
                "session_id": session_id,
                "status": None if session_info is None else str(session_info.status),
            },
            status_code=409,
        )

    record_request = {
        "model": state.node.model_served,
        "messages": trace_messages if isinstance(trace_messages, list) else [],
        "text": body.get("text", ""),
        "sampling_params": body.get("sampling_params", {}),
        "image_count": len(image_data) if isinstance(image_data, list) else 0,
    }
    metadata = {
        **_completion_metadata(session_info),
        **trace_metadata,
        "api_type": "sglang_generate",
        "image_count": len(image_data) if isinstance(image_data, list) else 0,
    }
    record_response = _sglang_generate_to_openai_record_response(response)
    record_response["model"] = state.node.model_served
    completion_id = state.storage.save_message(
        session_id,
        record_request,
        record_response,
        original_request=body,
        model_requested=str(body.get("model") or state.node.model_served),
        model_used=state.node.model_served,
        api_type="sglang_generate",
        task_id=session_info.task_id if session_info else None,
        created_at=session_info.created_at.isoformat() if session_info else None,
        metadata=metadata,
        require_existing=True,
    )
    if completion_id is None:
        logger.warning(
            "Dropping /generate response because session storage is closed/missing: %s",
            session_id,
        )
        return JSONResponse(
            {"error": "session storage is closed", "session_id": session_id},
            status_code=409,
        )

    response = dict(response)
    meta = dict(response.get("meta_info") or {})
    meta["_polar_completion_id"] = completion_id
    response["meta_info"] = meta
    return JSONResponse(response)


@app.post("/sessions/{session_id}/completions/{completion_id}/metadata")
async def update_completion_metadata(
    session_id: str,
    completion_id: str,
    request: Request,
) -> dict[str, Any]:
    """Merge post-generation parser/format metadata into a completion."""
    state = get_state()
    try:
        safe_session_id = clean_session_id(session_id)
    except InvalidSessionIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if safe_session_id is None:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty")
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    metadata = body.get("metadata", body)
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=400, detail="metadata must be an object")
    ok = state.storage.update_completion_metadata(safe_session_id, completion_id, metadata)
    if not ok:
        raise HTTPException(status_code=404, detail="completion not found")
    return {"ok": True, "session_id": safe_session_id, "completion_id": completion_id}


@app.api_route("/{path:path}", methods=["POST"])
async def proxy_request(request: Request, path: str):
    state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    headers = {k: v for k, v in request.headers.items()}
    full_path = request.url.path
    api_type = detect(full_path, headers, body)
    try:
        session_id = _resolve_session_id(
            headers,
            body,
            query_session_id=(
                request.query_params.get("session_id")
                or request.query_params.get("key")
            ),
        )
    except InvalidSessionIdError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    original_model = extract_model(api_type, body)
    transformer = state.transform_manager.get(api_type)
    session_info = state.session_registry.get(session_id)

    logger.info(
        "← %s %s | api=%s model=%s session=%s",
        request.method, full_path, api_type.value, original_model, session_id,
    )

    if api_type == APIType.GOOGLE and "streamGenerateContent" in full_path:
        body["_streaming"] = True

    transformed_body = body.copy()
    transformed_body["_polar_model_served"] = state.node.model_served
    openai_request = transformer.transform_request(transformed_body)
    openai_request["model"] = state.node.model_served
    is_streaming = openai_request.get("stream", False)

    if is_streaming:
        return await _handle_streaming(
            api_type,
            transformer,
            openai_request,
            body,
            session_id,
            original_model=original_model,
            session_info=session_info,
        )
    return await _handle_non_streaming(
        api_type,
        transformer,
        openai_request,
        body,
        session_id,
        original_model=original_model,
        session_info=session_info,
    )


async def _handle_non_streaming(
    api_type: APIType,
    transformer: BaseTransformer,
    openai_request: dict[str, Any],
    original_request: dict[str, Any],
    session_id: str,
    *,
    original_model: str,
    session_info: Any | None,
) -> JSONResponse:
    state = get_state()
    try:
        response = await state.inference.completion(openai_request)
    except UpstreamError as exc:
        logger.warning("Non-streaming upstream error for session %s: %s", session_id, exc)
        return _upstream_error_response(api_type, exc)

    state.storage.save_message(
        session_id,
        openai_request,
        response,
        original_request=original_request,
        model_requested=original_model,
        model_used=openai_request["model"],
        api_type=api_type.value,
        task_id=session_info.task_id if session_info else None,
        created_at=session_info.created_at.isoformat() if session_info else None,
        metadata=_completion_metadata(session_info),
        require_existing=session_info is not None,
    )
    transformed = transformer.transform_response(response, original_request)
    return JSONResponse(transformed)


async def _handle_streaming(
    api_type: APIType,
    transformer: BaseTransformer,
    openai_request: dict[str, Any],
    original_request: dict[str, Any],
    session_id: str,
    *,
    original_model: str,
    session_info: Any | None,
) -> StreamingResponse | JSONResponse:
    state = get_state()
    non_stream_request = {k: v for k, v in openai_request.items() if k != "stream_options"}
    non_stream_request["stream"] = False
    try:
        response = await state.inference.completion(non_stream_request)
    except UpstreamError as exc:
        logger.warning("Upstream error for streaming session %s: %s", session_id, exc)
        return _upstream_error_response(api_type, exc)

    state.storage.save_message(
        session_id,
        openai_request,
        response,
        original_request=original_request,
        model_requested=original_model,
        model_used=openai_request["model"],
        api_type=api_type.value,
        task_id=session_info.task_id if session_info else None,
        created_at=session_info.created_at.isoformat() if session_info else None,
        metadata=_completion_metadata(session_info),
        require_existing=session_info is not None,
    )

    synthetic_chunk = _response_to_stream_chunk(response)
    stream_state = transformer.create_stream_state(original_request)

    async def generate():
        try:
            if stream_state is not None:
                events = stream_state.process_chunk(synthetic_chunk, is_first=True)
                if events:
                    yield _format_stream_events(api_type, events)
                final_events = stream_state.finalize()
                if final_events:
                    yield _format_stream_events(api_type, final_events)
            else:
                output = format_stream_output(
                    api_type, transformer, synthetic_chunk, original_request, True,
                )
                if output:
                    yield output
            if api_type == APIType.OPENAI_CHAT:
                yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("Synthetic stream error: %s", exc)
            yield _stream_error_output(api_type, exc)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _response_to_stream_chunk(response: dict[str, Any]) -> dict[str, Any]:
    """Convert a non-streaming chat completion into a single 'delta' chunk
    suitable for a transformer's stream_state.process_chunk / transform_stream_chunk."""
    choices = response.get("choices") or [{}]
    choice = choices[0]
    message = choice.get("message", {}) or {}

    tool_calls_delta: list[dict[str, Any]] = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        func = tc.get("function", {}) or {}
        tool_calls_delta.append({
            "index": i,
            "id": tc.get("id"),
            "type": tc.get("type", "function"),
            "function": {
                "name": func.get("name", ""),
                "arguments": func.get("arguments", ""),
            },
        })

    delta: dict[str, Any] = {"role": "assistant"}
    if message.get("content") is not None:
        delta["content"] = message.get("content")
    if message.get("reasoning_content") is not None:
        delta["reasoning_content"] = message.get("reasoning_content")
    if tool_calls_delta:
        delta["tool_calls"] = tool_calls_delta

    return {
        "id": response.get("id"),
        "object": "chat.completion.chunk",
        "created": response.get("created"),
        "model": response.get("model"),
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": choice.get("finish_reason"),
        }],
        "usage": response.get("usage"),
    }


def serve(
    topology_path: str = "topology.yaml",
    *,
    node_id: str | None = None,
    log_level: str = "info",
) -> None:
    import uvicorn

    configure_server(topology_path, node_id=node_id)
    state = get_state()
    uvicorn.run(
        app,
        host=state.node.host,
        port=state.node.port,
        log_level=log_level,
    )


def main() -> None:
    serve(
        os.environ.get("POLAR_TOPOLOGY", "topology.yaml"),
        node_id=os.environ.get("POLAR_GATEWAY_NODE_ID"),
    )


if __name__ == "__main__":
    main()
