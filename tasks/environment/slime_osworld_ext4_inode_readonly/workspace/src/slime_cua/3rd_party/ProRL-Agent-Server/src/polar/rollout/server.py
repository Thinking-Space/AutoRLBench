"""FastAPI server for rollout orchestration."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from polar.config import RolloutServiceConfig, TopologyConfig
from polar.platform.compression import install_gzip_middleware
from polar.platform.events import SSE_HEADERS, EventBus
from polar.rollout.balancer import (
    NodeScheduler,
    resolve_balancer_mode,
    resolve_projected_extra_admission,
)
from polar.rollout.manager import RolloutManager
from polar.rollout.models import (
    GatewayNodeInfo,
    NodeHeartbeatRequest,
    NodeRegistrationRequest,
    SessionResult,
    TaskRequest,
    TaskStatus,
)
from polar.rollout.pipeline import Pipeline
from polar.rollout.submission import (
    SUBMIT_PATH, DIGEST_HEADER, payload_digest, SubmissionDeadlineMiddleware,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RolloutState:
    topology: TopologyConfig
    rollout: RolloutServiceConfig
    scheduler: NodeScheduler
    pipeline: Pipeline
    manager: RolloutManager
    event_bus: EventBus


_state: RolloutState | None = None
_configured_topology_path: str | None = None


def configure_server(topology_path: str = "topology.yaml") -> None:
    global _configured_topology_path, _state
    _configured_topology_path = topology_path
    _state = None


def _build_scheduler(topology: TopologyConfig) -> NodeScheduler:
    rollout = topology.rollout
    mode, source = resolve_balancer_mode(rollout.balancer_mode)
    extra = resolve_projected_extra_admission(rollout.balancer_projected_extra_admission)
    logger.info(
        "Rollout balancer mode=%s source=%s projected_extra_admission=%s",
        mode,
        source,
        "max_init_workers" if extra is None else extra,
    )
    return NodeScheduler(
        bootstrap_nodes=topology.bootstrap_nodes,
        mode=mode,
        projected_extra_admission=extra,
    )


def _build_state(topology: TopologyConfig) -> RolloutState:
    rollout = topology.rollout
    scheduler = _build_scheduler(topology)
    event_bus = EventBus()
    pipeline = Pipeline(
        callback_url=f"{rollout.public_url}/callbacks/session_result",
        save_dir=rollout.save_dir,
        scheduler=scheduler,
        dispatch_poll_interval_seconds=rollout.dispatch_poll_interval_seconds,
        callback_grace_seconds=rollout.callback_grace_seconds,
        event_bus=event_bus,
    )
    manager = RolloutManager(pipeline=pipeline, scheduler=scheduler, event_bus=event_bus)
    return RolloutState(
        topology=topology,
        rollout=rollout,
        scheduler=scheduler,
        pipeline=pipeline,
        manager=manager,
        event_bus=event_bus,
    )


def get_state() -> RolloutState:
    global _state
    if _state is None:
        topology_path = _configured_topology_path or os.environ.get(
            "POLAR_TOPOLOGY",
            "topology.yaml",
        )
        _state = _build_state(TopologyConfig.load(topology_path))
    return _state


@asynccontextmanager
async def _lifespan(_: FastAPI):
    state = get_state()
    await state.pipeline.start()
    try:
        yield
    finally:
        await state.pipeline.close()


app = FastAPI(title="Polar Rollout", version="0.1.0", lifespan=_lifespan)
install_gzip_middleware(app)
app.add_middleware(SubmissionDeadlineMiddleware)


@app.get("/health")
async def health():
    state = get_state()
    return {"status": "ok", "nodes": len(state.scheduler.list_nodes())}


@app.post("/rollout/task/submit")
async def submit_task_async(request: TaskRequest):
    """Non-blocking task submission. Returns immediately with task_id.

    Poll ``GET /rollout/task/{task_id}`` until status becomes terminal.
    """
    state = get_state()
    _validate_task_transport(state, request)
    try:
        task_id = await state.manager.submit_task(request)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"task_id": task_id, "status": "running"}


def _validate_task_transport(state, request):
    if os.environ.get("POLAR_ROLLOUT_EPISODE_TRANSPORT", "0") == "1":
        from polar.rollout.bulk_server import validate_identity
        from polar.rollout.result_transport import BulkTransportError
        if request.num_samples > 1024:
            raise HTTPException(status_code=422, detail="Episode-v2 supports at most 1024 sessions/task")
        try:
            validate_identity(request.task_id, "validation", request.task_id)
        except BulkTransportError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if state.pipeline.save_dir is None:
            raise HTTPException(status_code=503, detail="Episode-v2 requires result persistence")


@app.post(SUBMIT_PATH)
async def submit_task_idempotent(request: TaskRequest, http_request: Request):
    """Versioned durable same-ID acceptance; never falls back to legacy submit."""
    state = get_state()
    _validate_task_transport(state, request)
    try:
        digest = payload_digest(await http_request.json())
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail="Invalid canonical submission payload") from exc
    if http_request.headers.get(DIGEST_HEADER) != digest:
        raise HTTPException(status_code=409, detail="Submission digest mismatch")
    try:
        task_id = await state.manager.submit_task(request, submission_digest=digest)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    status = state.manager.get_task_summary(task_id)
    return {"task_id": task_id, "status": status["status"],
            "request_digest": digest, "submission_protocol": 1, "durable": True}


@app.get("/rollout/task/{task_id}", response_model=TaskStatus)
async def get_task(task_id: str):
    if os.environ.get("POLAR_ROLLOUT_EPISODE_TRANSPORT", "0") == "1":
        raise HTTPException(
            status_code=409,
            detail="Episode-v2 enabled: use the manifest and isolated bulk service",
        )
    task = get_state().manager.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.get("/rollout/task/{task_id}/episodes")
async def get_task_episodes(task_id: str):
    if os.environ.get("POLAR_ROLLOUT_EPISODE_TRANSPORT", "0") != "1":
        raise HTTPException(status_code=404, detail="Episode-v2 is disabled")
    state = get_state()
    if state.pipeline.save_dir is None:
        raise HTTPException(status_code=503, detail="Episode-v2 requires result persistence")
    try:
        manifest = state.manager.get_episode_manifest(task_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return manifest


@app.get("/rollout/task/{task_id}/status")
async def get_task_summary(task_id: str):
    """Lightweight polling view; terminal results remain on the base route."""
    task = get_state().manager.get_task_summary(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.get("/rollout/status")
async def rollout_status():
    return get_state().manager.status()


@app.post("/nodes/register", response_model=GatewayNodeInfo)
async def register_node(request: NodeRegistrationRequest):
    return get_state().scheduler.register_node(request)


@app.post("/nodes/{node_id}/heartbeat", response_model=GatewayNodeInfo)
async def node_heartbeat(node_id: str, request: NodeHeartbeatRequest):
    try:
        return get_state().scheduler.heartbeat(node_id, metrics=request.metrics)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/nodes", response_model=list[GatewayNodeInfo])
async def list_nodes():
    return get_state().scheduler.list_nodes()


@app.get("/nodes/{node_id}", response_model=GatewayNodeInfo)
async def get_node(node_id: str):
    node = get_state().scheduler.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    return node


@app.delete("/nodes/{node_id}", response_model=GatewayNodeInfo)
async def drain_node(node_id: str):
    try:
        return get_state().scheduler.drain_node(node_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/callbacks/session_result")
async def session_result_callback(result: SessionResult):
    await get_state().pipeline.accept_callback_result(result)
    return {"status": "accepted"}


@app.get("/tasks")
async def list_tasks(
    status: str | None = Query(default=None),
    harness: str | None = Query(default=None),
    since: float | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
):
    """List tasks tracked in-memory by RolloutManager."""
    state = get_state()
    tasks = state.manager.list_tasks()
    if status:
        tasks = [t for t in tasks if t["status"] == status]
    if harness:
        tasks = [t for t in tasks if t.get("harness") == harness]
    if since is not None:
        tasks = [t for t in tasks if (t.get("updated_at") or 0) >= since]
    tasks.sort(key=lambda t: (t.get("updated_at") or 0), reverse=True)
    return {"tasks": tasks[:limit]}


@app.get("/tasks/{task_id}/sessions")
async def list_task_sessions(task_id: str):
    """Per-session summaries for a task currently in memory."""
    state = get_state()
    sessions = state.manager.list_sessions_for(task_id)
    if sessions is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, "sessions": sessions}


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


def serve(topology_path: str = "topology.yaml", *, log_level: str = "info") -> None:
    import uvicorn

    configure_server(topology_path)
    state = get_state()
    uvicorn.run(
        app,
        host=state.rollout.host,
        port=state.rollout.port,
        log_level=log_level,
    )


def main() -> None:
    serve(os.environ.get("POLAR_TOPOLOGY", "topology.yaml"))


if __name__ == "__main__":
    main()
