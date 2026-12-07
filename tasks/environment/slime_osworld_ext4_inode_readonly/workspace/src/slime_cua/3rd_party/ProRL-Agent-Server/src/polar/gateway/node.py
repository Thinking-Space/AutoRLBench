"""Gateway-node execution lifecycle for dispatched rollout sessions."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp

import httpx

from polar.gateway.dispatcher import (
    DispatcherSnapshot,
    ManagedSession,
    SessionDispatcher,
    SessionStage,
)
from polar.gateway.session import SessionRegistry
from polar.gateway.storage import SessionStore
from polar.agent.base import BaseHarness
from polar.agent.factory import create_harness
from polar.agent.models import AgentRunResult
from polar.platform.compression import encode_json_body
from polar.rollout.models import (
    NodeHeartbeatRequest,
    NodeRegistrationRequest,
    NodeStageMetrics,
    SessionDispatchRequest,
    SessionResult,
    SessionStatus,
)
from polar.rollout.logging_utils import short_metadata, shorten_text
from polar.rollout.timer import StageTimer
from polar.runtime.base import BaseRuntime
from polar.runtime.factory import create_runtime
from polar.runtime.models import ExecInput, RuntimeSpec
from polar.trajectory.builder.record_utils import build_trace_from_completion
from polar.trajectory.models import EvalResult, EvaluatorSpec, StrategySpec, Trace, Trajectory
from polar.trajectory.registry import StrategyRegistry

logger = logging.getLogger(__name__)


class GatewayExecutionTimeout(TimeoutError):
    """Raised when a gateway lifecycle stage exhausts its timeout budget."""

    def __init__(self, message: str, *, source: str | None = None) -> None:
        super().__init__(message)
        self.source = source or message


_DEFAULT_INIT_TIMEOUT_SECONDS = 600.0
_DEFAULT_SETUP_TIMEOUT_SECONDS = 120.0
_DEFAULT_RUN_POSTPROCESS_TIMEOUT_SECONDS = 120.0
_DEFAULT_BUILD_GRACE_SECONDS = 300.0
_DEFAULT_EVAL_GRACE_SECONDS = 300.0
_DEFAULT_EVAL_PREWARM_TIMEOUT_SECONDS = 600.0
_DEFAULT_POSTRUN_STEP_TIMEOUT_SECONDS = 120.0


class GatewayNodeManager:
    """Run the INIT/READY/RUN/POST_RUN lifecycle on one gateway node."""

    def __init__(
        self,
        *,
        node_id: str,
        gateway_url: str,
        max_init_workers: int,
        max_run_workers: int,
        max_postrun_workers: int,
        ready_buffer_target: int | None = None,
        storage: SessionStore,
        session_registry: SessionRegistry,
        builders: StrategyRegistry,
        evaluators: StrategyRegistry,
        default_runtime: RuntimeSpec | None = None,
        session_base_dir: str | None = None,
        rollout_server_url: str | None = None,
        heartbeat_interval_seconds: int = 30,
    ) -> None:
        self.node_id = node_id
        self.gateway_url = gateway_url.rstrip("/")
        self.max_init_workers = max_init_workers
        self.max_run_workers = max_run_workers
        self.max_postrun_workers = max_postrun_workers
        self.ready_buffer_target = (
            max_run_workers if ready_buffer_target is None else int(ready_buffer_target)
        )
        self.storage = storage
        self.session_registry = session_registry
        self.builders = builders
        self.evaluators = evaluators
        self.default_runtime = default_runtime
        self._session_base_dir = session_base_dir
        self._client = httpx.AsyncClient(timeout=30.0)
        self._dispatcher = SessionDispatcher(
            max_init_workers=max_init_workers,
            max_run_workers=max_run_workers,
            max_postrun_workers=max_postrun_workers,
        )
        self._dispatcher.on_init = self._handle_init
        self._dispatcher.on_run = self._handle_run
        self._dispatcher.on_postrun = self._handle_postrun
        self._dispatcher.on_stage_change = self._handle_dispatcher_stage_change

        self._rollout_server_url = rollout_server_url.rstrip("/") if rollout_server_url else None
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._control_client: httpx.AsyncClient | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await self._dispatcher.start()
        if self._rollout_server_url is not None:
            self._control_client = httpx.AsyncClient(
                base_url=self._rollout_server_url, timeout=15.0
            )
            await self._register_with_rollout_server()
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def close(self) -> None:
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            await asyncio.gather(self._heartbeat_task, return_exceptions=True)
            self._heartbeat_task = None
        if self._control_client is not None:
            await self._control_client.aclose()
            self._control_client = None
        await self._dispatcher.stop()
        await self._client.aclose()

    async def _register_with_rollout_server(self) -> None:
        if self._control_client is None:
            return
        try:
            response = await self._control_client.post(
                "/nodes/register",
                json=NodeRegistrationRequest(
                    node_id=self.node_id,
                    gateway_url=self.gateway_url,
                    max_init_workers=self.max_init_workers,
                    max_run_workers=self.max_run_workers,
                    max_postrun_workers=self.max_postrun_workers,
                    ready_buffer_target=self.ready_buffer_target,
                    heartbeat_interval_seconds=self._heartbeat_interval_seconds,
                ).model_dump(mode="json"),
            )
            response.raise_for_status()
        except Exception:
            logger.warning("Node registration failed", exc_info=True)

    async def _heartbeat_loop(self) -> None:
        assert self._control_client is not None
        while True:
            await asyncio.sleep(self._heartbeat_interval_seconds)
            try:
                metrics = await self.stage_metrics()
                response = await self._control_client.post(
                    f"/nodes/{self.node_id}/heartbeat",
                    json=NodeHeartbeatRequest(metrics=metrics).model_dump(mode="json"),
                )
                if response.status_code == 404:
                    await self._register_with_rollout_server()
                    continue
                response.raise_for_status()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Node heartbeat failed", exc_info=True)

    async def dispatch(self, request: SessionDispatchRequest) -> None:
        session_id = request.session_id
        if self.session_registry.get(session_id) is not None:
            raise ValueError(
                f"session {session_id} already exists; rollout session IDs are single-use"
            )

        session_dir: Path | None = None
        try:
            info = self.session_registry.register(
                session_id,
                task_id=request.task_id,
                registered=True,
                status=SessionStatus.REGISTERED,
                metadata=dict(request.metadata),
            )
            self.storage.ensure_session(
                info.session_id,
                model_requested=None,
                model_used=None,
                api_type=None,
                task_id=info.task_id,
                created_at=info.created_at.isoformat(),
                metadata=dict(request.metadata),
            )

            timer = StageTimer()
            timer.mark("dispatch", "started")
            session_dir = Path(
                mkdtemp(prefix=f"session-{session_id[:8]}-", dir=self._session_base_dir)
            )
            artifacts_dir = session_dir / "artifacts"
            artifacts_dir.mkdir()
            (session_dir / "logs" / "agent").mkdir(parents=True, exist_ok=True)
            await self._dispatcher.enqueue(
                ManagedSession(
                    request=request,
                    timer=timer,
                    session_dir=session_dir,
                    artifacts_dir=artifacts_dir,
                )
            )
            logger.info(
                "Gateway session registered node_id=%s task_id=%s session_id=%s "
                "status=%s metadata=%s",
                self.node_id,
                request.task_id,
                request.session_id,
                SessionStatus.REGISTERED,
                short_metadata(request.metadata),
            )
            logger.info(
                "Gateway session enqueued_init node_id=%s task_id=%s session_id=%s",
                self.node_id,
                request.task_id,
                request.session_id,
            )
        except Exception:
            self.storage.delete_session(session_id)
            self.session_registry.remove(session_id)
            if session_dir is not None:
                await self._remove_session_dir_best_effort(session_dir, session_id)
            raise

    async def cancel(self, session_id: str) -> bool:
        return await self._dispatcher.cancel(session_id)

    async def active_sessions(self) -> int:
        return await self._dispatcher.active_count()

    async def stage_metrics(self) -> NodeStageMetrics:
        snapshot = await self._dispatcher.snapshot()
        return self._snapshot_to_metrics(snapshot)

    def _handle_dispatcher_stage_change(self, managed: ManagedSession) -> None:
        status = {
            SessionStage.INIT: SessionStatus.INITIALIZING,
            SessionStage.READY: SessionStatus.READY,
            SessionStage.RUNNING: SessionStatus.RUNNING,
            SessionStage.POSTRUN: SessionStatus.POST_RUN,
        }.get(managed.stage)
        if status is not None:
            self.session_registry.set_status(managed.request.session_id, status)
            logger.info(
                "Gateway session stage node_id=%s task_id=%s session_id=%s "
                "stage=%s status=%s inflight=%s metadata=%s",
                self.node_id,
                managed.request.task_id,
                managed.request.session_id,
                managed.stage.value,
                status,
                managed.inflight,
                short_metadata(managed.request.metadata),
            )

    # ------------------------------------------------------------------
    # INIT stage
    # ------------------------------------------------------------------

    async def _handle_init(self, managed: ManagedSession) -> None:
        request = managed.request
        init_timeout = self._stage_timeout_seconds(
            request,
            metadata_key="init_timeout_seconds",
            env_key="POLAR_GATEWAY_INIT_TIMEOUT_SECONDS",
            default=_DEFAULT_INIT_TIMEOUT_SECONDS,
        )
        init_deadline = self._deadline_after(init_timeout)
        logger.info(
            "Gateway session init_timeout_started node_id=%s task_id=%s "
            "session_id=%s timeout_seconds=%.1f run_timeout_seconds=%.1f",
            self.node_id,
            request.task_id,
            request.session_id,
            init_timeout,
            request.remaining_timeout_seconds,
        )
        managed.timer.mark("init", "started")
        try:
            runtime_spec = self._resolve_runtime_spec(request)
            runtime = create_runtime(runtime_spec, request.session_id, managed.session_dir)
            managed.runtime = runtime
            await self._await_with_deadline(
                runtime.start(), init_deadline, timeout_source="init_timeout"
            )
            # Run ordered prepare actions
            await self._run_runtime_prepare(
                runtime,
                runtime_spec,
                request,
                managed,
                deadline=init_deadline,
                timeout_source="init_timeout",
            )
        except GatewayExecutionTimeout as exc:
            managed.final_result = self._timeout_result(
                request,
                managed.timer,
                str(exc),
                timeout_source=exc.source,
                evaluation_missing_reason="init_timeout",
            )
        except Exception as exc:
            if managed.cancel_requested:
                logger.info("Initialization cancelled for session %s", request.session_id)
            else:
                logger.exception("Initialization failed for session %s", request.session_id)
                managed.final_result = self._error_result(
                    request,
                    managed.timer,
                    f"runtime initialization failed: {exc}",
                )
        finally:
            managed.timer.mark("init", "finished")

    def _resolve_runtime_spec(self, request: SessionDispatchRequest) -> RuntimeSpec:
        spec = request.runtime or self.default_runtime
        if spec is None:
            raise RuntimeError(
                "no runtime configured: request has no runtime and gateway "
                "node has no default_runtime"
            )
        return spec

    async def _run_runtime_prepare(
        self,
        runtime: BaseRuntime,
        spec: RuntimeSpec,
        request: SessionDispatchRequest,
        managed: ManagedSession,
        *,
        actions: list | None = None,
        log_prefix: str = "prepare",
        deadline: float | None = None,
        timeout_source: str = "prepare_timeout",
    ) -> None:
        """Execute an ordered prepare action list (``spec.prepare`` by default)."""
        steps = actions if actions is not None else spec.prepare
        base_env = self._runtime_env(request, managed, runtime_override=runtime)
        for i, action in enumerate(steps):
            if managed.cancel_requested:
                return
            if action.type == "upload_file":
                await runtime.upload_file(action.source, action.target)
            elif action.type == "upload_dir":
                await runtime.upload_dir(action.source, action.target)
            elif action.type == "exec":
                merged_env = {**base_env, **(action.env or {})}
                effective_cwd = action.cwd or runtime.runtime_session_dir
                result = await runtime.exec(
                    action.command,
                    cwd=effective_cwd,
                    env=merged_env,
                    timeout_sec=self._remaining_deadline(deadline, timeout_source),
                )
                log_dir = managed.session_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                self._write_exec_log(
                    log_dir, f"{log_prefix}.{i:02d}", result.stdout, result.stderr
                )
                if result.return_code == -1:
                    raise GatewayExecutionTimeout(
                        f"{log_prefix} action {i} timed out",
                        source=timeout_source,
                    )
                if result.return_code != 0:
                    raise RuntimeError(
                        f"{log_prefix} action {i} failed with exit code {result.return_code}"
                    )

    # ------------------------------------------------------------------
    # RUN stage
    # ------------------------------------------------------------------

    async def _handle_run(self, managed: ManagedSession) -> None:
        request = managed.request
        if managed.final_result is not None or managed.cancel_requested:
            return
        managed.timer.mark("run", "started")

        harness: BaseHarness | None = None
        try:
            runtime = managed.runtime
            if runtime is None:
                raise RuntimeError("runtime is required for execution")

            self._start_eval_prewarm(managed)
            harness = self._resolve_agent_harness(request)

            # Setup
            setup_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="setup_timeout_seconds",
                env_key="POLAR_GATEWAY_SETUP_TIMEOUT_SECONDS",
                default=_DEFAULT_SETUP_TIMEOUT_SECONDS,
            )
            await self._await_with_timeout(
                harness.setup(runtime),
                setup_timeout,
                timeout_source="agent_setup_timeout",
            )

            # Run
            run_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="run_timeout_seconds",
                env_key="POLAR_GATEWAY_RUN_TIMEOUT_SECONDS",
                default=request.remaining_timeout_seconds,
            )
            run_deadline = self._deadline_after(run_timeout)
            steps = harness.run_steps(request.instruction)
            env = self._runtime_env(request, managed, include_agent_env=True)
            agent_result = await self._run_exec_inputs(
                runtime,
                steps,
                env,
                managed,
                deadline=run_deadline,
                timeout_source="agent_exec_timeout",
            )
            # The agent command has returned; any further /generate responses for
            # this session are late and must not be recorded while postprocess /
            # build / eval run.
            self.storage.mark_closed(request.session_id)

            # Postprocess always runs so harnesses can collect artifacts from
            # failed or timed-out agent runs before post-run evaluation.
            postprocess_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="run_postprocess_timeout_seconds",
                env_key="POLAR_GATEWAY_RUN_POSTPROCESS_TIMEOUT_SECONDS",
                default=_DEFAULT_RUN_POSTPROCESS_TIMEOUT_SECONDS,
            )
            await self._await_with_timeout(
                harness.postprocess(runtime, agent_result),
                postprocess_timeout,
                timeout_source="agent_postprocess_timeout",
            )
            managed.agent_result = agent_result

        except GatewayExecutionTimeout as exc:
            self.storage.mark_closed(request.session_id)
            # Don't set final_result — let _handle_postrun build a partial
            # trajectory from the completions captured so far.
            managed.agent_result = AgentRunResult(
                status="timeout",
                return_code=-1,
                error=str(exc),
                metadata={"timeout_source": exc.source},
            )
        except Exception as exc:
            self.storage.mark_closed(request.session_id)
            if managed.cancel_requested:
                logger.info("Agent execution cancelled for session %s", request.session_id)
            else:
                logger.exception("Agent execution failed for session %s", request.session_id)
                managed.final_result = self._error_result(
                    request,
                    managed.timer,
                    f"agent execution failed: {exc}",
                )
        finally:
            if harness is not None:
                managed.postrun_steps = harness.postrun_steps()
            managed.timer.mark("run", "finished")

    def _resolve_agent_harness(self, request: SessionDispatchRequest) -> BaseHarness:
        return create_harness(request.agent)

    async def _run_exec_inputs(
        self,
        runtime: BaseRuntime,
        steps: list[ExecInput],
        env: dict[str, str],
        managed: ManagedSession,
        *,
        deadline: float | None,
        timeout_source: str,
    ) -> AgentRunResult:
        """Execute a list of ExecInput steps and return an AgentRunResult."""
        log_dir = managed.session_dir / "logs" / "agent"
        log_dir.mkdir(parents=True, exist_ok=True)

        for i, step in enumerate(steps):
            if managed.cancel_requested:
                return AgentRunResult(
                    status="failed", return_code=-1, error="cancelled"
                )
            merged_env = {**env, **(step.env or {})}
            step_timeout = self._remaining_deadline(deadline, timeout_source)
            result = await runtime.exec(
                step.command,
                cwd=step.cwd,
                env=merged_env,
                timeout_sec=step_timeout,
            )
            self._write_exec_log(
                log_dir, f"step.{i:02d}", result.stdout, result.stderr
            )
            if result.return_code == -1:
                return AgentRunResult(
                    status="timeout",
                    return_code=-1,
                    error=f"step {i} timed out",
                    metadata={
                        **self._step_metadata(log_dir, i, managed),
                        "timeout_source": timeout_source,
                    },
                )
            if result.return_code != 0:
                # Surface the runtime's own stderr detail instead of only the generic
                # "step N exited with code M", and propagate a structured
                # `end_reason=<type>` (emitted by the OSWorld runtime) so downstream can
                # distinguish e.g. observation_error / empty_actions / exception.
                stderr_text = (result.stderr or "").strip()
                detail = stderr_text.splitlines()[0][:300] if stderr_text else ""
                match = re.search(r"end_reason=([A-Za-z_]+)", stderr_text)
                end_reason = match.group(1) if match else None
                return AgentRunResult(
                    status="failed",
                    return_code=result.return_code,
                    error=(
                        f"step {i} exited with code {result.return_code}"
                        + (f": {detail}" if detail else "")
                    ),
                    metadata={
                        **self._step_metadata(log_dir, i, managed),
                        **({"end_reason": end_reason} if end_reason else {}),
                    },
                )

        return AgentRunResult(
            status="completed",
            return_code=0,
            metadata=self._step_metadata(log_dir, len(steps) - 1, managed),
        )

    # ------------------------------------------------------------------
    # Evaluator runtime prewarm
    # ------------------------------------------------------------------

    def _start_eval_prewarm(self, managed: ManagedSession) -> None:
        """Spawn a background task to prewarm a fresh evaluator runtime."""
        request = managed.request
        if request.evaluator is None or not request.evaluator.refresh_runtime:
            return
        if managed.eval_prewarm_task is not None:
            return
        managed.eval_prewarm_task = asyncio.create_task(
            self._prepare_eval_runtime(managed)
        )

    async def _prepare_eval_runtime(
        self, managed: ManagedSession
    ) -> BaseRuntime | None:
        """Create and prepare a fresh runtime for the evaluator. Returns None on failure."""
        request = managed.request
        runtime_spec = self._resolve_runtime_spec(request)
        eval_session_dir = managed.session_dir / "eval_runtime"
        eval_artifacts_dir = eval_session_dir / "artifacts"
        eval_artifacts_dir.mkdir(parents=True, exist_ok=True)

        eval_runtime = create_runtime(
            runtime_spec, f"{request.session_id}-eval", eval_session_dir
        )
        try:
            prewarm_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="eval_prewarm_timeout_seconds",
                env_key="POLAR_GATEWAY_EVAL_PREWARM_TIMEOUT_SECONDS",
                default=_DEFAULT_EVAL_PREWARM_TIMEOUT_SECONDS,
            )
            prewarm_deadline = self._deadline_after(prewarm_timeout)
            await self._await_with_deadline(
                eval_runtime.start(),
                prewarm_deadline,
                timeout_source="eval_prewarm_timeout",
            )
            eval_actions = (
                runtime_spec.eval_prepare
                if runtime_spec.eval_prepare is not None
                else runtime_spec.prepare
            )
            await self._run_runtime_prepare(
                eval_runtime,
                runtime_spec,
                request,
                managed,
                actions=eval_actions,
                log_prefix="eval_prepare",
                deadline=prewarm_deadline,
                timeout_source="eval_prewarm_timeout",
            )
            return eval_runtime
        except asyncio.CancelledError:
            with suppress(Exception):
                await eval_runtime.stop()
            raise
        except Exception as exc:
            logger.warning(
                "Eval runtime prewarm failed for session %s: %s",
                request.session_id,
                exc,
            )
            with suppress(Exception):
                await eval_runtime.stop()
            return None

    async def _acquire_prepared_eval_runtime(
        self, managed: ManagedSession
    ) -> BaseRuntime | None:
        """Await the prewarm task and return its runtime, if any."""
        task = managed.eval_prewarm_task
        if task is None:
            return None
        try:
            timeout = self._stage_timeout_seconds(
                managed.request,
                metadata_key="eval_prewarm_timeout_seconds",
                env_key="POLAR_GATEWAY_EVAL_PREWARM_TIMEOUT_SECONDS",
                default=_DEFAULT_EVAL_PREWARM_TIMEOUT_SECONDS,
            )
            return await asyncio.wait_for(
                asyncio.shield(task), timeout=timeout
            )
        except asyncio.TimeoutError as exc:
            raise GatewayExecutionTimeout(
                "timed out waiting for a fresh evaluator runtime",
                source="eval_prewarm_timeout",
            ) from exc

    async def _drain_eval_prewarm_task(
        self, managed: ManagedSession
    ) -> BaseRuntime | None:
        """Resolve the prewarm task during teardown. Cancel if still running."""
        task = managed.eval_prewarm_task
        if task is None:
            return None
        if not task.done():
            task.cancel()
        try:
            return await task
        except (asyncio.CancelledError, Exception):
            return None

    # ------------------------------------------------------------------
    # POSTRUN stage
    # ------------------------------------------------------------------

    async def _handle_postrun(self, managed: ManagedSession) -> None:
        request = managed.request
        result: SessionResult | None = managed.final_result
        managed.timer.mark("postrun", "started")
        try:
            if result is None:
                if managed.cancel_requested:
                    result = self._cancelled_result(request, managed.timer)
                else:
                    result = await self._build_session_result(managed)
        except GatewayExecutionTimeout as exc:
            result = await self._best_effort_timeout_result(
                managed,
                str(exc),
                timeout_source=exc.source,
                evaluation_missing_reason="postrun_timeout_before_eval",
            )
        except Exception as exc:
            logger.exception("Post-run handling failed for session %s", request.session_id)
            error = f"post-run failed: {exc}"
            if self._raw_completion_count(request.session_id) > 0:
                trajectory = self._fallback_raw_completion_trajectory(
                    request,
                    error=error,
                    status="ERROR",
                    error_source="postrun_error",
                    evaluation_missing_reason="postrun_error",
                    fallback_reason=error,
                )
                result = SessionResult(
                    session_id=request.session_id,
                    task_id=request.task_id,
                    status="ERROR",
                    trajectory=trajectory,
                    timing=managed.timer.to_session_timing(),
                    node_id=self.node_id,
                    error=trajectory.error or error,
                    metadata=dict(request.metadata),
                )
            else:
                result = self._error_result(
                    request,
                    managed.timer,
                    error,
                    evaluation_missing_reason="postrun_error",
                )
        finally:
            managed.timer.mark("postrun", "finished")
            managed.timer.mark("teardown", "started")
            await self._run_postrun_steps(managed)
            stop_tasks = []
            eval_runtime = await self._drain_eval_prewarm_task(managed)
            if eval_runtime is not None:
                stop_tasks.append(
                    self._stop_runtime_best_effort(
                        eval_runtime, request.session_id, "eval runtime"
                    )
                )
            if managed.runtime is not None:
                stop_tasks.append(
                    self._stop_runtime_best_effort(
                        managed.runtime, request.session_id, "runtime"
                    )
                )
            if stop_tasks:
                await asyncio.gather(*stop_tasks, return_exceptions=True)
            managed.timer.mark("teardown", "finished")
            managed.timer.mark("return", "finished")

        if result is None:
            result = self._error_result(
                request,
                managed.timer,
                "post-run finished without producing a session result",
            )
        try:
            normalized = result.model_copy(
                update={
                    "timing": managed.timer.to_session_timing(),
                    "node_id": self.node_id,
                    "error": result.error or result.trajectory.error,
                }
            )
            logger.info(
                "Gateway session terminal node_id=%s task_id=%s session_id=%s "
                "status=%s error=%s metadata=%s",
                self.node_id,
                request.task_id,
                request.session_id,
                normalized.status,
                shorten_text(normalized.error),
                short_metadata(request.metadata),
            )
            self.session_registry.set_result(request.session_id, normalized)
            self.storage.delete_session(request.session_id)
            if await self._push_result(request.callback_url, normalized):
                # Rollout server has acked; free the heavy payload but keep
                # status/task_id visible for debugging via the polling endpoint.
                self.session_registry.clear_result_payload(request.session_id)
        finally:
            await self._remove_session_dir_best_effort(
                managed.session_dir, request.session_id
            )

    async def _build_session_result(self, managed: ManagedSession) -> SessionResult:
        request = managed.request
        agent_result = managed.agent_result
        if agent_result is None:
            return self._error_result(
                request,
                managed.timer,
                "session did not produce an agent result",
            )

        self.session_registry.set_status(request.session_id, SessionStatus.BUILDING)
        logger.info(
            "Gateway session stage node_id=%s task_id=%s session_id=%s "
            "stage=BUILDING status=%s metadata=%s",
            self.node_id,
            request.task_id,
            request.session_id,
            SessionStatus.BUILDING,
            short_metadata(request.metadata),
        )
        managed.timer.mark("build", "started")
        try:
            build_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="build_grace_seconds",
                env_key="POLAR_GATEWAY_BUILD_GRACE_SECONDS",
                default=_DEFAULT_BUILD_GRACE_SECONDS,
            )
            trajectory = await self._await_with_timeout(
                asyncio.to_thread(self._build_trajectory, request),
                build_timeout,
                timeout_source="postrun_build_timeout",
            )
        finally:
            managed.timer.mark("build", "finished")

        error = trajectory.error
        if agent_result.status == "timeout":
            timeout_source = str(
                (agent_result.metadata or {}).get("timeout_source")
                or "agent_exec_timeout"
            )
            trajectory = trajectory.model_copy(
                update={"status": "TIMEOUT", "error": agent_result.error or error}
            )
            trajectory = self._annotate_trajectory(
                trajectory,
                timeout_source=timeout_source,
                evaluation_missing_reason="evaluation_not_started",
                end_reason="agent_timeout",
            )
        elif agent_result.status == "failed":
            trajectory = trajectory.model_copy(
                update={"status": "ERROR", "error": agent_result.error or error}
            )
            trajectory = self._annotate_trajectory(
                trajectory,
                end_reason=(agent_result.metadata or {}).get("end_reason") or "exec_failed",
            )

        managed.timer.mark("eval", "started")
        try:
            if request.evaluator is not None:
                self.session_registry.set_status(request.session_id, SessionStatus.EVALUATING)
                logger.info(
                    "Gateway session stage node_id=%s task_id=%s session_id=%s "
                    "stage=EVALUATING status=%s metadata=%s",
                    self.node_id,
                    request.task_id,
                    request.session_id,
                    SessionStatus.EVALUATING,
                    short_metadata(request.metadata),
                )
                trajectory = await self._run_eval(
                    request,
                    trajectory,
                    agent_result=agent_result,
                    managed=managed,
                )
        except GatewayExecutionTimeout as exc:
            # Preserve the built trajectory even when eval times out.
            logger.warning("Eval timed out for session %s: %s", request.session_id, exc)
            trajectory = self._annotate_trajectory(
                trajectory,
                timeout_source=(
                    trajectory.metadata.get("timeout_source")
                    or exc.source
                ),
                evaluation_missing_reason=exc.source,
            )
            if trajectory.status not in ("TIMEOUT", "ERROR"):
                trajectory = trajectory.model_copy(
                    update={"status": "TIMEOUT", "error": f"eval timed out: {exc}"}
                )
        except Exception as exc:
            logger.exception("Eval failed for session %s", request.session_id)
            trajectory = self._annotate_trajectory(
                trajectory,
                evaluation_missing_reason="eval_error",
                evaluation_error=str(exc),
                end_reason=(trajectory.metadata or {}).get("end_reason") or "eval_error",
            )
            if trajectory.status == "TIMEOUT":
                # Preserve agent/runtime timeout as the terminal condition.
                if not trajectory.error:
                    trajectory = trajectory.model_copy(update={"error": str(exc)})
            else:
                trajectory = trajectory.model_copy(
                    update={"status": "ERROR", "error": f"evaluator failed: {exc}"}
                )
        finally:
            managed.timer.mark("eval", "finished")

        error = trajectory.error or error
        return SessionResult(
            session_id=request.session_id,
            task_id=request.task_id,
            status=trajectory.status,
            trajectory=trajectory,
            timing=managed.timer.to_session_timing(),
            node_id=self.node_id,
            error=error,
            metadata=dict(request.metadata),
        )

    def _build_trajectory(self, request: SessionDispatchRequest) -> Trajectory:
        completion_session = self.storage.load_completion_session(request.session_id)
        builder = self.builders.create(request.builder)
        result = builder.build(completion_session)
        if asyncio.iscoroutine(result):
            trajectory = asyncio.run(result)
        else:
            trajectory = result
        validated = Trajectory.model_validate(trajectory)
        return self._annotate_trajectory(
            validated,
            raw_completion_count=len(completion_session.completions),
            synthetic_result=False,
        )

    async def _run_eval(
        self,
        request: SessionDispatchRequest,
        trajectory: Trajectory,
        *,
        agent_result: AgentRunResult,
        managed: ManagedSession,
    ) -> Trajectory:
        evaluator_spec = request.evaluator
        if evaluator_spec is None:
            return trajectory

        live_runtime = managed.runtime
        if live_runtime is None:
            raise RuntimeError("runtime is required for evaluation")

        fresh_eval_runtime: BaseRuntime | None = None
        if evaluator_spec.refresh_runtime:
            fresh_eval_runtime = await self._acquire_prepared_eval_runtime(managed)
            if fresh_eval_runtime is None:
                eval_error = (
                    "refresh_runtime=true requires a fresh runtime: "
                    "eval runtime prewarm did not produce a usable runtime"
                )
                trajectory = self._annotate_trajectory(
                    trajectory,
                    evaluation_missing_reason="eval_runtime_unavailable",
                    evaluation_error=eval_error,
                )
                if trajectory.status == "TIMEOUT":
                    return trajectory
                return trajectory.model_copy(
                    update={"status": "ERROR", "error": eval_error}
                )

        # Convert EvaluatorSpec to StrategySpec for registry
        strategy_spec = StrategySpec(
            strategy=evaluator_spec.strategy,
            config=evaluator_spec.config,
        )

        try:
            evaluator = self.evaluators.create(strategy_spec)
            eval_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="eval_grace_seconds",
                env_key="POLAR_GATEWAY_EVAL_GRACE_SECONDS",
                default=_DEFAULT_EVAL_GRACE_SECONDS,
            )
            eval_result = await self._await_with_timeout(
                evaluator.evaluate(
                    trajectory,
                    session_id=request.session_id,
                    task_id=request.task_id,
                    session_dir=managed.session_dir,
                    artifacts_dir=managed.artifacts_dir,
                    agent_result=agent_result,
                    env=dict(evaluator_spec.env),
                    timeout_seconds=eval_timeout,
                    runtime=live_runtime,
                    fresh_eval_runtime=fresh_eval_runtime,
                    runtime_spec=request.runtime or self.default_runtime,
                    refresh_runtime=evaluator_spec.refresh_runtime,
                ),
                eval_timeout,
                timeout_source="eval_timeout",
            )
        except GatewayExecutionTimeout:
            raise
        except Exception as exc:
            logger.exception(
                "Evaluator %s failed for session %s",
                evaluator_spec.strategy,
                request.session_id,
            )
            trajectory = self._annotate_trajectory(
                trajectory,
                evaluation_missing_reason="eval_error",
                evaluation_error=str(exc),
                end_reason=(trajectory.metadata or {}).get("end_reason") or "eval_error",
            )
            if trajectory.status == "TIMEOUT":
                return trajectory
            return trajectory.model_copy(
                update={"status": "ERROR", "error": f"evaluator failed: {exc}"}
            )

        return self._merge_eval_result(trajectory, eval_result, evaluator_spec)

    @staticmethod
    def _merge_eval_result(
        trajectory: Trajectory,
        eval_result: EvalResult,
        evaluator_spec: EvaluatorSpec,
    ) -> Trajectory:
        """Apply rewards from EvalResult to trajectory traces."""
        traces = list(trajectory.traces)

        if eval_result.trace_rewards is not None:
            if len(eval_result.trace_rewards) != len(traces):
                eval_error = (
                    f"evaluator returned {len(eval_result.trace_rewards)} "
                    f"trace_rewards but trajectory has {len(traces)} traces"
                )
                trajectory = GatewayNodeManager._annotate_trajectory(
                    trajectory,
                    evaluation_missing_reason="eval_trace_reward_mismatch",
                    evaluation_error=eval_error,
                )
                if trajectory.status == "TIMEOUT":
                    return trajectory
                return trajectory.model_copy(
                    update={"status": "ERROR", "error": eval_error}
                )
            traces = [
                trace.model_copy(update={"reward": reward})
                for trace, reward in zip(traces, eval_result.trace_rewards)
            ]
        elif eval_result.outcome_reward is not None and traces:
            # Broadcast trajectory-level reward 
            traces = [
                trace.model_copy(update={"reward": eval_result.outcome_reward})
                for trace in traces
            ]

        eval_metadata = {
            "strategy": evaluator_spec.strategy,
            "outcome_reward": eval_result.outcome_reward,
            "trace_rewards": eval_result.trace_rewards,
            **eval_result.metadata,
        }
        metadata = {**trajectory.metadata, "evaluation": eval_metadata}
        metadata.pop("evaluation_missing_reason", None)
        return trajectory.model_copy(update={"traces": traces, "metadata": metadata})

    # ------------------------------------------------------------------
    # Environment and helpers
    # ------------------------------------------------------------------

    def _runtime_env(
        self,
        request: SessionDispatchRequest,
        managed: ManagedSession,
        *,
        include_agent_env: bool = False,
        runtime_override: BaseRuntime | None = None,
    ) -> dict[str, str]:
        runtime = runtime_override or managed.runtime
        if runtime is None:
            session_dir = str(managed.session_dir)
            artifacts_dir = str(managed.artifacts_dir)
            logs_dir = str(managed.session_dir / "logs")
            agent_log_dir = str(managed.session_dir / "logs" / "agent")
            runtime_env: dict[str, str] = {}
        else:
            session_dir = runtime.runtime_session_dir
            artifacts_dir = runtime.runtime_artifacts_dir
            logs_dir = runtime.runtime_logs_dir
            agent_log_dir = runtime.runtime_agent_log_dir
            runtime_env = dict(runtime.spec.env)
        agent_env = dict(request.agent.env) if include_agent_env else {}
        return {
            "ANTHROPIC_BASE_URL": self.gateway_url,
            "ANTHROPIC_API_KEY": request.session_id,
            "OPENAI_BASE_URL": f"{self.gateway_url.rstrip('/')}/v1",
            "OPENAI_API_KEY": request.session_id,
            "GOOGLE_API_URL": self.gateway_url,
            "GOOGLE_API_KEY": request.session_id,
            "SESSION_ID": request.session_id,
            "TASK_ID": request.task_id,
            "SESSION_DIR": session_dir,
            "ARTIFACTS_DIR": artifacts_dir,
            "LOGS_DIR": logs_dir,
            "AGENT_LOG_DIR": agent_log_dir,
            **{key: str(value) for key, value in runtime_env.items()},
            **{key: str(value) for key, value in agent_env.items()},
        }

    @staticmethod
    def _write_exec_log(
        log_dir: Path, prefix: str, stdout: str | None, stderr: str | None
    ) -> None:
        if stdout:
            (log_dir / f"{prefix}.stdout.log").write_text(stdout)
        if stderr:
            (log_dir / f"{prefix}.stderr.log").write_text(stderr)

    @staticmethod
    def _step_metadata(log_dir: Path, step_index: int, managed: ManagedSession) -> dict:
        return {
            "log_dir": str(log_dir),
            "last_step": step_index,
            "cwd": str(managed.session_dir),
        }

    async def _best_effort_timeout_result(
        self,
        managed: ManagedSession,
        error: str,
        *,
        timeout_source: str,
        evaluation_missing_reason: str,
    ) -> SessionResult:
        """Return a TIMEOUT result while preserving any already captured completions."""
        request = managed.request
        try:
            build_timeout = self._stage_timeout_seconds(
                request,
                metadata_key="build_grace_seconds",
                env_key="POLAR_GATEWAY_BUILD_GRACE_SECONDS",
                default=_DEFAULT_BUILD_GRACE_SECONDS,
            )
            trajectory = await self._await_with_timeout(
                asyncio.to_thread(self._build_trajectory, request),
                build_timeout,
                timeout_source=f"{timeout_source}_best_effort_build_timeout",
            )
            trajectory = trajectory.model_copy(
                update={"status": "TIMEOUT", "error": error or trajectory.error}
            )
            trajectory = self._annotate_trajectory(
                trajectory,
                timeout_source=timeout_source,
                evaluation_missing_reason=evaluation_missing_reason,
                synthetic_result=False,
                best_effort_timeout_result=True,
            )
            return SessionResult(
                session_id=request.session_id,
                task_id=request.task_id,
                status="TIMEOUT",
                trajectory=trajectory,
                timing=managed.timer.to_session_timing(),
                node_id=self.node_id,
                error=trajectory.error or error,
                metadata=dict(request.metadata),
            )
        except Exception as build_exc:
            logger.warning(
                "Best-effort timeout trajectory build failed for session %s: %s",
                request.session_id,
                build_exc,
                exc_info=True,
            )
            if self._raw_completion_count(request.session_id) > 0:
                trajectory = self._fallback_raw_completion_trajectory(
                    request,
                    error=error,
                    timeout_source=timeout_source,
                    evaluation_missing_reason=evaluation_missing_reason,
                    fallback_reason=f"builder_failed: {build_exc}",
                )
                return SessionResult(
                    session_id=request.session_id,
                    task_id=request.task_id,
                    status="TIMEOUT",
                    trajectory=trajectory,
                    timing=managed.timer.to_session_timing(),
                    node_id=self.node_id,
                    error=trajectory.error or error,
                    metadata=dict(request.metadata),
                )
            return self._timeout_result(
                request,
                managed.timer,
                error,
                timeout_source=timeout_source,
                evaluation_missing_reason=evaluation_missing_reason,
                synthetic_result=True,
            )

    def _fallback_raw_completion_trajectory(
        self,
        request: SessionDispatchRequest,
        *,
        error: str,
        status: str = "TIMEOUT",
        timeout_source: str | None = None,
        error_source: str | None = None,
        evaluation_missing_reason: str,
        fallback_reason: str,
    ) -> Trajectory:
        """Preserve raw completions when the configured builder cannot run.

        This is intentionally conservative for RL: traces are reconstructed with
        their token/logprob payloads when possible, but loss is fully masked
        because the task-specific builder did not get a chance to validate
        parser/format metadata.
        """
        completion_session = self.storage.load_completion_session(request.session_id)
        traces = []
        trace_build_errors: list[dict[str, str]] = []
        for completion in completion_session.completions:
            try:
                trace = build_trace_from_completion(completion)
                trace_metadata = {
                    **dict(trace.metadata or {}),
                    "completion_id": completion.completion_id,
                    "fallback_raw_completion_trace": True,
                    "format_broken": True,
                    "format_broken_reason": "best_effort_builder_failed",
                }
                trace = trace.model_copy(
                    update={
                        "loss_mask": [0] * len(trace.response_ids),
                        "metadata": trace_metadata,
                    }
                )
                traces.append(trace)
            except Exception as exc:
                trace_build_errors.append(
                    {
                        "completion_id": completion.completion_id,
                        "error": str(exc),
                    }
                )
                traces.append(
                    Trace(
                        metadata={
                            "completion_id": completion.completion_id,
                            "fallback_raw_completion_trace": True,
                            "fallback_trace_build_error": str(exc),
                            "format_broken": True,
                            "format_broken_reason": "best_effort_builder_failed",
                        }
                    )
                )

        metadata = {
            "builder": request.builder.strategy,
            "fallback_builder": "raw_completion_non_trainable",
            "fallback_reason": fallback_reason,
            "record_count": len(completion_session.completions),
            "raw_completion_count": len(completion_session.completions),
            "trace_count": len(traces),
            "evaluation_missing_reason": evaluation_missing_reason,
            "synthetic_result": False,
            "best_effort_result": True,
            "loss_mask_policy": "all_zero_due_to_builder_failure",
            "task_metadata": dict(request.metadata),
        }
        if status == "TIMEOUT":
            metadata["best_effort_timeout_result"] = True
        if timeout_source:
            metadata["timeout_source"] = timeout_source
        if error_source:
            metadata["error_source"] = error_source
        if trace_build_errors:
            metadata["trace_build_errors"] = trace_build_errors[:20]
            metadata["trace_build_error_count"] = len(trace_build_errors)

        return Trajectory(
            status=status,
            metadata=metadata,
            traces=traces,
            error=error or fallback_reason,
        )

    def _raw_completion_count(self, session_id: str) -> int:
        try:
            return len(self.storage.get_completions(session_id))
        except Exception:
            logger.debug("Failed to count completions for session %s", session_id, exc_info=True)
            return 0

    @staticmethod
    def _annotate_trajectory(trajectory: Trajectory, **metadata_updates) -> Trajectory:
        metadata = {**dict(trajectory.metadata or {})}
        for key, value in metadata_updates.items():
            if value is not None:
                metadata[key] = value
        return trajectory.model_copy(update={"metadata": metadata})

    def _error_result(
        self,
        request: SessionDispatchRequest,
        timer: StageTimer,
        error: str,
        *,
        synthetic_result: bool = True,
        evaluation_missing_reason: str | None = None,
    ) -> SessionResult:
        raw_completion_count = self._raw_completion_count(request.session_id)
        metadata = {
            "builder": request.builder.strategy,
            "record_count": 0,
            "raw_completion_count": raw_completion_count,
            "synthetic_result": synthetic_result,
            "task_metadata": dict(request.metadata),
        }
        if evaluation_missing_reason:
            metadata["evaluation_missing_reason"] = evaluation_missing_reason
        return SessionResult(
            session_id=request.session_id,
            task_id=request.task_id,
            status="ERROR",
            trajectory=Trajectory(
                status="ERROR",
                metadata=metadata,
                traces=[],
                error=error,
            ),
            timing=timer.to_session_timing(),
            node_id=self.node_id,
            error=error,
            metadata=dict(request.metadata),
        )

    def _timeout_result(
        self,
        request: SessionDispatchRequest,
        timer: StageTimer,
        error: str,
        *,
        timeout_source: str = "gateway_timeout",
        evaluation_missing_reason: str | None = None,
        synthetic_result: bool = True,
    ) -> SessionResult:
        raw_completion_count = self._raw_completion_count(request.session_id)
        metadata = {
            "builder": request.builder.strategy,
            "record_count": 0,
            "raw_completion_count": raw_completion_count,
            "timeout_source": timeout_source,
            "synthetic_result": synthetic_result,
            "task_metadata": dict(request.metadata),
        }
        if evaluation_missing_reason:
            metadata["evaluation_missing_reason"] = evaluation_missing_reason
        return SessionResult(
            session_id=request.session_id,
            task_id=request.task_id,
            status="TIMEOUT",
            trajectory=Trajectory(
                status="TIMEOUT",
                metadata=metadata,
                traces=[],
                error=error,
            ),
            timing=timer.to_session_timing(),
            node_id=self.node_id,
            error=error,
            metadata=dict(request.metadata),
        )

    def _cancelled_result(self, request: SessionDispatchRequest, timer: StageTimer) -> SessionResult:
        return self._error_result(request, timer, "session cancelled")

    async def _push_result(self, callback_url: str | None, result: SessionResult) -> bool:
        """POST the terminal result to the rollout server. Return True on success."""
        if not callback_url:
            return False
        try:
            body, headers = encode_json_body(result.model_dump(mode="json"))
            response = await self._client.post(callback_url, content=body, headers=headers)
            response.raise_for_status()
            return True
        except Exception:
            logger.warning(
                "Failed to deliver callback for session %s to %s",
                result.session_id,
                callback_url,
                exc_info=True,
            )
            return False

    @staticmethod
    def _snapshot_to_metrics(snapshot: DispatcherSnapshot) -> NodeStageMetrics:
        return NodeStageMetrics(
            init_queue_depth=snapshot.init_queue_depth,
            init_inflight=snapshot.init_inflight,
            ready_depth=snapshot.ready_depth,
            run_inflight=snapshot.run_inflight,
            postrun_queue_depth=snapshot.postrun_queue_depth,
            postrun_inflight=snapshot.postrun_inflight,
        )

    @staticmethod
    def _deadline_after(timeout_seconds: float | None) -> float | None:
        if timeout_seconds is None:
            return None
        return asyncio.get_running_loop().time() + max(0.001, float(timeout_seconds))

    def _stage_timeout_seconds(
        self,
        request: SessionDispatchRequest,
        *,
        metadata_key: str,
        env_key: str,
        default: float,
    ) -> float:
        value = None
        if isinstance(request.metadata, dict):
            value = request.metadata.get(metadata_key)
        if value in (None, "") and request.agent is not None:
            value = request.agent.settings.get(metadata_key)
        if value in (None, ""):
            value = os.environ.get(env_key)
        try:
            parsed = float(value) if value not in (None, "") else float(default)
        except (TypeError, ValueError):
            parsed = float(default)
        return max(0.001, parsed)

    @staticmethod
    def _remaining_deadline(deadline: float | None, timeout_source: str) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise GatewayExecutionTimeout(
                f"{timeout_source}: timeout expired",
                source=timeout_source,
            )
        return remaining

    async def _await_with_timeout(
        self,
        awaitable,
        timeout_seconds: float | None,
        *,
        timeout_source: str,
    ):
        try:
            if timeout_seconds is None:
                return await awaitable
            return await asyncio.wait_for(
                awaitable,
                timeout=max(0.001, float(timeout_seconds)),
            )
        except asyncio.TimeoutError as exc:
            raise GatewayExecutionTimeout(
                f"{timeout_source}: timeout expired",
                source=timeout_source,
            ) from exc

    async def _await_with_deadline(
        self,
        awaitable,
        deadline: float | None,
        *,
        timeout_source: str,
    ):
        return await self._await_with_timeout(
            awaitable,
            self._remaining_deadline(deadline, timeout_source),
            timeout_source=timeout_source,
        )

    async def _run_postrun_steps(self, managed: ManagedSession) -> None:
        if not managed.postrun_steps or managed.runtime is None:
            return
        log_dir = managed.session_dir / "logs" / "teardown"
        log_dir.mkdir(parents=True, exist_ok=True)
        env = self._runtime_env(managed.request, managed, include_agent_env=True)
        step_timeout = self._stage_timeout_seconds(
            managed.request,
            metadata_key="postrun_step_timeout_seconds",
            env_key="POLAR_GATEWAY_POSTRUN_STEP_TIMEOUT_SECONDS",
            default=_DEFAULT_POSTRUN_STEP_TIMEOUT_SECONDS,
        )
        for i, step in enumerate(managed.postrun_steps):
            try:
                merged_env = {**env, **(step.env or {})}
                result = await managed.runtime.exec(
                    step.command,
                    cwd=step.cwd,
                    env=merged_env,
                    timeout_sec=step_timeout,
                )
                self._write_exec_log(
                    log_dir,
                    f"step.{i:02d}",
                    result.stdout,
                    result.stderr,
                )
            except Exception:
                logger.debug(
                    "Teardown step failed for session %s",
                    managed.request.session_id,
                    exc_info=True,
                )

    async def _stop_runtime_best_effort(
        self,
        runtime: BaseRuntime,
        session_id: str,
        label: str,
    ) -> None:
        try:
            await runtime.stop()
        except Exception:
            logger.warning(
                "Failed to stop %s for session %s",
                label,
                session_id,
                exc_info=True,
            )

    async def _remove_session_dir_best_effort(
        self,
        session_dir: Path,
        session_id: str,
    ) -> None:
        try:
            await asyncio.to_thread(shutil.rmtree, session_dir)
        except FileNotFoundError:
            return
        except Exception:
            logger.warning(
                "Failed to remove session directory for session %s",
                session_id,
                exc_info=True,
            )
