"""Polar runtime plugin that owns one live OSWorld ``DesktopEnv`` session.

The normal Polar runtimes create a shell sandbox and then execute an agent
process inside it.  OSWorld is different: the expensive/important sandbox is the
OSWorld VM itself (created by the official Docker provider), and the Python
agent loop must keep the same ``DesktopEnv`` alive until evaluation.  This
runtime therefore:

* starts one official OSWorld ``DesktopEnv`` per Polar session;
* intercepts a small sentinel command emitted by :class:`OSWorldHarness`;
* runs the official ``Qwen3VLAgent.predict`` screenshot/action loop in a worker
  thread so the Polar gateway event loop can still serve the OpenAI-compatible
  proxy endpoint used by the agent; and
* leaves the VM live for :class:`OSWorldEvaluator`, which calls
  ``env.evaluate()`` on the same VM.

No Polar core fork is required; use it with ``runtime.import_path``.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as _dt
import errno
import importlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import traceback
import sys
import threading
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

from polar.runtime.base import BaseRuntime
from polar.runtime.models import ExecResult, RuntimeSpec
from slime_bridge.evaluation_gate import CONTRACT as EVALUATION_GATE_CONTRACT, success_receipt, failure_receipt

from .osworld_file_cache_mirror import mirror_env, rewrite_urls_in_obj
from .task_payload import DEFAULT_OSWORLD_MAX_STEPS, DEFAULT_GUI_ACTION_TIMEOUT_SECONDS, validate_gui_action_timeout

logger = logging.getLogger(__name__)

RUN_OSWORLD_AGENT_COMMAND = "__SLIME_CUA_RUN_OSWORLD_QWEN3VL_AGENT__"
DEFAULT_BASH_TIMEOUT_SECONDS = 180
DEFAULT_FORMAT_ERROR_RETRIES = 2


def _retry_alias_pair(options: dict, primary: str, legacy: str) -> tuple[int | None, int | None]:
    """Validate a canonical retry option and its read-only legacy alias."""
    def value(key: str) -> int | None:
        raw = options.get(key)
        if raw is None or isinstance(raw, str) and not raw.strip():
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, str)):
            raise ValueError(f"{key} must be a nonnegative integer")
        try:
            parsed = int(raw)
        except ValueError as exc:
            raise ValueError(f"{key} must be a nonnegative integer") from exc
        if parsed < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        return parsed
    new, old = value(primary), value(legacy)
    if new is not None and old is not None and new != old:
        raise ValueError(f"conflicting {primary} and legacy {legacy}")
    return new, old


def _format_retry_budget(exec_env: dict, kwargs: dict) -> int:
    """Resolve aliases at the entry boundary, preserving env-over-kwargs priority.

    Conflicting old/new spellings, including across the two inputs, fail closed.
    Two legacy-only inputs retain their historical environment override behavior.
    """
    en, eo = _retry_alias_pair(exec_env, "SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES",
                               "SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES")
    kn, ko = _retry_alias_pair(kwargs, "format_error_retries", "empty_action_retries")
    if any(n != o for n in (en, kn) if n is not None for o in (eo, ko) if o is not None):
        raise ValueError("conflicting format_error_retries and legacy empty_action_retries across inputs")
    return next((v for v in (en, eo, kn, ko) if v is not None), DEFAULT_FORMAT_ERROR_RETRIES)


def _duration_ms(started_ns: int, finished_ns: int | None = None) -> float:
    """Return a rounded duration from process-local monotonic timestamps."""
    if finished_ns is None:
        finished_ns = time.perf_counter_ns()
    return round(max(0, int(finished_ns) - int(started_ns)) / 1_000_000.0, 3)


def _validate_docker_vm_path(path_to_vm: Any) -> str | None:
    """Reject invalid explicit Docker VM paths before Docker can mask the error.

    Docker bind mounts create a directory when the host source path is missing.
    QEMU then starts without a usable qcow2 file and the caller sees only a long
    readiness timeout.  Validate an explicit path before container creation so
    the original configuration error is immediate and actionable.
    """

    if path_to_vm in (None, ""):
        return None
    path = Path(os.fspath(path_to_vm)).expanduser()
    try:
        stat_result = path.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "OSWorld Docker VM image does not exist; refusing a Docker bind mount "
            f"that would create a directory at {path}"
        ) from exc
    if not path.is_file():
        raise ValueError(
            "OSWorld Docker VM image must be a regular file; "
            f"got {path} ({path.stat().st_mode:o})"
        )
    if not os.access(path, os.R_OK):
        raise PermissionError(f"OSWorld Docker VM image is not readable: {path}")
    with path.open("rb") as image_file:
        magic = image_file.read(4)
    if magic != b"QFI\xfb":
        raise ValueError(
            "OSWorld Docker VM image is not a qcow2 file: "
            f"expected QFI\\xfb magic at {path}, got {magic!r}"
        )
    logger.info(
        "Validated OSWorld Docker VM image path=%s size_bytes=%d",
        path,
        stat_result.st_size,
    )
    return str(path)


class OSWorldAgentTimeout(TimeoutError):
    """Raised inside the synchronous GUI-agent loop on cooperative timeout."""


# Agent-loop terminations that are NOT a normal end of episode. These are reported to
# the gateway as a nonzero exit so the session is marked ERROR (alongside crashes and
# timeouts), while the partial trajectory is preserved. The specific cause travels in
# stderr as ``end_reason=<type>`` so downstream can tell them apart.
#   observation_error -> screenshot/VM observation unusable after retries (infra)
#   format_error      -> MAGE Hybrid response rejected after format retries
#   empty_actions     -> legacy other-agent zero-action termination
#                        (usually a truncated or degenerate generation)
#   exception         -> uncaught exception escaped the loop
ABNORMAL_END_REASONS = frozenset({"observation_error", "format_error", "empty_actions", "exception"})

# Artifact staging (see ``OSWorldRuntime._stage_artifacts_for_upload``).  The
# gateway deletes each session directory immediately after pushing the result, so
# per-step screenshots and ``traj.jsonl`` must be claimed during teardown.  The
# staging root defaults to the same filesystem the gateway uses for session
# directories (``mkdtemp`` with no ``dir=`` -> ``$TMPDIR``/``/tmp``) so the claim
# is an O(1) rename rather than a copy.
DEFAULT_ARTIFACT_STAGING_ROOT = "/tmp/osworld_artifact_staging"
ARTIFACT_STAGING_MAX_SESSIONS = 2000
ARTIFACT_STAGING_MIN_FREE_BYTES = 20 * 1024**3
ARTIFACT_STAGING_SENTINEL = ".ready"
ARTIFACT_STAGING_PARTIAL_PREFIX = ".partial-"

# ScaleCUA's public OSWorld RL task release ships generated judge functions in
# two standalone packages, ``verigen_getters`` and ``verigen_metrics``. Keep
# them outside the OSWorld checkout and register their public symbols at
# runtime, matching the released ScaleCUA environment worker. This avoids
# replacing the stock OSWorld getter/metric modules (which the generated
# functions also import and reuse).
_SCALECUA_SORTED_ASCENDING_METRIC = (
    "check_sorted_ascending__85a76f9ca092376f5f612fc019e6af39"
)
_SCALECUA_BOOKMARK_ACTIVE_GETTER = (
    "get_bookmark_and_active_tab__a0bd39d93c2a735cb19f1b8174d16ac1"
)
_SCALECUA_BOOKING_FORM_GETTER = (
    "get_booking_form_state__cf1c94ef66b2087660e9bbd9fc7c9d7e"
)


def _coerce_scalecua_numeric_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    value = value.strip()
    if not value:
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def _patch_scalecua_public_metrics(module: Any) -> None:
    """Apply the compatibility fix from ScaleCUA's public RL worker."""

    metric = getattr(module, _SCALECUA_SORTED_ASCENDING_METRIC, None)
    if metric is None or getattr(metric, "_slime_cua_scalecua_patched", False):
        return

    def check_sorted_ascending(result: Any, expected: Any, **options: Any) -> Any:
        if isinstance(result, dict):
            result = dict(result)
            result["values"] = [
                _coerce_scalecua_numeric_string(value)
                for value in result.get("values", [])
            ]
        if isinstance(expected, dict):
            expected = dict(expected)
            expected["expected_sorted"] = [
                _coerce_scalecua_numeric_string(value)
                for value in expected.get("expected_sorted", [])
            ]
        return metric(result, expected, **options)

    check_sorted_ascending.__name__ = _SCALECUA_SORTED_ASCENDING_METRIC
    check_sorted_ascending._slime_cua_scalecua_patched = True  # type: ignore[attr-defined]
    setattr(module, _SCALECUA_SORTED_ASCENDING_METRIC, check_sorted_ascending)


def _patch_scalecua_public_getters(module: Any) -> None:
    """Repair one generated getter that calls nonexistent controller methods."""

    original = getattr(module, _SCALECUA_BOOKMARK_ACTIVE_GETTER, None)
    if original is None or getattr(original, "_slime_cua_scalecua_patched", False):
        return

    def get_bookmark_and_active_tab(env: Any, config: dict[str, Any]) -> dict[str, Any]:
        from desktop_env.evaluators.getters.chrome import (
            get_active_url_from_accessTree,
            get_bookmarks,
        )

        roots = get_bookmarks(env, config or {})
        bookmark_urls: list[str] = []
        if isinstance(roots, dict):
            bar = roots.get("bookmark_bar", {})
            children = bar.get("children", []) if isinstance(bar, dict) else []
            bookmark_urls = [
                str(child["url"])
                for child in children
                if isinstance(child, dict) and child.get("url")
            ]
        active_url = get_active_url_from_accessTree(
            env,
            {"goto_prefix": "https://"},
        )
        return {
            "bookmark_urls": bookmark_urls,
            "active_url": str(active_url or ""),
        }

    get_bookmark_and_active_tab.__name__ = _SCALECUA_BOOKMARK_ACTIVE_GETTER
    get_bookmark_and_active_tab._slime_cua_scalecua_patched = True  # type: ignore[attr-defined]
    setattr(module, _SCALECUA_BOOKMARK_ACTIVE_GETTER, get_bookmark_and_active_tab)

    booking_original = getattr(module, _SCALECUA_BOOKING_FORM_GETTER, None)
    if booking_original is not None and not getattr(
        booking_original, "_slime_cua_scalecua_patched", False
    ):

        def get_booking_form_state(env: Any, config: dict[str, Any]) -> dict[str, Any]:
            from playwright.sync_api import sync_playwright

            active_url = ""
            name = ""
            mail = ""
            remote = f"http://{env.vm_ip}:{env.chromium_port}"
            with sync_playwright() as playwright:
                browser = playwright.chromium.connect_over_cdp(remote)
                try:
                    pages = [
                        page
                        for context in browser.contexts
                        for page in context.pages
                        if not page.is_closed()
                    ]
                    page = next(
                        (
                            candidate
                            for candidate in reversed(pages)
                            if "mbta.com" in candidate.url
                            or "outlook.office365.com" in candidate.url
                        ),
                        pages[-1] if pages else None,
                    )
                    if page is not None:
                        active_url = page.url
                        form = page.evaluate(
                            """
                            () => {
                              const byXpath = (xpath) => document.evaluate(
                                xpath, document, null,
                                XPathResult.FIRST_ORDERED_NODE_TYPE, null
                              ).singleNodeValue;
                              const name = byXpath('/html/body/div[2]/div/form/div[7]/div/div/div[1]/input[1]');
                              const mail = byXpath('/html/body/div[2]/div/form/div[7]/div/div/div[1]/input[2]');
                              return {name: name ? name.value : '', mail: mail ? mail.value : ''};
                            }
                            """
                        )
                        if isinstance(form, dict):
                            name = str(form.get("name") or "")
                            mail = str(form.get("mail") or "")
                finally:
                    browser.close()
            return {"url": active_url, "name": name, "mail": mail}

        get_booking_form_state.__name__ = _SCALECUA_BOOKING_FORM_GETTER
        get_booking_form_state._slime_cua_scalecua_patched = True  # type: ignore[attr-defined]
        setattr(module, _SCALECUA_BOOKING_FORM_GETTER, get_booking_form_state)


def _patch_python_pptx_strikethrough() -> None:
    """Expose generated ScaleCUA's expected Font.strikethrough reader.

    ``python-pptx`` 1.0.2 exposes the underlying DrawingML ``strike``
    attribute but has no public strikethrough property. Four released getters
    use that property name. Keep their scoring logic intact by adding a
    read-only compatibility property backed by ``a:rPr/@strike``.
    """

    try:
        from pptx.text.text import Font
    except ImportError:
        return
    if hasattr(Font, "strikethrough"):
        return

    def strikethrough(font: Any) -> bool:
        return str(font._rPr.get("strike") or "") in {  # type: ignore[attr-defined]
            "sngStrike",
            "dblStrike",
        }

    Font.strikethrough = property(strikethrough)  # type: ignore[attr-defined]


def _patch_python_docx_line_spacing() -> None:
    """Alias the generated getter's obsolete enum member spelling."""

    try:
        from docx.enum.text import WD_LINE_SPACING
    except ImportError:
        return
    if not hasattr(WD_LINE_SPACING, "ONE_POINT_FIVE_LINES"):
        WD_LINE_SPACING.ONE_POINT_FIVE_LINES = (  # type: ignore[attr-defined]
            WD_LINE_SPACING.ONE_POINT_FIVE
        )


def _patch_python_controller_run_command() -> None:
    """Provide the simple command helper expected by two generated getters."""

    try:
        from desktop_env.controllers.python import PythonController
    except ImportError:
        return
    if hasattr(PythonController, "run_command"):
        return

    def run_command(controller: Any, command: Any) -> Any:
        if isinstance(command, (list, tuple)):
            import shlex

            script = shlex.join(str(item) for item in command)
        else:
            script = str(command)
        return controller.run_bash_script(script, timeout=30)

    PythonController.run_command = run_command  # type: ignore[attr-defined]


def _register_osworld_judge_functions(judge_functions_path: Any) -> dict[str, int]:
    """Register an external ScaleCUA judge bundle without replacing OSWorld.

    The directory must directly contain the ``verigen_getters`` and
    ``verigen_metrics`` packages from the ScaleCUA dataset. Registration is
    idempotent and imports remain protected by Python's import lock.
    """

    path = Path(os.path.expanduser(os.fspath(judge_functions_path))).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"OSWorld judge-functions directory not found: {path}")
    for package in ("verigen_getters", "verigen_metrics"):
        if not (path / package / "__init__.py").is_file():
            raise FileNotFoundError(
                f"OSWorld judge-functions package not found: {path / package}"
            )

    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

    from desktop_env.evaluators import getters, metrics

    _patch_python_pptx_strikethrough()
    _patch_python_docx_line_spacing()
    _patch_python_controller_run_command()

    registered: dict[str, int] = {}
    for module_name, target_module in (
        ("verigen_getters", getters),
        ("verigen_metrics", metrics),
    ):
        module = importlib.import_module(module_name)
        module_file = Path(str(getattr(module, "__file__", ""))).resolve()
        if path not in module_file.parents:
            raise ImportError(
                f"{module_name} resolved outside configured judge bundle: {module_file}"
            )
        if module_name == "verigen_metrics":
            _patch_scalecua_public_metrics(module)
        elif module_name == "verigen_getters":
            _patch_scalecua_public_getters(module)
        exported_names = tuple(getattr(module, "__all__", ()))
        if not exported_names:
            raise ImportError(f"{module_name} does not define __all__")
        registered_count = 0
        for name in exported_names:
            # ScaleCUA's generated bundle also exports a few names already
            # implemented by stock OSWorld.  Replacing stock ``get_vm_file``
            # drops its ``multi``/``gives`` handling and silently scores legacy
            # tasks as zero.  Preserve any symbol whose current implementation
            # comes from the stock evaluator package; generated-only symbols
            # are still registered normally.
            current = getattr(target_module, name, None)
            current_module = str(getattr(current, "__module__", ""))
            if current is not None and current_module.startswith(
                "desktop_env.evaluators."
            ):
                continue
            setattr(target_module, name, getattr(module, name))
            registered_count += 1
        registered[module_name] = registered_count

    logger.info(
        "Registered external OSWorld judge functions path=%s getters=%d metrics=%d",
        path,
        registered["verigen_getters"],
        registered["verigen_metrics"],
    )
    return registered


class OSWorldRuntime(BaseRuntime):
    """Long-lived OSWorld runtime for one Polar rollout session.

    ``RuntimeSpec.kwargs`` accepts the following keys (all optional unless
    noted):

    ``task_config`` / ``task_config_path``
        OSWorld task JSON.  One of these is required for real rollout.
    ``osworld_repo``
        Path to the official/custom OSWorld checkout.  Defaults to
        ``$OSWORLD_REPO`` or this repository's checked-in
        ``3rd_party/Custom-OSWorld-Verified`` clone. An explicitly configured
        path is validated without silently falling back.
    ``path_to_vm``
        Path to ``Ubuntu.qcow2`` on the CPU node.  If omitted, OSWorld's Docker
        manager will download/use its default ``./docker_vm_data``.
    ``provider_name`` / ``headless`` / ``screen_width`` / ``screen_height``
        Passed to ``DesktopEnv``.  Defaults are Docker, headless, 1920x1080.
    ``initial_wait_seconds`` / ``sleep_after_execution`` / ``eval_wait_seconds``
        Timing knobs for stable VM startup/action/evaluation.
    ``bash_timeout_seconds``
        Per-command hybrid Bash execution budget; default 180 seconds.
    ``format_error_retries``
        MAGE Hybrid: extra generations after failed format validation; default 2
        (3 attempts total). No actions from a rejected response are executed.
        ``empty_action_retries`` is a legacy input alias; conflicting aliases fail.
        Other agents retain their existing empty-action-only retry behavior.
        This does not change HTTP transport or observation recovery retries.
    ``record_video``
        Whether to call OSWorld's recording hooks.  Default false for rollout
        throughput and smaller artifacts.
    ``judge_functions_path``
        Optional directory containing ScaleCUA's public ``verigen_getters``
        and ``verigen_metrics`` packages. Their exported symbols are added to
        the stock OSWorld evaluator modules without replacing those modules.
    """

    # Evaluator opt-in fails closed against an older runtime without this producer.
    evaluation_gate_contract = EVALUATION_GATE_CONTRACT

    def __init__(self, spec: RuntimeSpec, session_id: str, session_dir: Path) -> None:
        super().__init__(spec, session_id, session_dir)
        self.kwargs = dict(spec.kwargs or {})
        self._install_file_cache_mirror_env(spec.env)
        self.osworld_repo = _resolve_osworld_repo(self.kwargs.get("osworld_repo"))
        self.task_config = self._load_task_config()
        self.env_obj: Any | None = None
        self.last_score: float | None = None
        self.last_agent_summary: dict[str, Any] | None = None
        self.last_agent_error: dict[str, Any] | None = None
        self._cancel_requested = False
        self._cancel_event = threading.Event()
        self._agent_deadline_monotonic: float | None = None
        self._current_step_deadline_monotonic: float | None = None
        self._active_shell: asyncio.subprocess.Process | None = None

    @property
    def runtime_id(self) -> str:
        return f"osworld:{self.session_id}"

    async def start(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.session_dir / "logs" / "agent").mkdir(parents=True, exist_ok=True)
        (self.session_dir / "logs" / "eval").mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._start_desktop_env)

    async def stop(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._cancel_requested = True
        self._cancel_event.set()
        env = self.env_obj
        self.env_obj = None
        if env is not None:
            await asyncio.to_thread(_safe_close_env, env)
        await asyncio.to_thread(self._stage_artifacts_for_upload)

    async def cancel(self) -> None:
        self._cancel_requested = True
        self._cancel_event.set()
        if self._active_shell is not None and self._active_shell.returncode is None:
            self._active_shell.kill()
            with contextlib.suppress(ProcessLookupError):
                await self._active_shell.wait()
        await self.stop()

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        if command.strip() == RUN_OSWORLD_AGENT_COMMAND:
            return await self._run_agent_exec(env or {}, timeout_sec=timeout_sec)
        return await self._run_shell(command, cwd=cwd, env=env, timeout_sec=timeout_sec)

    async def upload_file(self, local_path: str, remote_path: str) -> None:
        target = self._runtime_to_host(remote_path)
        if target is None:
            raise ValueError(f"OSWorldRuntime only supports /polar/session paths: {remote_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, target)

    async def upload_dir(self, local_path: str, remote_path: str) -> None:
        target = self._runtime_to_host(remote_path)
        if target is None:
            raise ValueError(f"OSWorldRuntime only supports /polar/session paths: {remote_path}")
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(local_path, target)

    async def download_file(self, remote_path: str, local_path: str) -> None:
        source = self._runtime_to_host(remote_path)
        if source is None or not source.exists():
            raise FileNotFoundError(remote_path)
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, local_path)

    async def download_dir(self, remote_path: str, local_path: str) -> None:
        source = self._runtime_to_host(remote_path)
        if source is None or not source.exists():
            raise FileNotFoundError(remote_path)
        dest = Path(local_path)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)

    async def evaluate_current_task(self, wait_seconds: float | None = None) -> float:
        """Evaluate the still-live OSWorld VM with the official evaluator."""
        if self.last_score is not None:
            return self.last_score
        env = self.env_obj
        if env is None:
            raise RuntimeError("OSWorld DesktopEnv is not running")
        wait = (
            float(wait_seconds)
            if wait_seconds is not None
            else float(self.kwargs.get("eval_wait_seconds", 20.0))
        )
        score = await asyncio.to_thread(self._evaluate_sync, wait)
        return score

    # ------------------------------------------------------------------
    # Runtime internals
    # ------------------------------------------------------------------

    def _stage_artifacts_for_upload(self) -> None:
        """Claim this session's artifacts before the gateway deletes them.

        ``polar.gateway.node`` unconditionally ``shutil.rmtree``s the whole
        session directory in a ``finally:`` block right after the result is
        pushed, so the per-step screenshots and ``traj.jsonl`` written by the
        agent loop never survive.  ``stop()`` runs inside the gateway's teardown
        ``finally:``, before that deletion, which makes it the one point where the
        artifacts can still be rescued on every terminal path (success, error,
        timeout and cancel alike).

        The claim is a same-filesystem ``os.rename`` so teardown latency stays
        flat; a separate drain daemon
        (``scripts/polar/osworld_artifact_uploader.sh``) converts and uploads the
        staged payload.  The ``.ready`` sentinel is written *after* the rename and
        replaced atomically, so the daemon can never observe a partial payload.

        Every failure here is swallowed: losing artifacts must never fail an
        evaluation session.
        """
        try:
            enabled = _as_bool(
                os.environ.get("SLIME_CUA_OSWORLD_ARTIFACT_UPLOAD"),
                bool(self.kwargs.get("artifact_upload_enabled", True)),
            )
            if not enabled:
                return
            if self.session_dir.name == "eval_runtime":
                # The evaluator's throwaway runtime reuses this class but never
                # runs the agent loop, so it carries no artifacts worth staging.
                return
            source = self.artifacts_dir
            if not source.is_dir():
                return
            source_files, source_bytes = _dir_file_stats(source)
            if source_files == 0:
                return

            staging_root = Path(
                str(
                    self.kwargs.get("artifact_upload_staging_root")
                    or os.environ.get("SLIME_CUA_OSWORLD_ARTIFACT_STAGING_ROOT")
                    or DEFAULT_ARTIFACT_STAGING_ROOT
                )
            )
            staging_root.mkdir(parents=True, exist_ok=True)
            if not self._staging_has_headroom(staging_root):
                return

            slug = re.sub(r"[^A-Za-z0-9._-]", "_", self.session_id)[:96] or "session"
            final = staging_root / slug
            if final.exists():
                final = staging_root / f"{slug}-{os.getpid()}-{int(time.time())}"
            # Build under a .partial- name and publish with a single rename, so a
            # crash between the payload move and the sentinel write can never leave
            # a published directory that is missing either half.  Never reuse (and
            # never delete) an existing .partial- entry: it may be a complete claim
            # from an earlier crash that the uploader can still recover.
            target = staging_root / f"{ARTIFACT_STAGING_PARTIAL_PREFIX}{final.name}"
            if target.exists():
                target = staging_root / (
                    f"{ARTIFACT_STAGING_PARTIAL_PREFIX}{final.name}"
                    f"-{os.getpid()}-{int(time.time())}"
                )
            target.mkdir(parents=True)
            payload = target / "payload"
            try:
                os.rename(source, payload)
            except OSError as exc:
                if getattr(exc, "errno", None) != errno.EXDEV:
                    raise
                logger.warning(
                    "OSWorld artifact staging root %s is on a different filesystem "
                    "than %s; falling back to copy (slower teardown)",
                    staging_root,
                    source,
                )
                shutil.copytree(source, payload)
            # Keep the directory present for any late writer; the gateway removes
            # it with the rest of the session tree moments later.
            with contextlib.suppress(OSError):
                source.mkdir(parents=True, exist_ok=True)

            summary = self.last_agent_summary or {}
            sentinel = {
                "schema_version": 1,
                "session_id": self.session_id,
                "task_id": self.kwargs.get("artifact_upload_task_id") or "",
                "batch_id": self.kwargs.get("artifact_upload_batch_id") or "",
                "osworld_task_id": (
                    (self.task_config or {}).get("new_id")
                    or (self.task_config or {}).get("id")
                    or ""
                ),
                "osworld_source_task_id": (self.task_config or {}).get("id") or "",
                "host_label": socket.gethostname().split(".")[0],
                "staged_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "end_reason": summary.get("end_reason"),
                "steps": summary.get("steps"),
                "score": self.last_score,
                "source_files": source_files,
                "source_bytes": source_bytes,
                # The uploader keeps the on-disk format when the agent fed the
                # model PNG; re-encoding to JPEG would then be a lossy rewrite of
                # the only surviving original.
                "image_output_format": str(
                    self.kwargs.get("image_output_format", "JPEG")
                ).upper(),
                "image_max_long_side": self.kwargs.get("image_max_long_side"),
            }
            tmp_sentinel = target / f"{ARTIFACT_STAGING_SENTINEL}.tmp"
            tmp_sentinel.write_text(
                json.dumps(sentinel, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp_sentinel, target / ARTIFACT_STAGING_SENTINEL)
            os.rename(target, final)
            logger.info(
                "OSWorld artifacts staged session=%s dir=%s files=%d bytes=%d",
                self.session_id,
                final,
                source_files,
                source_bytes,
            )
        except Exception:
            logger.warning(
                "OSWorld artifact staging failed for session %s",
                self.session_id,
                exc_info=True,
            )

    def _staging_has_headroom(self, staging_root: Path) -> bool:
        """Refuse to claim more artifacts than the staging filesystem can hold.

        Disk exhaustion on a CPU gateway corrupts running OSWorld sessions, so
        backpressure here is deliberately conservative: drop the artifacts rather
        than risk the evaluation.
        """
        max_sessions = _first_positive_int(
            os.environ.get("SLIME_CUA_OSWORLD_ARTIFACT_MAX_STAGED"),
            self.kwargs.get("artifact_upload_max_staged_sessions"),
            default=ARTIFACT_STAGING_MAX_SESSIONS,
        )
        staged = 0
        with os.scandir(staging_root) as entries:
            for entry in entries:
                if entry.is_dir() and entry.name != "failed":
                    staged += 1
                    if staged >= max_sessions:
                        break
        if staged >= max_sessions:
            logger.warning(
                "OSWorld artifact staging backlog at %d sessions in %s; dropping "
                "artifacts for session %s (is the upload daemon running?)",
                staged,
                staging_root,
                self.session_id,
            )
            return False

        min_free = _first_positive_int(
            os.environ.get("SLIME_CUA_OSWORLD_ARTIFACT_MIN_FREE_BYTES"),
            self.kwargs.get("artifact_upload_min_free_bytes"),
            default=ARTIFACT_STAGING_MIN_FREE_BYTES,
        )
        stat = os.statvfs(staging_root)
        free_bytes = stat.f_bavail * stat.f_frsize
        if free_bytes < min_free:
            logger.warning(
                "OSWorld artifact staging filesystem %s has %d bytes free (< %d); "
                "dropping artifacts for session %s",
                staging_root,
                free_bytes,
                min_free,
                self.session_id,
            )
            return False
        return True

    def _load_task_config(self) -> dict[str, Any] | None:
        if isinstance(self.kwargs.get("task_config"), dict):
            return rewrite_urls_in_obj(dict(self.kwargs["task_config"]))
        task_path = self.kwargs.get("task_config_path")
        if task_path:
            with open(os.path.expanduser(str(task_path)), "r", encoding="utf-8") as f:
                return rewrite_urls_in_obj(json.load(f))
        return None

    @staticmethod
    def _install_file_cache_mirror_env(env: dict[str, str] | None) -> None:
        """Expose RuntimeSpec mirror vars to OSWorld setup/evaluator helpers.

        The Custom-OSWorld setup/evaluation download code reads mirror settings
        from ``os.environ``. Polar stores per-session environment on
        ``RuntimeSpec.env`` instead, so copy only these mirror variables into
        the process environment before DesktopEnv is created.
        """

        # RuntimeSpec.env is the per-session source of truth.  ``setdefault``
        # kept an expired SAS inherited by the long-lived Gateway process and
        # silently ignored a refreshed token supplied by new eval submissions.
        # All concurrent sessions in one deployment use the same mirror
        # credentials, so replace these narrowly scoped variables explicitly.
        for key, value in mirror_env(env).items():
            os.environ[key] = value

    def _runtime_to_host(self, runtime_path: str | None) -> Path | None:
        if runtime_path is None:
            return None
        return self.resolve_host_path(runtime_path)

    def _start_desktop_env(self) -> None:
        self._ensure_osworld_on_path()
        judge_functions_path = self.kwargs.get("judge_functions_path")
        if judge_functions_path not in (None, ""):
            _register_osworld_judge_functions(judge_functions_path)
        from desktop_env.desktop_env import DesktopEnv

        screen_width = int(self.kwargs.get("screen_width", 1920))
        screen_height = int(self.kwargs.get("screen_height", 1080))
        provider_name = str(self.kwargs.get("provider_name", "docker"))
        region = self.kwargs.get("region")
        path_to_vm = self.kwargs.get("path_to_vm")
        if provider_name.lower() == "docker":
            path_to_vm = _validate_docker_vm_path(path_to_vm)
        snapshot_name = str(self.kwargs.get("snapshot_name", "init_state"))
        os_type = str(self.kwargs.get("os_type", "Ubuntu"))
        client_password = str(self.kwargs.get("client_password", ""))

        logger.info(
            "Starting OSWorld DesktopEnv session=%s provider=%s osworld_repo=%s",
            self.session_id,
            provider_name,
            self.osworld_repo,
        )
        self.env_obj = DesktopEnv(
            provider_name=provider_name,
            region=region,
            path_to_vm=path_to_vm,
            snapshot_name=snapshot_name,
            action_space=str(self.kwargs.get("action_space", "pyautogui")),
            cache_dir=str(self._resolve_session_path(self.kwargs.get("cache_dir"), "cache")),
            screen_size=(screen_width, screen_height),
            headless=bool(self.kwargs.get("headless", True)),
            require_a11y_tree=bool(self.kwargs.get("require_a11y_tree", False)),
            require_terminal=bool(self.kwargs.get("require_terminal", False)),
            os_type=os_type,
            enable_proxy=bool(self.kwargs.get("enable_proxy", False)),
            client_password=client_password,
        )

    async def _run_agent_exec(
        self,
        exec_env: dict[str, str],
        *,
        timeout_sec: float | None,
    ) -> ExecResult:
        self._cancel_requested = False
        self._cancel_event.clear()
        self._agent_deadline_monotonic = (
            time.monotonic() + float(timeout_sec)
            if timeout_sec is not None
            else None
        )
        safety_timeout = (
            None
            if timeout_sec is None
            else max(1.0, float(timeout_sec) + min(60.0, max(5.0, float(timeout_sec) * 0.1)))
        )
        try:
            agent_thread = asyncio.to_thread(
                self._run_agent_loop_sync,
                exec_env,
                self._agent_deadline_monotonic,
            )
            if safety_timeout is None:
                summary = await agent_thread
            else:
                summary = await asyncio.wait_for(agent_thread, timeout=safety_timeout)
            stdout = json.dumps(summary, ensure_ascii=False, indent=2)
            end_reason = str((summary or {}).get("end_reason") or "")
            if end_reason in ABNORMAL_END_REASONS:
                # Not a normal episode end: report it as a harness-level error so it is
                # counted with the other non-normal terminations, but keep stdout (and
                # therefore the partial trajectory + summary) intact.
                logger.warning(
                    "OSWorld agent loop ended abnormally for session %s: end_reason=%s",
                    self.session_id,
                    end_reason,
                )
                return ExecResult(
                    stdout=stdout,
                    stderr=(
                        f"end_reason={end_reason} "
                        f"steps={(summary or {}).get('steps')} "
                        f"{'format_error_resamples' if 'format_error_resamples' in (summary or {}) else 'empty_action_resamples'}="
                        f"{(summary or {}).get('format_error_resamples', (summary or {}).get('empty_action_resamples')) or 0} "
                        f"session={self.session_id}"
                    ),
                    return_code=1,
                )
            return ExecResult(stdout=stdout, stderr=None, return_code=0)
        except asyncio.TimeoutError:
            self._cancel_requested = True
            self._cancel_event.set()
            return ExecResult(stdout=None, stderr="OSWorld agent loop timed out", return_code=-1)
        except TimeoutError as exc:
            self._cancel_requested = True
            self._cancel_event.set()
            return ExecResult(stdout=None, stderr=str(exc) or "OSWorld agent loop timed out", return_code=-1)
        except Exception as exc:  # pragma: no cover - exercised in integration
            logger.exception("OSWorld agent loop failed for session %s", self.session_id)
            detail = self.last_agent_error
            if detail:
                stderr = (
                    f"end_reason=exception "
                    f"{detail.get('error_type')}: {detail.get('error')} "
                    f"(gui_step_index={detail.get('gui_step_index')})"
                )
            else:
                stderr = f"end_reason=exception {type(exc).__name__}: {exc}"
            return ExecResult(stdout=None, stderr=stderr, return_code=1)
        finally:
            self._agent_deadline_monotonic = None
            self._current_step_deadline_monotonic = None

    async def _run_shell(
        self,
        command: str,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_sec: float | None,
    ) -> ExecResult:
        host_cwd = self._runtime_to_host(cwd or self.runtime_session_dir) or self.session_dir
        merged_env = {**os.environ, **(env or {})}
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-lc",
            command,
            cwd=str(host_cwd),
            env=merged_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_shell = proc
        try:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_sec
                )
            except asyncio.TimeoutError:
                proc.kill()
                with contextlib.suppress(ProcessLookupError):
                    await proc.wait()
                return ExecResult(stdout=None, stderr="command timed out", return_code=-1)
        finally:
            self._active_shell = None
        return ExecResult(
            stdout=stdout_b.decode(errors="replace") if stdout_b else None,
            stderr=stderr_b.decode(errors="replace") if stderr_b else None,
            return_code=proc.returncode or 0,
        )

    def _run_agent_loop_sync(
        self,
        exec_env: dict[str, str],
        deadline_monotonic: float | None = None,
    ) -> dict[str, Any]:
        # A failed reset/start must never reuse a previous episode's success.
        self.last_agent_summary = None
        self.last_score = None
        self.last_agent_error = None
        if self.env_obj is None:
            raise RuntimeError("OSWorld DesktopEnv is not running")
        if self.task_config is None:
            raise RuntimeError("runtime.kwargs.task_config or task_config_path is required")

        self._ensure_osworld_on_path()
        instruction = rewrite_urls_in_obj(
            exec_env.get("SLIME_CUA_OSWORLD_INSTRUCTION")
            or self.task_config.get("instruction", "")
        )
        agent_type = str(
            exec_env.get("SLIME_CUA_OSWORLD_AGENT_TYPE")
            or self.kwargs.get("agent_type", "qwen3vl")
        ).lower().replace("-", "_")
        if agent_type in {"hybrid", "magehybrid"}:
            agent_type = "mage_hybrid"
        model_name = exec_env.get("SLIME_CUA_OSWORLD_MODEL_NAME") or "Qwen/Qwen3-VL-4B-Thinking"
        max_steps = int(
            exec_env.get("SLIME_CUA_OSWORLD_MAX_STEPS")
            or self.kwargs.get("max_steps", DEFAULT_OSWORLD_MAX_STEPS)
        )
        self._obs_max_retries = max(
            0,
            int(
                exec_env.get("SLIME_CUA_OSWORLD_OBS_MAX_RETRIES")
                or self.kwargs.get("obs_max_retries", 3)
            ),
        )
        self._obs_retry_sleep = max(
            0.0,
            float(
                exec_env.get("SLIME_CUA_OSWORLD_OBS_RETRY_SLEEP")
                or self.kwargs.get("obs_retry_sleep", 1.0)
            ),
        )
        hybrid_format_validation = agent_type == "mage_hybrid"
        if hybrid_format_validation:
            self._response_retry_budget = _format_retry_budget(exec_env, self.kwargs)
        else:
            # Out of scope: retain the other agents' original retry semantics.
            if exec_env.get("SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES") or self.kwargs.get("format_error_retries") is not None:
                raise ValueError("format_error_retries is supported only by MAGE Hybrid")
            legacy_budget = exec_env.get("SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES")
            if legacy_budget is None or not str(legacy_budget).strip():
                legacy_budget = self.kwargs.get("empty_action_retries")
            self._response_retry_budget = max(0, int(DEFAULT_FORMAT_ERROR_RETRIES if legacy_budget is None else legacy_budget))
        retry_prefix = "format_error" if hybrid_format_validation else "empty_action"
        rejected_end_reason = "format_error" if hybrid_format_validation else "empty_actions"
        initial_wait = float(
            exec_env.get("SLIME_CUA_OSWORLD_INITIAL_WAIT_SECONDS")
            or self.kwargs.get("initial_wait_seconds", 60.0)
        )
        sleep_after_execution = float(
            exec_env.get("SLIME_CUA_OSWORLD_SLEEP_AFTER_EXECUTION")
            or self.kwargs.get("sleep_after_execution", 3.0)
        )
        max_tokens = int(exec_env.get("SLIME_CUA_OSWORLD_MAX_TOKENS") or self.kwargs.get("max_tokens", 4096))
        top_p = float(exec_env.get("SLIME_CUA_OSWORLD_TOP_P") or self.kwargs.get("top_p", 0.8))
        temperature = float(
            exec_env.get("SLIME_CUA_OSWORLD_TEMPERATURE")
            or self.kwargs.get("temperature", 0.7)
        )
        default_history_n = 3 if agent_type == "mage_hybrid" else 4
        history_n = int(
            exec_env.get("SLIME_CUA_OSWORLD_HISTORY_N")
            or self.kwargs.get("history_n", default_history_n)
        )
        images_to_keep = int(
            exec_env.get("SLIME_CUA_OSWORLD_IMAGES_TO_KEEP")
            or self.kwargs.get(
                "images_to_keep", 3 if agent_type == "mage_hybrid" else 1
            )
        )
        coord = str(exec_env.get("SLIME_CUA_OSWORLD_COORDINATE_TYPE") or self.kwargs.get("coordinate_type", "relative"))
        record_video = _as_bool(exec_env.get("SLIME_CUA_OSWORLD_RECORD_VIDEO"), bool(self.kwargs.get("record_video", False)))
        image_max_long_side = _optional_int(
            exec_env.get("SLIME_CUA_OSWORLD_IMAGE_MAX_LONG_SIDE")
            or self.kwargs.get("image_max_long_side")
        )
        step_timeout = _optional_float(
            exec_env.get("SLIME_CUA_OSWORLD_STEP_TIMEOUT_SECONDS")
            or self.kwargs.get("step_timeout_seconds")
        )
        request_timeout = float(
            exec_env.get("SLIME_CUA_OSWORLD_REQUEST_TIMEOUT_SECONDS")
            or self.kwargs.get("request_timeout_seconds", 120.0)
        )
        timeout_margin = float(
            exec_env.get("SLIME_CUA_OSWORLD_TIMEOUT_MARGIN_SECONDS")
            or self.kwargs.get("timeout_margin_seconds", 5.0)
        )
        generate_max_retries = int(
            exec_env.get("SLIME_CUA_OSWORLD_GENERATE_MAX_RETRIES")
            or self.kwargs.get("generate_max_retries", 2)
        )
        generate_503_retries_value = (
            exec_env.get("SLIME_CUA_OSWORLD_GENERATE_503_RETRIES")
            or self.kwargs.get("generate_503_retries")
        )
        generate_503_retries = (
            None if generate_503_retries_value in (None, "")
            else int(generate_503_retries_value)
        )
        generate_503_retry_interval_seconds = float(
            exec_env.get("SLIME_CUA_OSWORLD_GENERATE_503_RETRY_INTERVAL_SECONDS")
            or self.kwargs.get("generate_503_retry_interval_seconds", 10.0)
        )

        task_artifacts = self.artifacts_dir
        task_artifacts.mkdir(parents=True, exist_ok=True)
        log_path = self.session_dir / "logs" / "agent" / "osworld_agent.log"
        runtime_logger = _build_file_logger(f"osworld.{self.session_id}", log_path)

        env_obj = self.env_obj
        # Only the policy GUI action path uses this; setup/evaluation and Bash
        # keep their legacy methods and budgets.
        env_obj.gui_action_timeout_seconds = validate_gui_action_timeout(
            exec_env.get("SLIME_CUA_OSWORLD_GUI_ACTION_TIMEOUT_SECONDS")
            or self.kwargs.get("gui_action_timeout_seconds", DEFAULT_GUI_ACTION_TIMEOUT_SECONDS)
        )
        deadline_fn = self._current_agent_deadline
        if agent_type == "mage_hybrid":
            from mm_agents.mage_hybrid_agent import MAGEHybridAgent

            agent = MAGEHybridAgent(
                model=model_name,
                max_tokens=max_tokens,
                top_p=top_p,
                temperature=temperature,
                action_space=str(self.kwargs.get("action_space", "pyautogui")),
                observation_type="screenshot",
                history_n=history_n,
                images_to_keep=images_to_keep,
                coordinate_type=coord,
                screen_width=int(self.kwargs.get("screen_width", 1920)),
                screen_height=int(self.kwargs.get("screen_height", 1080)),
                api_backend="openai",
                bash_timeout=int(self.kwargs.get("bash_timeout_seconds", DEFAULT_BASH_TIMEOUT_SECONDS)),
                max_steps=max_steps,
                bootstrap_guest=_as_bool(
                    self.kwargs.get("bootstrap_hybrid_guest"), True
                ),
                bootstrap_python_deps=_as_bool(
                    self.kwargs.get("bootstrap_hybrid_python_deps"), True
                ),
                disable_idle_lock=_as_bool(
                    self.kwargs.get("disable_hybrid_idle_lock"), True
                ),
            )
            _bind_openai_credentials(
                agent,
                base_url=exec_env.get("OPENAI_BASE_URL"),
                api_key=exec_env.get("OPENAI_API_KEY"),
                processor_model_name=str(self.kwargs.get("processor_model_name") or model_name),
                image_max_long_side=image_max_long_side,
                runtime_logger=runtime_logger,
                prompt_format="mage_hybrid_v0_1_h3_img3_hf_processor_generate",
                metadata_extra={
                    "agent_type": "mage_hybrid",
                    "mage_history_n": history_n,
                    "mage_images_to_keep": images_to_keep,
                },
                image_output_format=str(self.kwargs.get("image_output_format", "JPEG")),
                image_jpeg_quality=int(self.kwargs.get("image_jpeg_quality", 95)),
                deadline_fn=deadline_fn,
                cancel_event=self._cancel_event,
                request_timeout_seconds=request_timeout,
                timeout_margin_seconds=timeout_margin,
                generate_max_retries=generate_max_retries,
                generate_503_retries=generate_503_retries,
                generate_503_retry_interval_seconds=generate_503_retry_interval_seconds,
            )
        elif agent_type == "mage":
            from mm_agents.mage_gui_agent import MAGEGUIAgent

            agent = MAGEGUIAgent(
                model=model_name,
                max_tokens=max_tokens,
                top_p=top_p,
                temperature=temperature,
                action_space=str(self.kwargs.get("action_space", "pyautogui")),
                observation_type="screenshot",
                history_n=history_n,
                images_to_keep=images_to_keep,
                coordinate_type=coord,
                screen_width=int(self.kwargs.get("screen_width", 1920)),
                screen_height=int(self.kwargs.get("screen_height", 1080)),
                api_backend="openai",
            )
            _bind_openai_credentials(
                agent,
                base_url=exec_env.get("OPENAI_BASE_URL"),
                api_key=exec_env.get("OPENAI_API_KEY"),
                processor_model_name=str(self.kwargs.get("processor_model_name") or model_name),
                image_max_long_side=image_max_long_side,
                runtime_logger=runtime_logger,
                prompt_format="mage_gui_v2_5_std_hf_processor_generate",
                metadata_extra={
                    "agent_type": "mage",
                    "mage_history_n": history_n,
                    "mage_images_to_keep": images_to_keep,
                },
                image_output_format=str(self.kwargs.get("image_output_format", "JPEG")),
                image_jpeg_quality=int(self.kwargs.get("image_jpeg_quality", 95)),
                deadline_fn=deadline_fn,
                cancel_event=self._cancel_event,
                request_timeout_seconds=request_timeout,
                timeout_margin_seconds=timeout_margin,
                generate_max_retries=generate_max_retries,
                generate_503_retries=generate_503_retries,
                generate_503_retry_interval_seconds=generate_503_retry_interval_seconds,
            )
        elif agent_type == "fara15":
            from mm_agents.fara15_agent import Fara15GUIAgent

            # Fara emits coordinates in a fixed [0, 1000] space that is mapped
            # back through the *native* screen size.  Any extra resize between
            # the agent and SGLang silently invalidates that mapping, so refuse
            # rather than produce quietly-wrong clicks.
            if image_max_long_side:
                raise ValueError(
                    "agent_type=fara15 is incompatible with image_max_long_side="
                    f"{image_max_long_side!r}: the Fara agent already resizes each "
                    "screenshot onto the smart_resize grid, and a second resize "
                    "breaks its [0, 1000] coordinate mapping"
                )
            agent = Fara15GUIAgent(
                model=model_name,
                max_tokens=max_tokens,
                top_p=top_p,
                temperature=temperature,
                action_space=str(self.kwargs.get("action_space", "pyautogui")),
                observation_type="screenshot",
                history_n=history_n,
                images_to_keep=images_to_keep,
                coordinate_type=coord,
                screen_width=int(self.kwargs.get("screen_width", 1920)),
                screen_height=int(self.kwargs.get("screen_height", 1080)),
                api_backend="openai",
                auto_user_reply=bool(self.kwargs.get("auto_user_reply", True)),
                map_infeasible_terminate_to_fail=bool(
                    self.kwargs.get("map_infeasible_terminate_to_fail", True)
                ),
            )
            _bind_openai_credentials(
                agent,
                base_url=exec_env.get("OPENAI_BASE_URL"),
                api_key=exec_env.get("OPENAI_API_KEY"),
                processor_model_name=str(self.kwargs.get("processor_model_name") or model_name),
                image_max_long_side=image_max_long_side,
                runtime_logger=runtime_logger,
                prompt_format="fara15_browser_hf_processor_generate",
                metadata_extra={
                    "agent_type": "fara15",
                    "fara15_history_n": history_n,
                    "fara15_images_to_keep": images_to_keep,
                },
                # Fara resizes the screenshot itself to the smart_resize grid;
                # PNG keeps that pixel-exact, and image_max_long_side must stay
                # unset or the client would resize again and break the [0,1000]
                # coordinate mapping.
                image_output_format=str(self.kwargs.get("image_output_format", "PNG")),
                image_jpeg_quality=int(self.kwargs.get("image_jpeg_quality", 95)),
                deadline_fn=deadline_fn,
                cancel_event=self._cancel_event,
                request_timeout_seconds=request_timeout,
                timeout_margin_seconds=timeout_margin,
                generate_max_retries=generate_max_retries,
                generate_503_retries=generate_503_retries,
                generate_503_retry_interval_seconds=generate_503_retry_interval_seconds,
            )
        elif agent_type == "qwen3vl":
            from mm_agents.qwen3vl_agent import Qwen3VLAgent

            agent = Qwen3VLAgent(
                model=model_name,
                max_tokens=max_tokens,
                top_p=top_p,
                temperature=temperature,
                action_space=str(self.kwargs.get("action_space", "pyautogui")),
                observation_type="screenshot",
                history_n=history_n,
                add_thought_prefix=bool(self.kwargs.get("add_thought_prefix", False)),
                coordinate_type=coord,
                api_backend="openai",
                enable_thinking=bool(self.kwargs.get("enable_thinking", True)),
                thinking_budget=int(self.kwargs.get("thinking_budget", max_tokens)),
            )
            _bind_openai_credentials(
                agent,
                base_url=exec_env.get("OPENAI_BASE_URL"),
                api_key=exec_env.get("OPENAI_API_KEY"),
                processor_model_name=str(self.kwargs.get("processor_model_name") or model_name),
                image_max_long_side=image_max_long_side,
                runtime_logger=runtime_logger,
                deadline_fn=deadline_fn,
                cancel_event=self._cancel_event,
                request_timeout_seconds=request_timeout,
                timeout_margin_seconds=timeout_margin,
                generate_max_retries=generate_max_retries,
                generate_503_retries=generate_503_retries,
                generate_503_retry_interval_seconds=generate_503_retry_interval_seconds,
            )
        else:
            raise ValueError(f"Unsupported OSWorld agent_type={agent_type!r}")

        start_time = time.time()
        episode_started_ns = time.perf_counter_ns()
        steps: list[dict[str, Any]] = []
        done = False
        obs: dict[str, Any] | None = None

        runtime_logger.info("Resetting OSWorld task %s", self.task_config.get("id"))
        reset_started_ns = time.perf_counter_ns()
        self._check_agent_deadline()
        env_obj.reset(task_config=self.task_config)
        self._check_agent_deadline()
        agent.reset(runtime_logger)
        reset_finished_ns = time.perf_counter_ns()
        initial_wait_started_ns = time.perf_counter_ns()
        if initial_wait > 0:
            if self._cancel_event.wait(initial_wait):
                raise OSWorldAgentTimeout("OSWorld agent loop cancelled during initial wait")
            self._check_agent_deadline()
        initial_wait_finished_ns = time.perf_counter_ns()
        bootstrap_started_ns = time.perf_counter_ns()
        if agent_type == "mage_hybrid":
            self._check_agent_deadline()
            bootstrap_evidence = agent.bootstrap_guest(
                env_obj,
                task_config=self.task_config,
            )
            (task_artifacts / "mage_hybrid_bootstrap.json").write_text(
                json.dumps(
                    bootstrap_evidence,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )
            self._check_agent_deadline()
        bootstrap_finished_ns = time.perf_counter_ns()
        initial_observation_started_ns = time.perf_counter_ns()
        obs = env_obj._get_obs()
        self._check_agent_deadline()
        _write_screenshot(obs, task_artifacts / "step_0.png")
        initial_observation_finished_ns = time.perf_counter_ns()
        phase_timing_ms = {
            "reset": _duration_ms(reset_started_ns, reset_finished_ns),
            "initial_wait": _duration_ms(
                initial_wait_started_ns, initial_wait_finished_ns
            ),
            "hybrid_bootstrap": _duration_ms(
                bootstrap_started_ns, bootstrap_finished_ns
            ),
            "initial_observation_and_screenshot": _duration_ms(
                initial_observation_started_ns, initial_observation_finished_ns
            ),
        }
        if record_video:
            with contextlib.suppress(Exception):
                env_obj.controller.start_recording()

        self.last_agent_error = None
        successful_termination = None
        end_reason = "max_steps"
        # Episode-level resample tally, surfaced in the summary (and in the
        # abnormal-exit stderr) so a batch can be aggregated without grepping logs.
        total_response_resamples = 0
        response_recovered_steps = 0
        try:
            for step_idx in range(max_steps):
                if agent_type == "mage_hybrid" and step_idx == 49:
                    # Durable admission BEFORE agent step50 begins. If this ACK
                    # fails, step50 never starts (no observation or prediction).
                    # Once admitted, failures before any new response still
                    # count as having reached50, via the preceding capture.
                    self._check_agent_deadline()
                    _attach_last_generate_metadata(agent, {"runtime_reached_step": 50}, runtime_logger=runtime_logger)
                step_started_ns = time.perf_counter_ns()
                prediction_attempt_timings: list[dict[str, Any]] = []
                self._check_agent_deadline()
                if step_timeout is not None:
                    step_deadline = time.monotonic() + step_timeout
                    if deadline_monotonic is not None:
                        step_deadline = min(step_deadline, deadline_monotonic)
                    self._current_step_deadline_monotonic = step_deadline
                else:
                    self._current_step_deadline_monotonic = deadline_monotonic
                hybrid_has_text_input = (
                    agent_type == "mage_hybrid"
                    and bool(getattr(agent, "responses", None))
                    and bool(getattr(agent, "tool_names", None))
                    and agent.tool_names[-1] == "bash"
                )
                if not hybrid_has_text_input and not _screenshot_ok(obs):
                    obs = self._recover_observation(env_obj, obs, runtime_logger)
                    if not _screenshot_ok(obs):
                        steps.append(
                            {
                                "step_num": step_idx + 1,
                                "response": None,
                                "actions": [],
                                "action_results": [],
                                "done": done,
                                "info": {"reason": "observation_error"},
                            }
                        )
                        end_reason = "observation_error"
                        runtime_logger.warning(
                            "Invalid screenshot observation after %d retries; stopping rollout",
                            self._obs_max_retries,
                        )
                        break
                # Hybrid validates the whole response BEFORE any action executes.
                # Other agents retain their legacy zero-action-only behavior.
                # Every rejected generation keeps its completion/provenance;
                # retry rolls back agent history without changing the observation.
                agent_state = _snapshot_agent_step_state(agent)
                resamples = 0
                while True:
                    if agent_type == "mage_hybrid":
                        # Sent as gateway metadata, never model-visible prompt.
                        agent._slime_cua_runtime_request_metadata = {
                            "terminal_turn_contract": 2,
                            "format_step_index": step_idx, "format_attempt_index": resamples,
                            "runtime_max_steps": max_steps, "runtime_reached_step": step_idx + 1,
                            "terminal_failure_declared": False, "terminal_failure_single_valid": False,
                            "terminal_fail_executed": False, "terminal_response_received": False,
                            "final_response_contract": 1, "runtime_response_executed": False,
        "runtime_failure_termination": None,
                        }
                    predict_started_ns = time.perf_counter_ns()
                    response, actions = agent.predict(instruction, obs)
                    predict_finished_ns = time.perf_counter_ns()
                    if agent_type == "mage_hybrid":
                        parse_metadata = _classify_mage_hybrid_parse(response, actions)
                    elif agent_type == "mage":
                        parse_metadata = _classify_mage_parse(response, actions)
                    elif agent_type == "fara15":
                        parse_metadata = _classify_fara15_parse(response, actions)
                    else:
                        parse_metadata = _classify_qwen3vl_parse(response, actions)
                    parse_metadata.update(
                        {
                            "format_runtime_contract": 1,
                            "format_input_observation_valid": True,
                            "agent_type": agent_type,
                            "format_step_index": step_idx,
                            "format_action_count": len(actions or []),
                            "format_attempt_index": resamples,
                            "format_response_chars": len(response or ""),
                            "runtime_predict_ms": _duration_ms(
                                predict_started_ns, predict_finished_ns
                            ),
                        }
                    )
                    if agent_type == "mage_hybrid":
                        parse_metadata.update(_terminal_turn_evidence(response, actions, parse_metadata,
                            step_index=step_idx, max_steps=max_steps))
                    rejected = (
                        parse_metadata.get("format_parse_status") != "ok"
                        or parse_metadata.get("format_broken") is not False
                        or not actions
                    ) if hybrid_format_validation else not actions
                    resample = rejected and resamples < self._response_retry_budget
                    if hybrid_format_validation:
                        # Preserve the raw parsed count above, even if positive.
                        # The acceptance receipt, not a fabricated zero parser
                        # count, proves none of these actions was admitted.
                        parse_metadata.update(
                            format_validation_contract=1,
                            format_accepted_action_count=0 if rejected else len(actions),
                            format_error_retry_budget=self._response_retry_budget,
                            format_error_discarded=bool(resample),
                            format_error_exhausted=bool(rejected and not resample),
                        )
                    if resample:
                        resamples += 1
                        # Tally here, not after the loop: a raise mid-resample
                        # would otherwise lose the attempts already spent.
                        total_response_resamples += 1
                        parse_metadata[f"{retry_prefix}_discarded"] = True
                        parse_metadata[f"{retry_prefix}_attempt"] = resamples
                    elif resamples:
                        parse_metadata[f"{retry_prefix}_resamples"] = resamples
                    if rejected and not resample:
                        # Also attest fail-fast (retry budget = 0) explicitly.
                        parse_metadata[f"{retry_prefix}_exhausted"] = True
                    metadata_started_ns = time.perf_counter_ns()
                    _attach_last_generate_metadata(
                        agent,
                        parse_metadata,
                        runtime_logger=runtime_logger,
                    )
                    metadata_finished_ns = time.perf_counter_ns()
                    # Preserve response provenance even if generation returned
                    # just after deadline; never execute an action afterward.
                    self._check_agent_deadline()
                    prediction_attempt_timings.append(
                        {
                            "attempt": len(prediction_attempt_timings) + 1,
                            "predict": _duration_ms(
                                predict_started_ns, predict_finished_ns
                            ),
                            "completion_metadata_update": _duration_ms(
                                metadata_started_ns, metadata_finished_ns
                            ),
                            f"discarded_{retry_prefix}": bool(resample),
                            "response_chars": len(response or ""),
                        }
                    )
                    if not resample:
                        break
                    runtime_logger.warning(
                        "Step %d rejected response (parse=%s chars=%d); resampling %d/%d",
                        step_idx + 1,
                        parse_metadata.get("format_parse_status"),
                        len(response or ""),
                        resamples,
                        self._response_retry_budget,
                    )
                    _restore_agent_step_state(agent, agent_state)
                    self._check_agent_deadline()
                if resamples and not rejected:
                    response_recovered_steps += 1
                    runtime_logger.info(
                        "Step %d recovered after %d resample(s)",
                        step_idx + 1,
                        resamples,
                    )
                self._check_agent_deadline()
                action_results: list[dict[str, Any]] = []
                if rejected:
                    step_finished_ns = time.perf_counter_ns()
                    step_timing_ms = {
                        "prediction_attempts": prediction_attempt_timings,
                        "prediction_total": round(
                            sum(float(item["predict"]) for item in prediction_attempt_timings),
                            3,
                        ),
                        "action_execution": 0.0,
                        "observation_and_screenshot": 0.0,
                        "step_total": _duration_ms(step_started_ns, step_finished_ns),
                    }
                    _attach_last_generate_runtime_timing(
                        agent, step_timing_ms, runtime_logger=runtime_logger
                    )
                    steps.append(
                        {
                            "step_num": step_idx + 1,
                            "response": response,
                            "actions": [],
                            "action_results": [],
                            "done": done,
                            "info": {
                                "reason": rejected_end_reason,
                                f"{retry_prefix}_resamples": resamples,
                                "parsed_action_count": len(actions or []),
                            },
                            "timing_ms": step_timing_ms,
                        }
                    )
                    end_reason = rejected_end_reason
                    runtime_logger.warning(
                        "Response rejected after %d resample(s); stopping rollout (parse=%s parsed_actions=%d)",
                        resamples, parse_metadata.get("format_parse_status"), len(actions or []),
                    )
                    break

                action_started_ns = time.perf_counter_ns()
                if agent_type == "mage_hybrid" and getattr(
                    agent, "last_parsed_tool_name", None
                ) == "bash":
                    action_starts = [
                        _dt.datetime.now(_dt.timezone.utc).isoformat().replace(
                            "+00:00", "Z"
                        )
                        for _ in actions
                    ]
                    for action in actions:
                        # Bash bypasses DesktopEnv.step so the command output can
                        # be returned to the model as text.  Preserve OSWorld's
                        # action history/step accounting for evaluation artifacts.
                        env_obj._step_no += 1
                        env_obj.action_history.append(action)
                        env_obj.is_environment_used = True
                    bash_results = agent.execute_bash_actions(
                        env_obj.controller,
                        actions,
                        timeout=int(self.kwargs.get("bash_timeout_seconds", DEFAULT_BASH_TIMEOUT_SECONDS)),
                    )
                    self._check_agent_deadline()
                    for action_idx, (action, bash_result) in enumerate(
                        zip(actions, bash_results)
                    ):
                        action_results.append(
                            {
                                "action_index": action_idx,
                                "action_timestamp": action_starts[action_idx],
                                "action": _sanitize_action_for_json(action),
                                "reward": 0.0,
                                "done": False,
                                "info": {
                                    "tool_name": "bash",
                                    "status": bash_result.get("status"),
                                    "returncode": bash_result.get("returncode"),
                                    "raw_output": bash_result.get("raw_output"),
                                    "output": bash_result.get("output"),
                                    "error": bash_result.get("error"),
                                },
                            }
                        )
                    obs = env_obj._get_obs()
                    reward = 0.0
                    done = False
                    info = {"tool_name": "bash", "call_count": len(actions)}
                else:
                    for action_idx, action in enumerate(actions):
                        self._check_agent_deadline()
                        is_last = action_idx == len(actions) - 1
                        action_start = _dt.datetime.now(
                            _dt.timezone.utc
                        ).isoformat().replace("+00:00", "Z")
                        obs, reward, done, info = env_obj.step(
                            action,
                            sleep_after_execution,
                            skip_screenshot=not is_last,
                        )
                        self._check_agent_deadline()
                        action_results.append(
                            {
                                "action_index": action_idx,
                                "action_timestamp": action_start,
                                "action": _sanitize_action_for_json(action),
                                "reward": reward,
                                "done": done,
                                "info": info,
                            }
                        )
                        if info.get("gui_action_failed"):
                            # DesktopEnv suppressed its screenshot on failure.
                            # Fetch exactly once after abandoning the remaining
                            # actions, then use ordinary observation recovery.
                            if agent_type == "mage_hybrid":
                                agent.record_gui_execution_failure(
                                    action_idx, len(actions) - action_idx - 1,
                                    info.get("gui_execution") or {},
                                )
                            runtime_logger.warning("GUI action failed; skipping %d remaining actions", len(actions) - action_idx - 1)
                            obs = env_obj._get_obs()
                            break
                        if done:
                            break
                action_finished_ns = time.perf_counter_ns()
                if agent_type == "mage_hybrid" and parse_metadata.get("terminal_failure_declared"):
                    # Unlike optional timing this is a strict learning receipt.
                    executed = any(x.get("action") == "FAIL" and x.get("done") is True for x in action_results)
                    _attach_last_generate_metadata(agent, {"terminal_fail_executed": executed}, runtime_logger=runtime_logger)

                screenshot_name = f"step_{step_idx + 1}.png"
                observation_started_ns = time.perf_counter_ns()
                self._check_agent_deadline()
                _write_screenshot(obs, task_artifacts / screenshot_name)
                observation_finished_ns = time.perf_counter_ns()
                step_finished_ns = observation_finished_ns
                step_timing_ms = {
                    "prediction_attempts": prediction_attempt_timings,
                    "prediction_total": round(
                        sum(float(item["predict"]) for item in prediction_attempt_timings),
                        3,
                    ),
                    "action_execution": _duration_ms(
                        action_started_ns, action_finished_ns
                    ),
                    "observation_and_screenshot": _duration_ms(
                        observation_started_ns, observation_finished_ns
                    ),
                    "step_total": _duration_ms(step_started_ns, step_finished_ns),
                }
                _attach_last_generate_runtime_timing(
                    agent, step_timing_ms, runtime_logger=runtime_logger
                )
                entry = {
                    "step_num": step_idx + 1,
                    "response": response,
                    "actions": [_sanitize_action_for_json(a) for a in actions],
                    "action_results": action_results,
                    "done": done,
                    "screenshot_file": screenshot_name,
                    "timing_ms": step_timing_ms,
                }
                if agent_type == "mage_hybrid":
                    # Receipt is bound to this completion, not admission of the
                    # next step. Sent only after accepted actions return and the
                    # step completes; retries retain their original false marker.
                    _attach_last_generate_metadata(agent, {
                        "final_response_contract": 1,
                        "runtime_response_executed": bool(action_results),
                        "runtime_failure_termination": failure_receipt(
                            response, parse_metadata, action_results, step=step_idx + 1),
                    }, runtime_logger=runtime_logger)
                steps.append(entry)
                _append_jsonl(task_artifacts / "traj.jsonl", entry)
                if done:
                    successful_termination = success_receipt(
                        response, parse_metadata, action_results, step=step_idx + 1
                    )
                    end_reason = "model_done"
                    break
                self._current_step_deadline_monotonic = None
        except Exception as exc:
            end_reason = "exception"
            self.last_agent_error = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "gui_step_index": locals().get("step_idx"),
                "session_id": self.session_id,
                "traceback": traceback.format_exc(),
            }
            with contextlib.suppress(Exception):
                (task_artifacts / "agent_error.json").write_text(
                    json.dumps(self.last_agent_error, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            runtime_logger.exception(
                "OSWorld agent loop crashed at gui_step_index=%s",
                self.last_agent_error.get("gui_step_index"),
            )
            raise
        finally:
            self._current_step_deadline_monotonic = None
            if record_video:
                with contextlib.suppress(Exception):
                    env_obj.controller.end_recording(str(task_artifacts / "recording.mp4"))

        summary = {
            "task_id": self.task_config.get("new_id") or self.task_config.get("id"),
            "source_task_id": self.task_config.get("id"),
            "instruction": instruction,
            "model": model_name,
            "steps": len(steps),
            "done": done,
            "end_reason": end_reason,
            "evaluation_gate_contract": EVALUATION_GATE_CONTRACT,
            "success_termination": successful_termination,
            f"{retry_prefix}_resamples": total_response_resamples,
            f"{retry_prefix}_recovered_steps": response_recovered_steps,
            "duration_seconds": round(time.time() - start_time, 3),
            "timing_ms": {
                **phase_timing_ms,
                "agent_loop_total": _duration_ms(episode_started_ns),
                "steps_total": round(
                    sum(
                        float((step.get("timing_ms") or {}).get("step_total", 0.0))
                        for step in steps
                    ),
                    3,
                ),
            },
            "artifact_dir": str(task_artifacts),
        }
        (task_artifacts / "agent_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.last_agent_summary = summary
        return summary

    def _recover_observation(
        self, env_obj: Any, obs: dict[str, Any] | None, runtime_logger: Any
    ) -> dict[str, Any] | None:
        """Re-fetch the OSWorld observation up to ``_obs_max_retries`` times when its
        screenshot is missing/corrupt (a transient VM screenshot-capture failure).

        Returns the last observation seen; the caller re-checks validity and, if it is
        still bad, ends the rollout gracefully instead of crashing inside predict."""
        for attempt in range(1, self._obs_max_retries + 1):
            self._check_agent_deadline()
            runtime_logger.warning(
                "Invalid screenshot observation; re-fetching (attempt %d/%d)",
                attempt,
                self._obs_max_retries,
            )
            if self._obs_retry_sleep and self._cancel_event.wait(self._obs_retry_sleep):
                break
            try:
                obs = env_obj._get_obs()
            except Exception as exc:  # controller/VM hiccup while re-fetching
                runtime_logger.warning(
                    "Re-fetch observation failed: %s: %s", type(exc).__name__, exc
                )
                continue
            if _screenshot_ok(obs):
                runtime_logger.info("Recovered valid screenshot on attempt %d", attempt)
                return obs
        return obs

    def _current_agent_deadline(self) -> float | None:
        deadlines = [
            value
            for value in (
                self._agent_deadline_monotonic,
                self._current_step_deadline_monotonic,
            )
            if value is not None
        ]
        return min(deadlines) if deadlines else None

    def _check_agent_deadline(self) -> None:
        if self._cancel_requested or self._cancel_event.is_set():
            raise OSWorldAgentTimeout("OSWorld agent loop cancelled")
        deadline = self._current_agent_deadline()
        if deadline is not None and time.monotonic() >= deadline:
            self._cancel_requested = True
            self._cancel_event.set()
            raise OSWorldAgentTimeout("OSWorld agent loop timed out")

    def _evaluate_sync(self, wait_seconds: float) -> float:
        if self.env_obj is None:
            raise RuntimeError("OSWorld DesktopEnv is not running")
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        score = float(self.env_obj.evaluate())
        self.last_score = score
        eval_dir = self.session_dir / "logs" / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "result.txt").write_text(f"{score}\n", encoding="utf-8")
        (self.artifacts_dir / "result.txt").write_text(f"{score}\n", encoding="utf-8")
        return score

    def _ensure_osworld_on_path(self) -> None:
        repo = str(self.osworld_repo)
        run_dir = str(self.osworld_repo / "run")
        for entry in (run_dir, repo):
            if entry not in sys.path:
                sys.path.insert(0, entry)

    def _resolve_session_path(self, configured: Any | None, default_name: str) -> Path:
        """Resolve a path under this session without touching process cwd.

        OSWorld accepts ``cache_dir`` as a plain path and may use it deep inside
        setup/evaluation helpers.  In the single-session smoke path this used to
        work because the runtime temporarily changed the process cwd.  For
        multi-session rollout, ``os.chdir`` is process-global and races across
        threads, so relative paths are anchored explicitly to ``session_dir``.
        """
        raw = Path(str(configured or default_name)).expanduser()
        return raw if raw.is_absolute() else self.session_dir / raw


def _resolve_osworld_repo(configured: Any | None) -> Path:
    if configured:
        configured_path = Path(str(configured)).expanduser()
        if (configured_path / "desktop_env" / "desktop_env.py").is_file():
            return configured_path.resolve()
        raise FileNotFoundError(
            "Configured OSWorld checkout is invalid or not visible in the CPU "
            "gateway container: expected desktop_env/desktop_env.py under "
            f"{configured_path}"
        )

    candidates: list[Path] = []
    if os.environ.get("OSWORLD_REPO"):
        candidates.append(Path(os.environ["OSWORLD_REPO"]).expanduser())
    candidates.append(Path(__file__).resolve().parents[3] / "3rd_party" / "Custom-OSWorld-Verified")
    for candidate in candidates:
        if (candidate / "desktop_env" / "desktop_env.py").exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate OSWorld checkout; set runtime.kwargs.osworld_repo or OSWORLD_REPO"
    )


def _safe_close_env(env_obj: Any) -> None:
    with contextlib.suppress(Exception):
        env_obj.close()


def _bind_openai_credentials(
    agent: Any,
    *,
    base_url: str | None,
    api_key: str | None,
    processor_model_name: str,
    image_max_long_side: int | None,
    runtime_logger: logging.Logger,
    prompt_format: str = "hf_processor_generate",
    metadata_extra: dict[str, Any] | None = None,
    image_output_format: str = "PNG",
    image_jpeg_quality: int = 95,
    deadline_fn: Any | None = None,
    cancel_event: Any | None = None,
    request_timeout_seconds: float = 120.0,
    timeout_margin_seconds: float = 5.0,
    generate_max_retries: int = 2,
    generate_503_retries: int | None = None,
    generate_503_retry_interval_seconds: float = 10.0,
) -> None:
    """Bind Polar's per-session proxy credentials to one agent instance.

    OSWorld's ``Qwen3VLAgent`` reads ``OPENAI_BASE_URL`` and ``OPENAI_API_KEY``
    from ``os.environ`` for every model call.  That is fine for the original
    single-process evaluator, but unsafe in Polar because many OSWorld sessions
    run concurrently in threads within one gateway process.  Polar identifies a
    session by the API key, so global env races can make completions land in the
    wrong session.  Monkey-patching the instance keeps upstream prompt/action
    code unchanged while making the LLM route per-session and thread-safe.
    """
    if not base_url or not api_key:
        return

    def _call_llm_openai_bound(self: Any, messages: list[dict[str, Any]], model: str) -> str:
        from slime_cua.polar.qwen3vl_generate_client import Qwen3VLGenerateClient

        client = getattr(self, "_slime_cua_generate_client", None)
        if client is None:
            client = Qwen3VLGenerateClient(
                base_url=base_url,
                api_key=api_key,
                processor_model_name=processor_model_name,
                max_tokens=int(getattr(self, "max_tokens", 4096)),
                temperature=float(getattr(self, "temperature", 0.7)),
                top_p=float(getattr(self, "top_p", 0.8)),
                enable_thinking=bool(getattr(self, "enable_thinking", True)),
                thinking_budget=int(getattr(self, "thinking_budget", getattr(self, "max_tokens", 4096))),
                image_max_long_side=image_max_long_side,
                prompt_format=prompt_format,
                metadata_extra=metadata_extra,
                image_output_format=image_output_format,
                image_jpeg_quality=image_jpeg_quality,
                timeout_seconds=request_timeout_seconds,
                max_retries=generate_max_retries,
                max_503_retries=generate_503_retries,
                retry_503_interval_seconds=generate_503_retry_interval_seconds,
                deadline_fn=deadline_fn,
                cancel_event=cancel_event,
                timeout_margin_seconds=timeout_margin_seconds,
            )
            setattr(self, "_slime_cua_generate_client", client)

        runtime_logger.info(
            "[SGLang /generate] Rendering VLM prompt with HF processor; "
            "model=%s processor=%s image_max_long_side=%s",
            model,
            processor_model_name,
            image_max_long_side,
        )
        request_evidence = getattr(self, "_slime_cua_runtime_request_metadata", None)
        if request_evidence is not None:
            # Refresh for every retry/step, including lazy client creation.
            client.metadata_extra.update(dict(request_evidence))
        text = client.generate(messages, model)
        setattr(self, "_slime_cua_last_generate_result", client.last_result)
        return text

    agent._call_llm_openai = MethodType(_call_llm_openai_bound, agent)


def _attach_last_generate_metadata(
    agent: Any,
    metadata: dict[str, Any],
    *,
    runtime_logger: logging.Logger,
) -> None:
    """Attach parser status to the most recent Polar completion.

    This is strict by design: if the runtime cannot mark a broken parse, the
    trainer could accidentally optimize on malformed GUI outputs.
    """
    client = getattr(agent, "_slime_cua_generate_client", None)
    result = getattr(agent, "_slime_cua_last_generate_result", None)
    completion_id = getattr(result, "completion_id", None)
    if client is None or result is None or not completion_id:
        raise RuntimeError(
            "Qwen3VL /generate returned no Polar completion id; cannot attach parser metadata"
        )
    timing_ms = getattr(result, "timing_ms", None)
    if isinstance(timing_ms, dict) and timing_ms:
        # Keep timing beside parser metadata on the exact completion/turn.
        # Durations are process-local monotonic measurements; consumers must
        # never subtract wall clocks from different rollout hosts.
        metadata["generate_timing_ms"] = {
            str(key): float(value) for key, value in timing_ms.items()
        }
    try:
        if any(k in metadata for k in ("terminal_turn_contract", "runtime_reached_step", "terminal_fail_executed", "final_response_contract")):
            client.update_completion_metadata(completion_id, metadata, require_ack=True)
        else:
            client.update_completion_metadata(completion_id, metadata)
    except Exception as exc:
        if result is not None:
            with contextlib.suppress(Exception):
                result.metadata_update_error = str(exc)
        raise
    runtime_logger.info(
        "Attached parser metadata to completion=%s status=%s broken=%s",
        completion_id,
        metadata.get("qwen3vl_parse_status"),
        metadata.get("qwen3vl_broken"),
    )


def _attach_last_generate_runtime_timing(
    agent: Any,
    timing_ms: dict[str, Any],
    *,
    runtime_logger: logging.Logger,
) -> None:
    """Best-effort attach post-action timing to the current turn.

    Parser metadata is strict and is written before action execution.  This
    second update happens after the action and screenshot, so it must not turn
    a successfully executed GUI step into an ERROR merely because the timing
    annotation raced session teardown.
    """
    client = getattr(agent, "_slime_cua_generate_client", None)
    result = getattr(agent, "_slime_cua_last_generate_result", None)
    completion_id = getattr(result, "completion_id", None)
    if client is None or not completion_id:
        return
    try:
        client.update_completion_metadata(
            completion_id,
            {"runtime_step_timing_ms": timing_ms},
        )
    except Exception as exc:
        runtime_logger.warning(
            "Could not attach post-action timing to completion=%s: %s",
            completion_id,
            exc,
        )


def _classify_qwen3vl_parse(response: str | None, actions: list[Any] | None) -> dict[str, Any]:
    """Non-invasive format/parser status for the golden Qwen3VL parser."""
    text = response or ""
    stripped = text.strip()
    action_count = len(actions or [])
    open_tags = len(re.findall(r"<tool_call\b[^>]*>", text))
    close_tags = text.count("</tool_call>")
    json_tool_count = len(
        re.findall(r'\{\s*"name"\s*:\s*"computer_use"\s*,\s*"arguments"\s*:', text)
    )
    tool_call_count = max(open_tags, json_tool_count)
    has_action_line = bool(re.search(r"(?im)^\s*Action\s*:", text))
    strict_format_ok = (
        action_count == 1
        and has_action_line
        and open_tags == 1
        and close_tags == 1
        and json_tool_count == 1
    )

    if not stripped:
        status = "empty_response"
    elif open_tags and close_tags < open_tags:
        status = "unclosed_tool_call"
    elif open_tags and close_tags > open_tags:
        status = "malformed_tool_call_tags"
    elif strict_format_ok:
        status = "ok"
    elif action_count > 0 and tool_call_count > 1:
        status = "ok_multi_tool_call"
    elif action_count > 0 and has_action_line and (open_tags or json_tool_count):
        status = "ok_non_strict_format"
    elif action_count > 0:
        status = "ok_parser_recovered"
    elif not (open_tags or json_tool_count):
        status = "no_tool_call"
    elif not has_action_line:
        status = "missing_action_line"
    else:
        status = "parser_empty_actions"

    # The golden parser can recover actions from non-compliant outputs (multiple
    # tool calls, missing tags, etc.).  For RL, only the exact Qwen3VL agent
    # contract is trainable; recovered/non-strict outputs are preserved as
    # metrics but masked out by OSWorldVLMBuilder.
    broken = status != "ok"
    return {
        "qwen3vl_parse_status": status,
        "qwen3vl_broken": bool(broken),
        "format_parse_status": status,
        "format_broken": bool(broken),
        "qwen3vl_strict_format_ok": bool(strict_format_ok),
        "qwen3vl_tool_call_open_tags": open_tags,
        "qwen3vl_tool_call_close_tags": close_tags,
        "qwen3vl_json_tool_count": json_tool_count,
        "qwen3vl_has_action_line": has_action_line,
    }


def _classify_mage_parse(
    response: str | None,
    actions: list[Any] | None,
    *,
    allow_bash: bool = False,
    allow_screenshot: bool = False,
    max_tool_calls: int = 5,
) -> dict[str, Any]:
    """Shared format/parser status for MAGE computer and hybrid responses."""
    text = response or ""
    stripped = text.strip()
    action_count = len(actions or [])
    think_open = len(re.findall(r"<think\b[^>]*>", text))
    think_close = text.count("</think>")
    implicit_think_open = think_open == 0 and think_close == 1
    open_tags = len(re.findall(r"<tool_call\b[^>]*>", text))
    close_tags = text.count("</tool_call>")
    has_action_line = bool(re.search(r"(?im)^\s*Action\s*:", text))
    json_tool_count = 0
    valid_tool_count = 0
    valid_actions = {
        "click",
        "double_click",
        "triple_click",
        "move",
        "drag",
        "type",
        "keypress",
        "scroll",
        "wait",
        "terminate",
    }
    if allow_screenshot:
        valid_actions.add("screenshot")
    allowed_tools = {"computer_use", "bash"} if allow_bash else {"computer_use"}
    tool_names: list[str] = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL):
        try:
            obj = json.loads(match.group(1).strip())
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or "")
        if name not in allowed_tools:
            continue
        json_tool_count += 1
        args = obj.get("arguments")
        if not isinstance(args, dict):
            continue
        if name == "computer_use" and args.get("action") in valid_actions:
            valid_tool_count += 1
            tool_names.append(name)
        elif (
            name == "bash"
            and isinstance(args.get("command"), str)
            and args.get("command")
        ):
            valid_tool_count += 1
            tool_names.append(name)

    one_tool_family = bool(tool_names) and len(set(tool_names)) == 1

    strict_format_ok = (
        action_count > 0
        and (think_open == 1 or implicit_think_open)
        and think_close == 1
        and has_action_line
        and 1 <= open_tags <= max_tool_calls
        and close_tags == open_tags
        and json_tool_count == open_tags
        and valid_tool_count == open_tags
        and (not allow_bash or one_tool_family)
    )

    if not stripped:
        status = "empty_response"
    elif (think_open != 1 and not implicit_think_open) or think_close != 1:
        status = "bad_think_tags"
    elif not has_action_line:
        status = "missing_action_line"
    elif open_tags == 0:
        status = "no_tool_call"
    elif close_tags != open_tags:
        status = "malformed_tool_call_tags"
    elif open_tags > max_tool_calls:
        status = "too_many_tool_calls"
    elif json_tool_count != open_tags:
        status = "bad_tool_call_json"
    elif valid_tool_count != open_tags:
        status = "invalid_tool_call_args"
    elif allow_bash and not one_tool_family:
        status = "mixed_tool_families"
    elif action_count <= 0:
        status = "parser_empty_actions"
    elif strict_format_ok:
        status = "ok"
    else:
        status = "ok_non_strict_format"

    broken = status != "ok"
    metadata = {
        "mage_parse_status": status,
        "mage_broken": bool(broken),
        "mage_strict_format_ok": bool(strict_format_ok),
        "mage_think_open_tags": think_open,
        "mage_think_close_tags": think_close,
        "mage_implicit_think_open": implicit_think_open,
        "mage_tool_call_open_tags": open_tags,
        "mage_tool_call_close_tags": close_tags,
        "mage_json_tool_count": json_tool_count,
        "mage_has_action_line": has_action_line,
        "format_parse_status": status,
        "format_broken": bool(broken),
    }
    if allow_bash:
        metadata["mage_tool_name"] = tool_names[0] if one_tool_family else None
    return metadata


def _hybrid_max_tool_calls() -> int:
    """The cap the hybrid parser actually enforces, read from the agent itself.

    Keeping a literal here would let the classifier drift from the executor: a
    response over the classifier's cap is marked ``too_many_tool_calls`` and
    masked out of training even though every call was executed against the VM.
    """
    try:
        from mm_agents.mage_gui_agent import MAX_TOOL_CALLS

        return int(MAX_TOOL_CALLS)
    except Exception:  # pragma: no cover - mm_agents absent in unit tests
        return 15


def _classify_mage_hybrid_parse(
    response: str | None, actions: list[Any] | None
) -> dict[str, Any]:
    """MAGE logging schema plus the hybrid-only ``mage_tool_name`` field."""
    metadata = _classify_mage_parse(
        response,
        actions,
        allow_bash=True,
        allow_screenshot=True,
        max_tool_calls=_hybrid_max_tool_calls(),
    )
    # The predicate is unchanged; only Hybrid's diagnostic name is unified.
    if metadata["format_parse_status"] == "parser_empty_actions":
        metadata["format_parse_status"] = metadata["mage_parse_status"] = "action_parse_error"
    return metadata


def _classify_fara15_parse(response: str | None, actions: list[Any] | None) -> dict[str, Any]:
    """Format/parser status for Fara 1.5 responses.

    Fara's contract is: free-text reasoning, then exactly one
    ``<tool_call>{"name": "computer_use", "arguments": {...}}</tool_call>``.
    There is no ``<think>`` block and no ``Action:`` line, and the upstream
    parser consumes only the first tool call, so ``strict`` here means exactly
    one well-formed call with an in-schema action.
    """
    from mm_agents.fara15_agent import FARA_ACTION_ENUM

    text = response or ""
    stripped = text.strip()
    action_count = len(actions or [])
    open_tags = len(re.findall(r"<tool_call\b[^>]*>", text))
    close_tags = text.count("</tool_call>")

    json_tool_count = 0
    valid_tool_count = 0
    valid_action_count = 0
    first_action: str | None = None
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("name") == "computer_use":
            json_tool_count += 1
            args = obj.get("arguments")
            if isinstance(args, dict):
                valid_tool_count += 1
                if args.get("action") in FARA_ACTION_ENUM:
                    valid_action_count += 1
                    if first_action is None:
                        first_action = str(args.get("action"))

    strict_format_ok = (
        action_count > 0
        and open_tags == 1
        and close_tags == 1
        and json_tool_count == 1
        and valid_tool_count == 1
        and valid_action_count == 1
    )

    if not stripped:
        status = "empty_response"
    elif open_tags == 0:
        status = "no_tool_call"
    elif close_tags != open_tags:
        status = "malformed_tool_call_tags"
    elif json_tool_count == 0:
        status = "bad_tool_call_json"
    elif valid_tool_count == 0 or valid_action_count == 0:
        status = "invalid_tool_call_args"
    elif action_count <= 0:
        status = "parser_empty_actions"
    elif strict_format_ok:
        status = "ok"
    else:
        status = "ok_non_strict_format"

    broken = status != "ok"
    return {
        "fara15_parse_status": status,
        "fara15_broken": bool(broken),
        "fara15_strict_format_ok": bool(strict_format_ok),
        "fara15_tool_call_open_tags": open_tags,
        "fara15_tool_call_close_tags": close_tags,
        "fara15_json_tool_count": json_tool_count,
        "fara15_action": first_action,
        "format_parse_status": status,
        "format_broken": bool(broken),
    }


_AGENT_STEP_HISTORY_SCALARS = (
    "last_parsed_tool_name",
    "_pending_bash_output",
    "_has_pending_bash_output",
    "_pending_gui_feedback",
)
# Rebuilt from scratch by every ``predict`` rather than appended to, so its
# length carries no history and truncating it would only mangle the debug log.
_AGENT_STEP_HISTORY_IGNORED = frozenset({"last_messages"})


def _snapshot_agent_step_state(agent: Any) -> dict[str, Any]:
    """Record where the agent's per-step history ends before ``predict``.

    ``predict`` commits a turn by appending to several parallel lists, and the
    hybrid agent also drains the pending bash output while building its input.
    Resampling without undoing that would desync the conversation the agent
    rebuilds on the next step.

    Every list attribute is captured instead of a fixed set of names: each agent
    keeps its own (``screenshots`` for Qwen3-VL, ``observations`` and
    ``user_responses`` for Fara, ``step_inputs``/``tool_names`` for MAGE
    hybrid), and a missed one desyncs the history silently rather than loudly.
    """
    return {
        "lengths": {
            name: len(value)
            for name, value in vars(agent).items()
            if isinstance(value, list) and name not in _AGENT_STEP_HISTORY_IGNORED
        },
        "scalars": {
            name: getattr(agent, name)
            for name in _AGENT_STEP_HISTORY_SCALARS
            if hasattr(agent, name)
        },
    }


def _restore_agent_step_state(agent: Any, snapshot: dict[str, Any]) -> None:
    """Drop whatever ``predict`` appended since ``_snapshot_agent_step_state``."""
    for name, length in snapshot["lengths"].items():
        history = getattr(agent, name, None)
        if isinstance(history, list) and len(history) > length:
            del history[length:]
    for name, value in snapshot["scalars"].items():
        setattr(agent, name, value)
    # A list left longer than it started means an agent kept per-step state
    # somewhere this rollback cannot reach; fail loudly rather than train on a
    # misaligned conversation.
    leaked = {
        name: (len(getattr(agent, name)), length)
        for name, length in snapshot["lengths"].items()
        if isinstance(getattr(agent, name, None), list)
        and len(getattr(agent, name)) > length
    }
    if leaked:
        raise RuntimeError(
            f"agent step history not fully rolled back after resample: {leaked}"
        )


def _screenshot_ok(obs: dict[str, Any] | None) -> bool:
    """Agent-agnostic check that an observation carries a decodable screenshot.

    Mirrors the signature check in ``mage_gui_agent.encode_jpeg95`` so the loop can
    detect a bad OSWorld screenshot (None / empty / corrupt bytes from a VM capture
    hiccup) and re-fetch it, instead of crashing inside ``agent.predict``.
    """
    if not obs:
        return False
    s = obs.get("screenshot")
    if not isinstance(s, (bytes, bytearray)) or len(s) < 8:
        return False
    head = bytes(s[:16])
    sigs = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")
    if any(head.startswith(sig) for sig in sigs):
        return True
    return head[:4] == b"RIFF" and head[8:12] == b"WEBP"


def _first_positive_int(*values: Any, default: int) -> int:
    """Return the first value that parses to a positive int, else ``default``.

    Zero, negatives and unparsable values are all rejected and fall through to
    the next candidate (and ultimately to ``default``).  Use
    ``SLIME_CUA_OSWORLD_ARTIFACT_UPLOAD=0`` to switch staging off; these knobs
    only tune the thresholds.
    """
    for value in values:
        if value is None or value == "":
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return default


def _dir_file_stats(path: Path) -> tuple[int, int]:
    """Return ``(file_count, total_bytes)`` for a directory tree."""
    files = 0
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            files += 1
            with contextlib.suppress(OSError):
                total += entry.stat().st_size
    return files, total


def _write_screenshot(obs: dict[str, Any] | None, path: Path) -> None:
    screenshot = obs.get("screenshot") if obs else None
    if screenshot:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(screenshot)


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False))
        f.write("\n")


def _sanitize_action_for_json(action: Any) -> Any:
    if isinstance(action, dict):
        copied = dict(action)
        copied.pop("pending_checks", None)
        return copied
    return action


def _build_file_logger(name: str, path: Path) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, "baseFilename", None) == str(path)
        for handler in log.handlers
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("[%(asctime)s %(levelname)s %(name)s] %(message)s")
        )
        log.addHandler(handler)
    return log


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _optional_int(value: Any | None) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


def _optional_float(value: Any | None) -> float | None:
    if value in (None, "", 0, "0"):
        return None
    parsed = float(value)
    return parsed if parsed > 0 else None


def namespace_from_mapping(data: dict[str, Any]) -> SimpleNamespace:
    """Small helper useful for tests and local scripts."""

    return SimpleNamespace(**data)


def _terminal_turn_evidence(response, actions, parse_metadata, *, step_index, max_steps):
    """Observe the existing parser protocol, never alter response/prompt/actions."""
    from slime_bridge.terminal_protocol import failure_declaration
    declared, count = failure_declaration(response or "")
    single_valid = (count == 1 and declared
        and parse_metadata.get("format_parse_status") == "ok"
        and parse_metadata.get("format_broken") is False and actions == ["FAIL"])
    return {"terminal_turn_contract": 2, "runtime_max_steps": max_steps,
        "runtime_reached_step": step_index + 1, "terminal_response_received": True,
        "final_response_contract": 1, "runtime_response_executed": False,
        "runtime_failure_termination": None,
        "terminal_failure_declared": bool(declared),
        "terminal_failure_single_valid": bool(single_valid), "terminal_fail_executed": False}
