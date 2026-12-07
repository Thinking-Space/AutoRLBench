"""Helpers for constructing Polar OSWorld task requests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from .osworld_file_cache_mirror import mirror_env

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Thinking"
DEFAULT_OSWORLD_MAX_STEPS = 50
DEFAULT_GUI_ACTION_TIMEOUT_SECONDS = 30.0


def validate_gui_action_timeout(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("gui_action_timeout_seconds must be finite and in (0, 120]")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("gui_action_timeout_seconds must be finite and in (0, 120]") from exc
    if not math.isfinite(value) or not 0 < value <= 120:
        raise ValueError("gui_action_timeout_seconds must be finite and in (0, 120]")
    return value


def load_osworld_example(
    *,
    osworld_repo: str | Path,
    domain: str | None = None,
    example_id: str | None = None,
    task_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load one official OSWorld task JSON."""
    if task_config_path is not None:
        path = Path(task_config_path).expanduser()
    else:
        if not domain or not example_id:
            raise ValueError("domain and example_id are required when task_config_path is omitted")
        path = (
            Path(osworld_repo).expanduser()
            / "evaluation_examples"
            / "examples"
            / domain
            / f"{example_id}.json"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_polar_task_payload(
    *,
    task_config: dict[str, Any],
    num_samples: int = 1,
    task_id: str | None = None,
    model_name: str = DEFAULT_MODEL,
    processor_model_name: str | None = None,
    agent_type: str = "qwen3vl",
    osworld_repo_on_cpu: str = "/workspace/src/slime_cua/3rd_party/Custom-OSWorld-Verified",
    judge_functions_path_on_cpu: str | None = None,
    path_to_vm_on_cpu: str | None = "/workspace/assets/Ubuntu.qcow2",
    provider_name: str = "docker",
    max_steps: int = DEFAULT_OSWORLD_MAX_STEPS,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    top_p: float = 0.8,
    history_n: int | None = None,
    images_to_keep: int | None = None,
    timeout_seconds: float = 1800.0,
    initial_wait_seconds: float = 60.0,
    eval_wait_seconds: float = 20.0,
    require_success_termination_for_eval: bool = False,
    non_success_termination_reward_coefficient: float = 0.5,
    sleep_after_execution: float = 3.0,
    gui_action_timeout_seconds: float = DEFAULT_GUI_ACTION_TIMEOUT_SECONDS,
    screen_width: int = 1920,
    screen_height: int = 1080,
    image_max_long_side: int | None = None,
    record_video: bool = False,
    enable_proxy: bool = False,
    bootstrap_hybrid_guest: bool = True,
    bootstrap_hybrid_python_deps: bool = True,
    disable_hybrid_idle_lock: bool = True,
    step_timeout_seconds: float | None = None,
    request_timeout_seconds: float = 120.0,
    timeout_margin_seconds: float = 5.0,
    generate_max_retries: int = 2,
    init_timeout_seconds: float = 600.0,
    build_grace_seconds: float = 300.0,
    eval_grace_seconds: float = 300.0,
    artifact_upload_enabled: bool = True,
    artifact_upload_staging_root: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a Polar ``TaskRequest`` JSON payload for OSWorld rollout."""
    osworld_task_id = task_config.get("new_id") or task_config.get("id") or "task"
    task_id = task_id or f"osworld-{osworld_task_id}"
    normalized_agent_type = str(agent_type or "qwen3vl").lower().replace("-", "_")
    if normalized_agent_type in {"hybrid", "magehybrid"}:
        normalized_agent_type = "mage_hybrid"
    if history_n is not None:
        effective_history_n = int(history_n)
    elif normalized_agent_type == "mage_hybrid":
        effective_history_n = 3
    elif normalized_agent_type == "mage":
        effective_history_n = 10
    elif normalized_agent_type == "fara15":
        # Upstream Fara 1.5 keeps every text turn and only trims screenshots;
        # 0 preserves that, while a positive value applies a text window.
        effective_history_n = 0
    else:
        effective_history_n = 4
    if images_to_keep is not None:
        effective_images_to_keep = int(images_to_keep)
    elif normalized_agent_type == "mage_hybrid":
        effective_images_to_keep = 3
    else:
        # Fara15AgentConfig.max_n_images defaults to 3.
        effective_images_to_keep = 3 if normalized_agent_type == "fara15" else 1
    gui_action_timeout_seconds = validate_gui_action_timeout(gui_action_timeout_seconds)
    # This standalone payload helper need not import the optional Polar bridge.
    # This helper ships in the standalone slime_cua wheel, without the optional
    # vendored bridge. Keep its public argument validation dependency-free.
    coefficient = non_success_termination_reward_coefficient
    if type(coefficient) not in (int, float) or not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
        raise ValueError("non_success_termination_reward_coefficient must be a finite number in [0, 1]")
    non_success_termination_reward_coefficient = float(coefficient)
    if type(require_success_termination_for_eval) is not bool:
        raise ValueError("require_success_termination_for_eval must be a boolean")
    effective_processor_model_name = str(processor_model_name or model_name)
    runtime_kwargs: dict[str, Any] = {
        "task_config": task_config,
        "agent_type": normalized_agent_type,
        "osworld_repo": osworld_repo_on_cpu,
        "path_to_vm": path_to_vm_on_cpu,
        "provider_name": provider_name,
        "headless": True,
        "screen_width": screen_width,
        "screen_height": screen_height,
        "max_steps": max_steps,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "history_n": effective_history_n,
        "images_to_keep": effective_images_to_keep,
        "initial_wait_seconds": initial_wait_seconds,
        "eval_wait_seconds": eval_wait_seconds,
        "sleep_after_execution": sleep_after_execution,
        "gui_action_timeout_seconds": gui_action_timeout_seconds,
        "record_video": record_video,
        "enable_proxy": bool(enable_proxy),
        "bootstrap_hybrid_guest": bool(bootstrap_hybrid_guest),
        "bootstrap_hybrid_python_deps": bool(bootstrap_hybrid_python_deps),
        "disable_hybrid_idle_lock": bool(disable_hybrid_idle_lock),
        "action_space": "pyautogui",
        "require_a11y_tree": False,
        "coordinate_type": "relative",
        "enable_thinking": True,
        "thinking_budget": max_tokens,
        "processor_model_name": effective_processor_model_name,
        "image_output_format": (
            "JPEG" if normalized_agent_type in {"mage", "mage_hybrid"} else "PNG"
        ),
        "image_jpeg_quality": 95,
        "image_max_long_side": image_max_long_side,
        "step_timeout_seconds": step_timeout_seconds,
        "request_timeout_seconds": request_timeout_seconds,
        "timeout_margin_seconds": timeout_margin_seconds,
        "generate_max_retries": generate_max_retries,
        # Gateway-side artifact capture.  The gateway deletes each session
        # directory immediately after pushing the result, so OSWorldRuntime.stop()
        # claims the per-step screenshots and traj.jsonl into a staging root that
        # scripts/polar/osworld_artifact_uploader.sh drains to Blob.
        "artifact_upload_enabled": bool(artifact_upload_enabled),
        "artifact_upload_task_id": task_id,
        "artifact_upload_batch_id": str((metadata or {}).get("batch_id") or ""),
    }
    if judge_functions_path_on_cpu not in (None, ""):
        runtime_kwargs["judge_functions_path"] = str(judge_functions_path_on_cpu)
    if artifact_upload_staging_root:
        runtime_kwargs["artifact_upload_staging_root"] = str(artifact_upload_staging_root)
    if path_to_vm_on_cpu in (None, ""):
        runtime_kwargs.pop("path_to_vm", None)
    if image_max_long_side in (None, 0, ""):
        runtime_kwargs.pop("image_max_long_side", None)

    file_cache_mirror_env = mirror_env(os.environ)

    return {
        "task_id": task_id,
        "instruction": task_config.get("instruction", ""),
        "num_samples": int(num_samples),
        "timeout_seconds": float(timeout_seconds),
        "runtime": {
            # Pydantic currently constrains this field to docker|apptainer even
            # when import_path is used.  The import_path class below is what
            # actually runs.
            "backend": "docker",
            "image": "osworld-runtime-placeholder",
            "network": "host",
            "workdir": "/polar/session",
            "env": file_cache_mirror_env,
            "import_path": "slime_cua.polar.osworld_runtime:OSWorldRuntime",
            "kwargs": runtime_kwargs,
        },
        "agent": {
            "import_path": "slime_cua.polar.osworld_harness:OSWorldHarness",
            "model_name": model_name,
            "settings": {
                "agent_type": normalized_agent_type,
                "processor_model_name": effective_processor_model_name,
                "max_steps": max_steps,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "history_n": effective_history_n,
                "images_to_keep": effective_images_to_keep,
                "coordinate_type": "relative",
                "initial_wait_seconds": initial_wait_seconds,
                "sleep_after_execution": sleep_after_execution,
                "gui_action_timeout_seconds": gui_action_timeout_seconds,
                "record_video": record_video,
                "bootstrap_hybrid_guest": bool(bootstrap_hybrid_guest),
                "bootstrap_hybrid_python_deps": bool(
                    bootstrap_hybrid_python_deps
                ),
                "disable_hybrid_idle_lock": bool(disable_hybrid_idle_lock),
                "image_max_long_side": image_max_long_side,
                "step_timeout_seconds": step_timeout_seconds,
                "request_timeout_seconds": request_timeout_seconds,
                "timeout_margin_seconds": timeout_margin_seconds,
                "generate_max_retries": generate_max_retries,
                "init_timeout_seconds": init_timeout_seconds,
                "run_timeout_seconds": timeout_seconds,
                "build_grace_seconds": build_grace_seconds,
                "eval_grace_seconds": eval_grace_seconds,
            },
        },
        "builder": {"strategy": "slime_cua.polar.osworld_vlm_builder:OSWorldVLMBuilder"},
        "evaluator": {
            "strategy": "slime_cua.polar.osworld_evaluator:OSWorldEvaluator",
            "refresh_runtime": False,
            "config": {"wait_seconds": eval_wait_seconds, "score_on_error": True,
                       "require_success_termination_for_eval": require_success_termination_for_eval,
                       "non_success_termination_reward_coefficient": non_success_termination_reward_coefficient},
        },
        "metadata": {
            "suite": "osworld",
            "osworld_task_id": osworld_task_id,
            "osworld_source_task_id": task_config.get("id"),
            "agent_type": normalized_agent_type,
            **(metadata or {}),
        },
    }
