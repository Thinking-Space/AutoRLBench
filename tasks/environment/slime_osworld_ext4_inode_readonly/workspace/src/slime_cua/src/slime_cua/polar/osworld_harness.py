"""Polar agent harness for the OSWorld Qwen3-VL thinking agent."""

from __future__ import annotations

from typing import Any

from polar.agent.base import BaseHarness
from polar.runtime.models import ExecInput

from .osworld_runtime import RUN_OSWORLD_AGENT_COMMAND, _retry_alias_pair
from .task_payload import DEFAULT_OSWORLD_MAX_STEPS

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Thinking"


class OSWorldHarness(BaseHarness):
    """Launch the OSWorld/Qwen3-VL loop inside :class:`OSWorldRuntime`.

    The harness deliberately contains no GUI prompt or parser logic.  The actual
    prompt, screenshot history handling, OpenAI-compatible model call, response
    parser, and pyautogui conversion are all delegated to OSWorld's
    ``mm_agents.qwen3vl_agent.Qwen3VLAgent``.  This class only tells Polar's
    gateway runtime to run one OSWorld episode and passes tuning knobs via env.
    """

    def run_steps(self, instruction: str) -> list[ExecInput]:
        settings = dict(self.settings or {})
        env = {
            "SLIME_CUA_OSWORLD_INSTRUCTION": instruction,
            "SLIME_CUA_OSWORLD_AGENT_TYPE": str(settings.get("agent_type", "qwen3vl")),
            "SLIME_CUA_OSWORLD_MODEL_NAME": self.model_name or DEFAULT_MODEL,
            "SLIME_CUA_OSWORLD_MAX_STEPS": str(
                settings.get("max_steps", DEFAULT_OSWORLD_MAX_STEPS)
            ),
            "SLIME_CUA_OSWORLD_MAX_TOKENS": str(settings.get("max_tokens", 4096)),
            "SLIME_CUA_OSWORLD_TEMPERATURE": str(settings.get("temperature", 0.7)),
            "SLIME_CUA_OSWORLD_TOP_P": str(settings.get("top_p", 0.8)),
            "SLIME_CUA_OSWORLD_HISTORY_N": str(settings.get("history_n", 4)),
            "SLIME_CUA_OSWORLD_IMAGES_TO_KEEP": str(settings.get("images_to_keep", 1)),
            "SLIME_CUA_OSWORLD_COORDINATE_TYPE": str(
                settings.get("coordinate_type", "relative")
            ),
            "SLIME_CUA_OSWORLD_INITIAL_WAIT_SECONDS": str(
                settings.get("initial_wait_seconds", 60.0)
            ),
            "SLIME_CUA_OSWORLD_SLEEP_AFTER_EXECUTION": str(
                settings.get("sleep_after_execution", 3.0)
            ),
            "SLIME_CUA_OSWORLD_GUI_ACTION_TIMEOUT_SECONDS": _none_to_empty(
                settings.get("gui_action_timeout_seconds")
            ),
            "SLIME_CUA_OSWORLD_RECORD_VIDEO": _bool_str(
                settings.get("record_video", False)
            ),
            "SLIME_CUA_OSWORLD_IMAGE_MAX_LONG_SIDE": _none_to_empty(
                settings.get("image_max_long_side")
            ),
            "SLIME_CUA_OSWORLD_STEP_TIMEOUT_SECONDS": _none_to_empty(
                settings.get("step_timeout_seconds")
            ),
            "SLIME_CUA_OSWORLD_REQUEST_TIMEOUT_SECONDS": str(
                settings.get("request_timeout_seconds", 120.0)
            ),
            "SLIME_CUA_OSWORLD_TIMEOUT_MARGIN_SECONDS": str(
                settings.get("timeout_margin_seconds", 5.0)
            ),
            "SLIME_CUA_OSWORLD_GENERATE_MAX_RETRIES": str(
                settings.get("generate_max_retries", 2)
            ),
            "SLIME_CUA_OSWORLD_GENERATE_503_RETRIES": _none_to_empty(
                settings.get("generate_503_retries")
            ),
            "SLIME_CUA_OSWORLD_GENERATE_503_RETRY_INTERVAL_SECONDS": _none_to_empty(
                settings.get("generate_503_retry_interval_seconds")
            ),
        }
        agent_type = str(settings.get("agent_type", "qwen3vl")).lower().replace("-", "_")
        if agent_type in {"mage_hybrid", "hybrid", "magehybrid"}:
            new, old = _retry_alias_pair(settings, "format_error_retries", "empty_action_retries")
            # Preserve legacy-only origin so runtime kwargs/env precedence stays
            # compatible. New configurations emit only the canonical spelling.
            if new is None and old is not None:
                env["SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES"] = str(old)
            else:
                env["SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES"] = _none_to_empty(new)
        else:
            if settings.get("format_error_retries") is not None:
                raise ValueError("format_error_retries is supported only by MAGE Hybrid")
            env["SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES"] = _none_to_empty(settings.get("empty_action_retries"))
        return [ExecInput(command=RUN_OSWORLD_AGENT_COMMAND, env=env)]


def _bool_str(value: Any) -> str:
    if isinstance(value, str):
        return "true" if value.strip().lower() in {"1", "true", "yes", "on"} else "false"
    return "true" if bool(value) else "false"


def _none_to_empty(value: Any) -> str:
    return "" if value is None else str(value)
