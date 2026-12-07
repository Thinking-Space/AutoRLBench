"""
GPT-5.4 Desktop Agent for OSWorld.

Adapted from https://github.com/xlang-ai/OSWorld/blob/main/mm_agents/gpt54_agent.py
to match the OAICUAAgent interface pattern (no env in constructor, predict returns
pyautogui strings, no step method).

Uses the Responses API with the `computer` tool type.

Environment variables:
    OPENAI_BASE_URL  - e.g. https://openai.example.invalid/openai/v1
    (Auth is handled by lib_auth: Azure AD token or OPENAI_API_KEY env var)
"""

import base64
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("desktopenv.agent")

OPERATOR_PROMPT = """

Here are some helpful tips:
- You are operating an {PLATFORM} desktop with internet access.
- My computer password is "{CLIENT_PASSWORD}" when sudo is needed.
- The current date is {CURRENT_DATE}.
- The home directory is "{HOME_DIR}".
- Stick to the website or application already opened for the task when possible.
- Prefer Chrome over Firefox/Chromium unless the task says otherwise.
- You can act without asking for confirmation.
- If content may be off-screen, scroll or zoom out before deciding it is unavailable.
- When possible, bundle multiple GUI actions into one computer-use turn.
- If the task is infeasible because of missing apps, permissions, contradictory requirements, or other hard blockers, output exactly "[INFEASIBLE]".

CRITICAL RULES — STRICTLY FORBIDDEN:
- NEVER type "javascript:" in the browser address bar. You must interact with web pages exclusively through GUI actions (clicking, typing into form fields, scrolling, keyboard shortcuts).
- NEVER type "view-source:" in the browser address bar. Do not inspect page source code.
- NEVER open a terminal/console to run JavaScript, read localStorage/sessionStorage, or manipulate the DOM programmatically.
- NEVER use document.querySelector, document.getElementById, localStorage, sessionStorage, or any DOM/JS API.
- You are a GUI agent. Complete all tasks using only mouse clicks, keyboard input into visible UI elements, and standard keyboard shortcuts (Ctrl+F, Ctrl+A, etc.).
"""

# Key name mapping from CUA to pyautogui
KEY_MAPPING = {
    "alt": "alt",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "backspace": "backspace",
    "capslock": "capslock",
    "cmd": "command",
    "command": "command",
    "ctrl": "ctrl",
    "delete": "delete",
    "end": "end",
    "enter": "enter",
    "esc": "esc",
    "home": "home",
    "insert": "insert",
    "option": "option",
    "pagedown": "pagedown",
    "pageup": "pageup",
    "shift": "shift",
    "space": "space",
    "super": "super",
    "tab": "tab",
    "win": "win",
}


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_model_dump(item) for item in value]
    if isinstance(value, dict):
        return {key: _model_dump(item) for key, item in value.items()}
    return value


def _preview_text(text: str, limit: int = 120) -> str:
    sanitized = text.replace("\n", "\\n")
    if len(sanitized) <= limit:
        return sanitized
    return sanitized[:limit] + "..."


def _get_field(value: Any, field: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(field, default)
    return getattr(value, field, default)


def _sanitize_for_log(value: Any) -> Any:
    """Strip oversized payloads like base64 screenshots before logging."""
    value = _model_dump(value)
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if key == "image_url" and isinstance(item, str) and item.startswith("data:image/"):
                sanitized[key] = "<image>"
            else:
                sanitized[key] = _sanitize_for_log(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_log(item) for item in value]
    return value


class GPT54Agent:
    """GPT-5.4 Computer Use Agent using the Responses API with `computer` tool.

    Matches the OAICUAAgent interface:
    - predict(instruction, obs) -> (response_text, list_of_pyautogui_strings)
    - reset(_logger, vm_ip) -> None
    - No env dependency, no step() method
    """

    def __init__(
        self,
        model: str = "gpt-5.4",
        max_steps: int = 100,
        screen_width: int = 1920,
        screen_height: int = 1080,
        password: str = "osworld-public-evaluation",
        reasoning_effort: str = "xhigh",
        max_tokens: Optional[int] = None,
        top_p: float = 0.9,
        temperature: float = 0.5,
    ):
        self.model = model
        self.max_steps = max_steps
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.password = password
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature

        self.tools = [{"type": "computer"}]

        self.previous_response_id: Optional[str] = None
        self.last_call_id: Optional[str] = None
        self.last_pending_checks: list = []
        self.step_count: int = 0

    def reset(self, _logger=None, vm_ip=None):
        global logger
        if _logger:
            logger = _logger
        self.previous_response_id = None
        self.last_call_id = None
        self.last_pending_checks = []
        self.step_count = 0

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str], Dict]:
        """Predict next actions given current observation.

        Returns (response_text, list_of_pyautogui_code_strings, info_dict).
        info_dict contains reasoning content, usage, and raw output.
        Special actions: "DONE", "FAIL", "WAIT".
        """
        screenshot_b64 = base64.b64encode(obs["screenshot"]).decode("utf-8")

        # Internal loop: if model only returns screenshot actions, immediately
        # send the current screenshot back and get real actions.
        while True:
            response = self._call_api(instruction, screenshot_b64)

            # Find computer_call in response output
            raw_output = _get_field(response, "output", []) or []
            computer_call = None
            responses = []
            reasoning_parts = []
            infeasible_message = False

            for item in raw_output:
                item_type = _get_field(item, "type")
                if item_type == "message":
                    message_text = self._message_text(item)
                    if message_text:
                        responses.append(message_text)
                        lower = message_text.lower()
                        if "[infeasible]" in lower or any(
                            token in lower
                            for token in ["infeasible", "unfeasible", "impossible", "cannot be done", "not feasible"]
                        ):
                            infeasible_message = True
                elif item_type == "reasoning":
                    reasoning_text = self._reasoning_text(item)
                    if reasoning_text:
                        responses.append(reasoning_text)
                        reasoning_parts.append(reasoning_text)
                elif item_type == "computer_call":
                    computer_call = item

            response_text = "\n".join([r for r in responses if r])

            # Build info_dict with reasoning and usage
            usage = _model_dump(_get_field(response, "usage", {})) or {}
            info_dict = {
                "reasoning": "\n".join(reasoning_parts) if reasoning_parts else "",
                "raw_output": _sanitize_for_log(_model_dump(raw_output)),
                "usage": {
                    "input_tokens": _get_field(usage, "input_tokens", 0),
                    "output_tokens": _get_field(usage, "output_tokens", 0),
                },
                "response_id": _get_field(response, "id"),
            }

            if computer_call is None:
                # No more computer actions — model considers task done
                if infeasible_message:
                    return response_text, ["FAIL"], info_dict
                return response_text, ["DONE"], info_dict

            self.previous_response_id = _get_field(response, "id")
            call_id = _get_field(computer_call, "call_id", "")
            self.last_call_id = call_id
            pending_checks = _model_dump(_get_field(computer_call, "pending_safety_checks", []))
            self.last_pending_checks = pending_checks

            # Get all actions
            raw_actions = _get_field(computer_call, "actions")
            if raw_actions is None:
                single_action = _get_field(computer_call, "action")
                raw_actions = [single_action] if single_action is not None else []
            raw_actions = list(raw_actions)

            # Check if there are real (non-screenshot) actions
            real_actions = [a for a in raw_actions if _get_field(a, "type") not in ("screenshot",)]
            if not real_actions:
                logger.info("Model requested screenshot only, sending current screenshot back")
                continue

            # Convert to pyautogui code
            pyautogui_actions = []
            for raw_action in raw_actions:
                action_info = self._action_to_dict(raw_action)
                logger.info("Raw tool action: %s", _sanitize_for_log(action_info))
                code = self._convert_action_to_pyautogui(
                    action_info["type"], action_info["args"]
                )
                if code:
                    pyautogui_actions.append(code)

            if not pyautogui_actions:
                pyautogui_actions = ["WAIT"]

            self.step_count += 1

            # Force termination at max steps
            if self.step_count >= self.max_steps and pyautogui_actions[0] not in ("DONE", "FAIL"):
                logger.warning(f"Reached max steps {self.max_steps}, forcing FAIL")
                return "Max steps reached", ["FAIL"], info_dict

            logger.info(f"Step {self.step_count}: {len(pyautogui_actions)} action(s)")
            return response_text, pyautogui_actions, info_dict

    def _call_api(self, instruction: str, screenshot_b64: str):
        """Call OpenAI Responses API with retry logic."""
        retry_count = 0
        last_error = None
        while retry_count < 5:
            try:
                from lib_auth import get_client
                client = get_client()

                home_dir = "/home/user"
                instructions = OPERATOR_PROMPT.format(
                    CLIENT_PASSWORD=self.password,
                    CURRENT_DATE=datetime.now().strftime("%A, %B %d, %Y"),
                    HOME_DIR=home_dir,
                    PLATFORM="ubuntu",
                )

                if self.previous_response_id is None:
                    # First call: send instruction + initial screenshot
                    request_input = [{
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": instruction},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{screenshot_b64}",
                                "detail": "original",
                            },
                        ],
                    }]
                    logger.info(f"First API call with instruction: {instruction[:100]}...")
                else:
                    # Subsequent calls: send screenshot as computer_call_output
                    acknowledged = self.last_pending_checks or []
                    cco = {
                        "type": "computer_call_output",
                        "call_id": self.last_call_id,
                        "output": {
                            "type": "computer_screenshot",
                            "image_url": f"data:image/png;base64,{screenshot_b64}",
                            "detail": "original",
                        },
                    }
                    if acknowledged:
                        cco["acknowledged_safety_checks"] = acknowledged
                    request_input = [cco]
                    logger.info(
                        f"Subsequent API call with previous_response_id="
                        f"{self.previous_response_id[:20] if self.previous_response_id else 'None'}..."
                    )

                request = {
                    "model": self.model,
                    "instructions": instructions,
                    "input": request_input,
                    "tools": self.tools,
                    "parallel_tool_calls": False,
                    "reasoning": {
                        "effort": self.reasoning_effort,
                        "summary": "concise",
                    },
                    "truncation": "auto",
                }
                if self.max_tokens is not None:
                    request["max_output_tokens"] = self.max_tokens
                if self.previous_response_id:
                    request["previous_response_id"] = self.previous_response_id

                response = client.responses.create(**request)

                response_error = _get_field(_get_field(response, "error", {}), "message")
                if response_error:
                    raise RuntimeError(response_error)
                if _get_field(response, "status") == "failed":
                    raise RuntimeError("Responses API request failed.")

                logger.info("Received GPT-5.4 response, output items: %d",
                            len(_get_field(response, "output", []) or []))
                return response
            except Exception as exc:
                last_error = exc
                retry_count += 1
                is_rate_limit = "429" in str(exc) or "rate" in str(exc).lower() or "too many" in str(exc).lower()
                wait_time = 60 if is_rate_limit else min(5, retry_count * 2)
                tag = "RATE_LIMIT" if is_rate_limit else "API_ERROR"
                logger.error("[%s] GPT54Agent call failed (attempt %d/5): %s. Retrying in %ds...", tag, retry_count, exc, wait_time)
                time.sleep(wait_time)
        raise RuntimeError(f"OpenAI API failed too many times: {last_error}")

    def _action_to_dict(self, action: Any) -> Dict[str, Any]:
        if isinstance(action, dict):
            action_type = action.get("type")
            action_args = {k: _model_dump(v) for k, v in action.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        if hasattr(action, "model_dump"):
            raw = action.model_dump()
            action_type = raw.get("type")
            action_args = {k: _model_dump(v) for k, v in raw.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        if hasattr(action, "to_dict"):
            raw = action.to_dict()
            action_type = raw.get("type")
            action_args = {k: _model_dump(v) for k, v in raw.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        action_type = getattr(action, "type", None)
        action_args: Dict[str, Any] = {}
        for attr in dir(action):
            if attr.startswith("_") or attr == "type":
                continue
            try:
                action_args[attr] = _model_dump(getattr(action, attr))
            except Exception:
                continue
        return {"type": action_type, "args": action_args}

    def _convert_drag_path(self, args: Dict[str, Any]) -> Optional[str]:
        path = args.get("path")
        if not path and args.get("from") and args.get("to"):
            path = [args["from"], args["to"]]
        if not path or len(path) < 2:
            return None

        def point_xy(point: Any) -> Tuple[Any, Any]:
            if isinstance(point, (list, tuple)) and len(point) == 2:
                return point[0], point[1]
            if isinstance(point, dict):
                return point.get("x"), point.get("y")
            return getattr(point, "x", None), getattr(point, "y", None)

        first_x, first_y = point_xy(path[0])
        if first_x is None or first_y is None:
            return None

        commands = [f"import pyautogui\npyautogui.moveTo({first_x}, {first_y})"]
        for point in path[1:]:
            x, y = point_xy(point)
            if x is None or y is None:
                return None
            commands.append(f"pyautogui.dragTo({x}, {y}, duration=0.2, button='left')")
        return "\n".join(commands)

    def _typing_strategy(self, text: str) -> str:
        if text == "":
            return "empty"
        if not text.isascii():
            return "clipboard"
        if "\n" in text:
            return "multiline_ascii"
        if text.isascii():
            return "single_line_ascii"
        return "clipboard"

    def _build_multiline_ascii_type_command(self, text: str) -> str:
        commands = ["import pyautogui"]
        lines = text.split("\n")
        for index, line in enumerate(lines):
            if line:
                commands.append(f"pyautogui.typewrite({repr(line)}, interval=0.03)")
            if index < len(lines) - 1:
                commands.append("pyautogui.press('enter')")
        return "\n".join(commands)

    def _build_clipboard_paste_command(self, text: str, paste_keys: Tuple[str, ...] = ("ctrl", "v")) -> str:
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        keys = ", ".join(repr(key) for key in paste_keys)
        return (
            "import base64, time, pyautogui, pyperclip\n"
            f"_text = base64.b64decode('{encoded}').decode('utf-8')\n"
            "pyperclip.copy(_text)\n"
            "time.sleep(0.1)\n"
            f"pyautogui.hotkey({keys})\n"
            "time.sleep(0.1)"
        )

    def _convert_action_to_pyautogui(self, action_type: str, args: Dict[str, Any]) -> Optional[str]:
        if not action_type:
            return None

        try:
            if action_type == "click":
                x = args.get("x")
                y = args.get("y")
                button = args.get("button", "left")
                if x is None or y is None:
                    return None
                if button not in ["left", "middle", "right"]:
                    button = "left"
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({x}, {y})\n"
                    f"pyautogui.click(button='{button}')"
                )

            if action_type == "double_click":
                x = args.get("x")
                y = args.get("y")
                if x is None or y is None:
                    return None
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({x}, {y})\n"
                    f"pyautogui.doubleClick()"
                )

            if action_type == "move":
                x = args.get("x")
                y = args.get("y")
                if x is None or y is None:
                    return None
                return f"import pyautogui\npyautogui.moveTo({x}, {y})"

            if action_type == "drag":
                return self._convert_drag_path(args)

            if action_type == "type":
                text = args.get("text", "")
                if text == "":
                    return "import time\ntime.sleep(0.1)"
                strategy = self._typing_strategy(text)
                if strategy == "multiline_ascii":
                    return self._build_multiline_ascii_type_command(text)
                if strategy == "clipboard":
                    return self._build_clipboard_paste_command(text)
                return f"import pyautogui\npyautogui.typewrite({repr(text)}, interval=0.03)"

            if action_type == "keypress":
                keys = args.get("keys")
                if not keys and args.get("key"):
                    keys = [args.get("key")]
                if not keys:
                    return None
                if not isinstance(keys, (list, tuple)):
                    keys = [keys]
                mapped_keys = []
                for key in keys:
                    normalized = KEY_MAPPING.get(str(key).lower(), str(key).lower())
                    mapped_keys.append(normalized)
                keys_str = ", ".join([repr(key) for key in mapped_keys])
                return f"import pyautogui\npyautogui.hotkey({keys_str})"

            if action_type == "scroll":
                x = args.get("x")
                y = args.get("y")
                scroll_x = int(
                    args.get("scroll_x")
                    or args.get("delta_x")
                    or args.get("deltaX")
                    or 0
                )
                scroll_y = int(
                    args.get("scroll_y")
                    or args.get("delta_y")
                    or args.get("deltaY")
                    or 0
                )
                position = f", x={x}, y={y}" if x is not None and y is not None else ""
                if scroll_y:
                    return f"import pyautogui\npyautogui.scroll({scroll_y * -1}{position})"
                if scroll_x:
                    return f"import pyautogui\npyautogui.hscroll({scroll_x * -1}{position})"
                return None

            if action_type == "wait":
                secs = max(0.1, float(args.get("ms", 1000)) / 1000.0)
                return f"import time\ntime.sleep({secs})"

            if action_type == "screenshot":
                return "import time\ntime.sleep(0.1)"
        except Exception:
            logger.exception("Failed to convert GPT-5.4 computer action: %s", action_type)
            return None

        logger.warning("Unsupported GPT-5.4 computer action: %s", action_type)
        return None

    def _message_text(self, item: Any) -> str:
        content = _get_field(item, "content", [])
        if not content:
            return ""
        if isinstance(content, list):
            parts = []
            for part in content:
                part_type = _get_field(part, "type")
                if part_type == "output_text":
                    parts.append(_get_field(part, "text", ""))
            return "\n".join([part for part in parts if part])
        return str(content)

    def _reasoning_text(self, item: Any) -> str:
        summary = _get_field(item, "summary", [])
        if not summary:
            return ""
        if isinstance(summary, list):
            parts = []
            for part in summary:
                text = _get_field(part, "text", "")
                if text:
                    parts.append(text)
            return "\n".join(parts)
        return str(summary)
