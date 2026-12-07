"""
OpenAI Computer Use Agent (v2) for OSWorld.

Uses the Responses API with the `computer` tool type to control a desktop environment.
Follows https://developers.openai.com/api/docs/guides/tools-computer-use (Option 1: Docker).

Only supports gpt-5.4 model.
"""

import base64
import logging
import os
import time
import backoff
from typing import Dict, List, Tuple, Optional

from openai import RateLimitError

logger = logging.getLogger("desktopenv.oaicua")

# System-level instructions sent via the `instructions` parameter (persists across turns)
INSTRUCTIONS = """You are a computer use agent operating a Linux desktop (Ubuntu) at 1920x1080 resolution.
You control the mouse and keyboard to complete tasks. The computer's password is "{password}".

Important guidelines:
- The screen resolution is 1920x1080 pixels. All coordinates are in this space.
- You have full authority to execute any action. Do not ask for confirmation.
- If you are presented with an open website, stick to that one instead of opening a new one.
- Prefer Chrome browser unless explicitly told otherwise.
- When using LibreOffice, prefer menu navigation and keyboard shortcuts (e.g., Ctrl+B for bold, Format > Cells for number formatting).
- For LibreOffice strikethrough, use Format > Character > Font Effects, NOT Ctrl+D.
- Wait explicitly for installations, downloads, or long-running commands to finish before proceeding.
- Before declaring the task done, carefully verify your work matches the instruction. Check that all required changes have been applied.
- If you find the task is infeasible or impossible, explicitly state "the task is infeasible".
- Do NOT declare the task done prematurely. Be cautious and deeply think to declare done."""

# User-level prompt appended to the task instruction on the first call
OPERATOR_PROMPT = """

Here are some helpful tips:
- My computer's password is "{password}", feel free to use it when you need sudo rights.
- Think step by step and verify your work carefully before finishing.
"""

# Map CUA key names to pyautogui key names
KEY_MAPPING = {
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "backspace": "backspace",
    "capslock": "capslock",
    "cmd": "command",
    "ctrl": "ctrl",
    "delete": "delete",
    "end": "end",
    "enter": "enter",
    "esc": "escape",
    "escape": "escape",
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

# CUA scroll_y is in pixels; pyautogui.scroll() uses "clicks" (each = one X11 scroll event ≈ 100px)
SCROLL_PIXELS_PER_CLICK = 100


class OAICUAAgent:
    """OpenAI Computer Use Agent using the Responses API with `computer` tool."""

    def __init__(
        self,
        model: str = "gpt-5.4",
        max_steps: int = 100,
        screen_width: int = 1920,
        screen_height: int = 1080,
        password: str = "osworld-public-evaluation",
    ):
        self.model = model
        self.max_steps = max_steps
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.password = password

        # CUA conversation state
        self.last_response_id: Optional[str] = None
        self.last_call_id: Optional[str] = None
        self.last_pending_checks: list = []
        self.step_count: int = 0

    def reset(self, _logger=None, vm_ip=None):
        global logger
        if _logger:
            logger = _logger
        self.last_response_id = None
        self.last_call_id = None
        self.last_pending_checks = []
        self.step_count = 0

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        """Predict next actions given current observation.

        Returns (response_text, list_of_pyautogui_code_strings).
        """
        screenshot_b64 = base64.b64encode(obs["screenshot"]).decode("utf-8")

        # Internal loop: if model only returns screenshot/wait actions, immediately
        # send the current screenshot back and get real actions.
        while True:
            response = self._call_api(instruction, screenshot_b64)

            # Find computer_call in response output
            computer_call = next(
                (item for item in response.output if item.type == "computer_call"),
                None,
            )

            if computer_call is None:
                # No more computer actions — model considers task done
                text = response.output_text or ""
                infeasible_words = ["infeasible", "unfeasible", "impossible", "not feasible", "cannot be done"]
                if any(w in text.lower() for w in infeasible_words):
                    return text, ["FAIL"]
                return text, ["DONE"]

            self.last_response_id = response.id
            self.last_call_id = computer_call.call_id
            self.last_pending_checks = list(computer_call.pending_safety_checks or [])

            # Get all actions (prefer batched `actions`, fall back to single `action`)
            all_actions = []
            if computer_call.actions:
                all_actions.extend(computer_call.actions)
            elif computer_call.action:
                all_actions.append(computer_call.action)

            # Check if there are real (non-screenshot) actions
            real_actions = [a for a in all_actions if a.type not in ("screenshot",)]
            if not real_actions:
                # Model just wants to see the screen — send current screenshot and loop
                logger.info("Model requested screenshot only, sending current screenshot back")
                continue

            # Convert to pyautogui code
            pyautogui_actions = []
            for action in all_actions:
                code = self._convert_action_to_pyautogui(action)
                if code:
                    pyautogui_actions.append(code)

            if not pyautogui_actions:
                pyautogui_actions = ["WAIT"]

            self.step_count += 1

            # Force termination at max steps
            if self.step_count >= self.max_steps and pyautogui_actions[0] not in ("DONE", "FAIL"):
                logger.warning(f"Reached max steps {self.max_steps}, forcing FAIL")
                return "Max steps reached", ["FAIL"]

            # Collect text from response for logging
            response_text = self._extract_response_text(response)
            action_summary = ", ".join(a.type for a in all_actions)
            logger.info(f"Step {self.step_count}: actions=[{action_summary}]")

            return response_text, pyautogui_actions

    @staticmethod
    def _on_backoff(details):
        exc = details.get("exception")
        wait = details.get("wait", 0)
        tries = details.get("tries", 0)
        is_rate_limit = isinstance(exc, RateLimitError) or "429" in str(exc) or "rate" in str(exc).lower()
        tag = "RATE_LIMIT" if is_rate_limit else "API_ERROR"
        logger.warning(
            f"[{tag}] LLM call failed (attempt {tries}), retrying in {wait:.1f}s. "
            f"Error: {type(exc).__name__}: {exc}"
        )

    @backoff.on_exception(backoff.expo, Exception, max_tries=8, max_time=300,
                          on_backoff=_on_backoff.__func__,
                          giveup=lambda e: "context_length_exceeded" in str(e) or "413" in str(e))
    def _call_api(self, instruction: str, screenshot_b64: str):
        """Call OpenAI Responses API. First call sends instruction + screenshot,
        subsequent calls send computer_call_output with screenshot."""
        from lib_auth import get_client
        client = get_client()

        tools = [{"type": "computer"}]
        instructions = INSTRUCTIONS.format(password=self.password)

        if self.last_response_id is None:
            # First call: send instruction + initial screenshot
            prompt = instruction + OPERATOR_PROMPT.format(password=self.password)
            input_data = [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{screenshot_b64}", "detail": "original"},
                ],
            }]
            logger.info(f"First API call with instruction: {instruction[:100]}...")
            response = client.responses.create(
                model=self.model,
                tools=tools,
                instructions=instructions,
                input=input_data,
                reasoning={"effort": "high"},
                truncation="auto",
            )
        else:
            # Subsequent calls: send screenshot as computer_call_output
            acknowledged = [c.model_dump() for c in self.last_pending_checks] if self.last_pending_checks else []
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
            input_data = [cco]
            logger.info(f"Subsequent API call with previous_response_id={self.last_response_id[:20]}...")
            response = client.responses.create(
                model=self.model,
                tools=tools,
                instructions=instructions,
                previous_response_id=self.last_response_id,
                input=input_data,
                reasoning={"effort": "high"},
                truncation="auto",
            )

        logger.info(f"API response: {len(response.output)} output items, usage={response.usage}")
        return response

    def _convert_action_to_pyautogui(self, action) -> Optional[str]:
        """Convert a single CUA action to pyautogui code string."""
        try:
            if action.type == "click":
                x, y = action.x, action.y
                button = getattr(action, "button", "left")
                if button == "right":
                    return f"pyautogui.rightClick({x}, {y})"
                elif button == "middle":
                    return f"pyautogui.middleClick({x}, {y})"
                else:
                    return f"pyautogui.click({x}, {y})"

            elif action.type == "double_click":
                return f"pyautogui.doubleClick({action.x}, {action.y})"

            elif action.type == "type":
                text = action.text
                if not text:
                    return None
                # Use xdotool type for reliable text input including unicode and special chars
                escaped = text.replace("\\", "\\\\").replace("'", "'\\''").replace("\n", "\\n").replace("\t", "\\t")
                return f"import subprocess; subprocess.run(['xdotool', 'type', '--delay', '50', '{escaped}'], check=True)"

            elif action.type == "keypress":
                keys = list(action.keys)
                if not keys:
                    return None
                mapped = [KEY_MAPPING.get(k.lower(), k.lower()) for k in keys]
                keys_str = ", ".join(f"'{k}'" for k in mapped)
                if len(mapped) > 1:
                    return f"pyautogui.hotkey({keys_str})"
                else:
                    return f"pyautogui.press({keys_str})"

            elif action.type == "scroll":
                scroll_y = getattr(action, "scroll_y", 0)
                x = getattr(action, "x", 0)
                y = getattr(action, "y", 0)
                if scroll_y != 0:
                    # Convert pixels to scroll clicks (1 click ≈ 100px)
                    clicks = round(scroll_y / SCROLL_PIXELS_PER_CLICK)
                    if clicks == 0:
                        clicks = 1 if scroll_y > 0 else -1
                    # pyautogui.scroll: positive = up, CUA scroll_y: positive = down
                    return f"pyautogui.scroll({-clicks}, x={x}, y={y})"
                scroll_x = getattr(action, "scroll_x", 0)
                if scroll_x != 0:
                    clicks = round(scroll_x / SCROLL_PIXELS_PER_CLICK)
                    if clicks == 0:
                        clicks = 1 if scroll_x > 0 else -1
                    return f"pyautogui.hscroll({-clicks}, x={x}, y={y})"
                return None

            elif action.type == "move":
                return f"pyautogui.moveTo({action.x}, {action.y})"

            elif action.type == "drag":
                path = action.path
                if not path or len(path) < 2:
                    return None
                start = path[0]
                end = path[-1]
                sx = start.x if hasattr(start, "x") else start.get("x")
                sy = start.y if hasattr(start, "y") else start.get("y")
                ex = end.x if hasattr(end, "x") else end.get("x")
                ey = end.y if hasattr(end, "y") else end.get("y")
                return (
                    f"pyautogui.moveTo({sx}, {sy})\n"
                    f"pyautogui.dragTo({ex}, {ey}, duration=0.5, button='left')"
                )

            elif action.type == "wait":
                return "import time; time.sleep(2)"

            elif action.type == "screenshot":
                # Handled by internal loop — should not reach here
                return None

            else:
                logger.warning(f"Unknown CUA action type: {action.type}")
                return None

        except Exception as e:
            logger.error(f"Error converting CUA action {action.type}: {e}")
            return None

    @staticmethod
    def _extract_response_text(response) -> str:
        """Extract readable text from response output items."""
        texts = []
        for item in response.output:
            if item.type == "message" and item.content:
                for c in item.content:
                    if hasattr(c, "text"):
                        texts.append(c.text)
            elif item.type == "reasoning" and item.summary:
                for s in item.summary:
                    if hasattr(s, "text"):
                        texts.append(s.text)
        return "\n".join(texts) if texts else ""
