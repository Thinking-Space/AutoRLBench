"""Fara1.5 computer-use agent for OSWorld.

Port of the upstream Microsoft FARA 1.5 inference harness
(https://github.com/microsoft/fara, ``src/fara/agents/fara/fara15_agent.py`` +
``src/fara/agents/fara/_prompts.py``) onto OSWorld's ``predict(instruction, obs)
-> (response, pyautogui_actions)`` contract.

What is reproduced byte-for-byte from upstream
----------------------------------------------
* The system prompt: ``FARA_QWEN35_IDENTITY`` + ``CRITICAL_POINTS_FARA_1_5`` +
  ``FN_CALL_FORMAT`` rendered through the Nous fn-call template with the
  ``FaraBrowserComputerUse`` schema.  ``build_system_prompt()`` reproduces the
  exact string upstream emits; ``REFERENCE_SYSTEM_PROMPT_SHA256`` pins it and
  ``tests/test_fara15_agent.py`` asserts equality against the upstream repo.
* The screenshot geometry: ``smart_resize`` with ``factor = patch_size *
  merge_size = 32``, ``min_pixels=3136``, ``max_pixels=12845056``.
* The coordinate space: the model emits coordinates in a fixed
  ``FARA_DISPLAY_SIZE`` (=1000) square, mapped back with
  ``x_px = x * viewport_width / 1000`` (upstream ``proc_coords``).  Note this is
  ``/1000 * width``, *not* MAGE's ``/999 * (width - 1)``.
* The conversation shape: ``user[image, instruction]`` first, then
  ``assistant(raw)`` / ``user[image, USER_MESSAGE]`` pairs.  The most recent
  ``max_n_images`` screenshots are kept as pixels; older image-bearing turns are
  *dropped entirely* unless they are the task message or a user reply, which
  keep their text.  Only ``read_page_answer_question`` prepends an observation
  to ``USER_MESSAGE`` — upstream does not narrate ordinary clicks back to the
  model.
* The parser: split on ``<tool_call>\\n``, take the *first* tool call, ``thoughts``
  is everything before it.

OSWorld adaptations (documented, and each one is a named constant/flag)
----------------------------------------------------------------------
FARA 1.5 is trained as a *browser* agent; OSWorld is a Linux desktop benchmark
driven by pyautogui.  Four actions in FARA's schema have no desktop primitive,
so they are mapped to the GUI gesture a human would use, rather than dropped:

* ``visit_url``   -> ``xdg-open <url>`` (opens the default browser; deliberately
  not ctrl+L-and-type, which corrupts a focused non-browser app)
* ``web_search``  -> same, with the upstream Bing query URL
* ``history_back``-> alt+left (browser Back accelerator)
* ``read_page_answer_question`` -> no page markdown exists on a desktop; emits
  ``WAIT`` and feeds an observation telling the model to read the screenshot.
  This is the only action whose text is fed back into the next turn, matching
  upstream ``_TEXT_OBSERVATION_ACTIONS``.

``terminate`` maps to ``DONE``, except when the answer asserts the task is
impossible, which maps to ``FAIL`` so OSWorld's ``infeasible`` tasks can score —
the same credit MAGE gets from its explicit ``status`` field.

``ask_user_question`` follows upstream's ``auto_user_reply=True`` eval path: the
fixed upstream reply is injected and the episode continues (OSWorld has no user
simulator).  ``pause_and_memorize_fact`` records the fact on ``self.facts`` and
emits ``WAIT``; like upstream, the fact is not fed back into the prompt — it
already lives in the model's own assistant turn.
"""

from __future__ import annotations

import ast
import base64
import json
import logging
import math
import os
import re
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

_DEFAULT_LOGGER = logging.getLogger("desktopenv.fara15_agent")

MAX_RETRY_TIMES = 5

# --- upstream constants -----------------------------------------------------
# src/fara/agents/coord_spaces.py
FARA_DISPLAY_SIZE = 1000
# Fara15Agent.PATCH_SIZE / MERGE_SIZE
PATCH_SIZE = 16
MERGE_SIZE = 2
# Fara15AgentConfig.min_pixels / max_pixels
MIN_PIXELS = 3136
MAX_PIXELS = 12845056
# Fara15Agent.USER_MESSAGE
USER_MESSAGE = "Here is the next screenshot. Think about what to do next."
# Fara15AgentConfig.max_observation_chars
MAX_OBSERVATION_CHARS = 1000
# Fara15Agent.run(), auto_user_reply branch
AUTO_USER_REPLY = (
    "keep going so far as you don't make up information, you have my approval"
)

# Upstream Fara15Agent._TEXT_OBSERVATION_ACTIONS. Only these actions push text
# into the next user turn; for everything else upstream sends a bare
# "Here is the next screenshot..." with no action description. A failed
# visit_url also sets a pending observation (upstream _dispatch_action).
TEXT_OBSERVATION_ACTIONS = frozenset({"read_page_answer_question"})

# MAGE's convention: 1000 normalized units == one full screen == ~10 wheel
# clicks.  Reused verbatim so scroll magnitude is comparable between the two
# agents in a head-to-head OSWorld run.
SCROLL_NORM_PER_CLICK = 100

# sha256 of build_system_prompt() for a 1920x1080 screenshot, verified equal to
# upstream get_computer_use_system_prompt(...) output.
REFERENCE_SYSTEM_PROMPT_SHA256 = (
    "74c9b10b72cc7aba1ff989cdf7bd039abddedc926d34216151426b1de1497751"
)


class InvalidScreenshotError(ValueError):
    """Screenshot missing/empty/undecodable — mirrors the MAGE agent's typed error
    so the runtime can tell an observation-pipeline failure from a model error."""


_IMAGE_MAGIC = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"BM",
)


# --- upstream prompt text (verbatim) ----------------------------------------

FARA_QWEN35_IDENTITY = """\
You are Fara, a computer use agent (CUA) specialized for web browsers. \
You are developed by Microsoft AI Frontiers. You assist users with \
completing and automating tasks that require the use of a web browser.

The model was trained in the timeframe of January - April 2026. You can \
effectively perform tasks even beyond this range by accessing the web \
browser and using the latest information on the live web. But your \
knowledge cutoff is limited to early 2026, so you may not be aware of \
events or developments that occurred after that time, without explicitly \
browsing and searching for latest information on the web.

This edition of the model was trained using SFT on top of \
Qwen3.5-9B, using a synthetic data mixture generated and \
developed by Microsoft AI Frontiers."""

CRITICAL_POINTS_FARA_1_5 = """\
A critical point is a situation where we must pause and request information or confirmation from the user before \
proceeding. There are three types:

Case 1: Missing User Information — The task requires personal information that the user has not provided (e.g., email, \
phone number, address, payment details). Never fabricate or assume personal information. Fill in only what the user has \
explicitly provided, then pause and ask for any missing required fields. (e.g., form requires phone number but user \
only gave name and email -> fill name and email, then ask for phone number.) If the user has provided all required \
information, proceed without stopping.

Case 2: Underspecified Task — The task description is ambiguous or missing details needed to make a decision at the \
current step. Pause and ask for clarification. (e.g., user asks to book a flight but doesn't specify destination -> \
ask for destination.) If the user's instructions contain all information needed for the current decision, proceed \
without stopping.

Case 3: Irreversible Action — We are about to perform an action that cannot be undone (e.g., submitting a form, \
completing a purchase, sending a message, deleting data). If the user explicitly authorized the action (e.g., "submit \
the form", "complete the purchase", "you have my permission to submit") -> proceed without stopping. If the user did \
NOT explicitly authorize the action -> stop and ask for confirmation. (e.g., "fill out a form" with no mention of \
submitting -> fill the form, then ask before submitting; "fill out and submit a form" -> fill and submit without \
stopping.)

Only stop at a critical point if (1) required information is missing, (2) the task is ambiguous, OR (3) an irreversible \
action lacks explicit user authorization. If the user has provided all necessary information AND explicitly authorized \
the action, proceed without interruption."""

FN_CALL_FORMAT = (
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    "{tool_descs}\n"
    "</tools>\n"
    "\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n'
    "</tool_call>"
)

# FaraBrowserComputerUse.description (f-string on display size)
_TOOL_DESCRIPTION_TEMPLATE = """
Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.
* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.
* The screen's resolution is {w}x{h}.
* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.
* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.
""".strip()

_TOOL_ACTION_DESCRIPTION = """
The action to perform. The available actions are:
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order. Includes "Enter", "Alt", "Shift", "Tab", "Control", "Backspace", "Delete", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageDown", "PageUp", "Shift", etc.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button.
* `double_click`: Double-click the left mouse button.
* `right_click`: Click the right mouse button.
* `triple_click`: Triple-click the left mouse button (e.g. to select a line of text).
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `visit_url`: Visit a specified URL.
* `history_back`: Go back to the previous page in the browser history.
* `web_search`: Perform a web search with a specified query.
* `read_page_answer_question`: Read the current page content and answer a question about it.
* `pause_and_memorize_fact`: Pause and memorize a fact for future reference.
* `ask_user_question`: Ask the user a clarifying question and wait for a response.
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and provide the final answer.
""".strip()

FARA_ACTION_ENUM = [
    "key",
    "type",
    "mouse_move",
    "left_click",
    "left_click_drag",
    "right_click",
    "double_click",
    "triple_click",
    "scroll",
    "hscroll",
    "visit_url",
    "history_back",
    "web_search",
    "read_page_answer_question",
    "pause_and_memorize_fact",
    "ask_user_question",
    "wait",
    "terminate",
]

_TOOL_PARAMETERS: Dict[str, Any] = {
    "properties": {
        "action": {
            "description": _TOOL_ACTION_DESCRIPTION,
            "enum": FARA_ACTION_ENUM,
            "type": "string",
        },
        "keys": {"description": "Required only by `action=key`.", "type": "array"},
        "text": {"description": "Required only by `action=type`.", "type": "string"},
        "coordinate": {
            "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required by `action=left_click`, `action=double_click`, `action=right_click`, `action=triple_click`, `action=left_click_drag`, and `action=mouse_move`.",
            "type": "array",
        },
        "pixels": {
            "description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.",
            "type": "number",
        },
        "url": {
            "description": "The URL to visit. Required only by `action=visit_url`.",
            "type": "string",
        },
        "query": {
            "description": "The query to search for. Required only by `action=web_search`.",
            "type": "string",
        },
        "fact": {
            "description": "The fact to remember for the future. Required only by `action=pause_and_memorize_fact`.",
            "type": "string",
        },
        "question": {
            "description": "The question to ask. Required by `action=read_page_answer_question` and `action=ask_user_question`.",
            "type": "string",
        },
        "time": {
            "description": "The seconds to wait. Required only by `action=wait`.",
            "type": "number",
        },
        "answer": {
            "description": "The final answer for the task. Required only by `action=terminate`.",
            "type": "string",
        },
    },
    "required": ["action"],
    "type": "object",
}


def build_system_prompt(
    display_width: int = FARA_DISPLAY_SIZE,
    display_height: int = FARA_DISPLAY_SIZE,
) -> str:
    """Reproduce upstream ``get_computer_use_system_prompt`` for the browser mode.

    Upstream composes ``identity + "\\n\\n" + critical_points + "\\n\\n" +
    FN_CALL_FORMAT`` into a template, then ``NousFnCallPrompt`` formats it with
    ``tool_descs`` and — because ``messages=[]`` — returns exactly one system
    message whose content is that formatted string.
    """
    function = {
        "name": "computer_use",
        "description": _TOOL_DESCRIPTION_TEMPLATE.format(
            w=display_width, h=display_height
        ),
        "parameters": _TOOL_PARAMETERS,
    }
    tool_descs = json.dumps(
        {"type": "function", "function": function}, ensure_ascii=False
    )
    template = (
        FARA_QWEN35_IDENTITY + "\n\n" + CRITICAL_POINTS_FARA_1_5 + "\n\n" + FN_CALL_FORMAT
    )
    return template.format(tool_descs=tool_descs)


# --- upstream smart_resize (qwen_helpers/utils.py) ---------------------------


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = PATCH_SIZE * MERGE_SIZE,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> Tuple[int, int]:
    """Verbatim port of upstream ``smart_resize``. Returns ``(height, width)``."""
    max_ratio = 200
    if max(height, width) / min(height, width) > max_ratio:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {max_ratio}, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


# --- key mapping -------------------------------------------------------------
# FARA emits Playwright-style key names (see the `key` action description and
# upstream agents/key_mapping.py).  Map them onto pyautogui names.
FARA_KEY_TO_PYAUTOGUI = {
    "alt": "alt",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "backquote": "`",
    "backslash": "\\",
    "backspace": "backspace",
    "capslock": "capslock",
    "cmd": "command",
    "command": "command",
    "control": "ctrl",
    "ctrl": "ctrl",
    "delete": "delete",
    "divide": "/",
    "down": "down",
    "end": "end",
    "enter": "enter",
    "esc": "esc",
    "escape": "esc",
    "f1": "f1",
    "f2": "f2",
    "f3": "f3",
    "f4": "f4",
    "f5": "f5",
    "f6": "f6",
    "f7": "f7",
    "f8": "f8",
    "f9": "f9",
    "f10": "f10",
    "f11": "f11",
    "f12": "f12",
    "home": "home",
    "insert": "insert",
    "left": "left",
    "meta": "super",
    "option": "alt",
    "pagedown": "pagedown",
    "pageup": "pageup",
    "return": "enter",
    "right": "right",
    "shift": "shift",
    "space": "space",
    "super": "super",
    "tab": "tab",
    "up": "up",
    "win": "super",
}


def _looks_like_image(image_bytes: Any) -> bool:
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) < 8:
        return False
    head = bytes(image_bytes[:16])
    if any(head.startswith(sig) for sig in _IMAGE_MAGIC):
        return True
    return head[:4] == b"RIFF" and head[8:12] == b"WEBP"


def _decode_screenshot(image_bytes: Any) -> Image.Image:
    if not image_bytes:
        raise InvalidScreenshotError(
            f"empty screenshot bytes (type={type(image_bytes).__name__}, "
            f"len={0 if image_bytes is None else len(image_bytes)})"
        )
    if not _looks_like_image(image_bytes):
        raise InvalidScreenshotError(
            f"screenshot bytes are not a recognized image "
            f"(len={len(image_bytes)}, head={bytes(image_bytes[:16])!r})"
        )
    try:
        return Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise InvalidScreenshotError(
            f"failed to decode screenshot ({len(image_bytes)} bytes): "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _encode_png(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _data_image_part(b64: str) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64}"},
    }


def truncate_observation(text: str, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    """Verbatim port of upstream ``agents/utils.truncate_observation``."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return (
        text[:half]
        + f"\n... [truncated {len(text) - max_chars} chars] ...\n"
        + text[-half:]
    )

class Fara15GUIAgent:
    """Fara1.5 agent driving OSWorld via pyautogui."""

    DISPLAY_SIZE = FARA_DISPLAY_SIZE

    def __init__(
        self,
        model: str = "Fara1.5-4B",
        max_tokens: int = 1024,
        top_p: float = 0.8,
        temperature: float = 0.7,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 0,
        images_to_keep: int = 3,
        coordinate_type: str = "relative",
        screen_width: int = 1920,
        screen_height: int = 1080,
        api_backend: str = "openai",
        auto_user_reply: bool = True,
        map_infeasible_terminate_to_fail: bool = True,
    ):
        if action_space != "pyautogui":
            raise ValueError("Fara15GUIAgent only supports pyautogui action space")
        if observation_type != "screenshot":
            raise ValueError("Fara15GUIAgent only supports screenshot observation")
        if coordinate_type != "relative":
            raise ValueError(
                "Fara 1.5 emits normalized [0, 1000] coordinates; use coordinate_type='relative'"
            )
        if api_backend != "openai":
            raise ValueError("Fara15GUIAgent supports openai-compatible API only")

        self.model = model
        self.max_tokens = int(max_tokens)
        self.top_p = float(top_p)
        self.temperature = float(temperature)
        self.action_space = action_space
        self.observation_type = observation_type
        # <= 0 keeps every text turn, which is upstream FARA behaviour.
        self.history_n = int(history_n)
        # Upstream Fara15AgentConfig.max_n_images.
        self.images_to_keep = int(images_to_keep)
        self.coordinate_type = coordinate_type
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.api_backend = api_backend
        self.auto_user_reply = bool(auto_user_reply)
        self.map_infeasible_terminate_to_fail = bool(map_infeasible_terminate_to_fail)
        self.logger = _DEFAULT_LOGGER

        self.allowed_actions = frozenset(FARA_ACTION_ENUM)

        self.responses: list[str] = []
        self.actions: list[list[str]] = []
        # Text fed back to the model on the next turn. Empty for every action
        # except read_page_answer_question (upstream TEXT_OBSERVATION_ACTIONS).
        self.observations: list[str] = []
        # Human-readable description of the last action, for logs only.
        self.last_action_description: str = ""
        # Parallel to ``observations``: a non-empty entry means the next turn is
        # a user reply, which upstream sends *instead of* the observation +
        # USER_MESSAGE pair.
        self.user_responses: list[str] = []
        self.screenshot_b64_history: list[str] = []
        self.facts: list[str] = []
        self.last_messages: list[dict[str, Any]] = []
        self._pending_user_response: str = ""

    def reset(self, _logger=None, vm_ip=None):
        if _logger is not None:
            self.logger = _logger
        self.responses = []
        self.actions = []
        self.observations = []
        self.last_action_description = ""
        self.user_responses = []
        self.screenshot_b64_history = []
        self.facts = []
        self.last_messages = []
        self._pending_user_response = ""

    # -- prompt construction --------------------------------------------------

    def _scale_screenshot(self, screenshot: Image.Image) -> Image.Image:
        """Upstream ``_get_system_message``: smart_resize then ``Image.resize``."""
        resized_height, resized_width = smart_resize(
            screenshot.height,
            screenshot.width,
            factor=PATCH_SIZE * MERGE_SIZE,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
        return screenshot.resize((resized_width, resized_height))

    def _build_messages(
        self, instruction: str, current_screenshot_b64: str
    ) -> list[dict[str, Any]]:
        """Reproduce upstream's chat history plus ``maybe_remove_old_screenshots``.

        Upstream history is::

            user[image, instruction]
            assistant(raw response)
            user[image, USER_MESSAGE]          # observation prefix only when the
            ...                                # action produced text feedback

        Screenshot eviction follows upstream exactly: the most recent
        ``max_n_images`` image-bearing user turns keep their pixels; older ones
        are *dropped entirely* unless they are the original task message or a
        user reply, which keep their text.
        """
        current_step = len(self.responses) + 1
        max_images = max(1, self.images_to_keep)

        first_step = 1
        if self.history_n > 0:
            first_step = max(1, current_step - self.history_n)

        def screenshot_for_step(step_number: int) -> str | None:
            if step_number == current_step:
                return current_screenshot_b64
            idx = step_number - 1
            if 0 <= idx < len(self.screenshot_b64_history):
                return self.screenshot_b64_history[idx]
            return None

        def keep_image(step_number: int) -> bool:
            return step_number > current_step - max_images

        def user_response_for(step_number: int) -> str:
            idx = step_number - 2
            if 0 <= idx < len(self.user_responses):
                return self.user_responses[idx]
            return ""

        def user_text(step_number: int) -> str:
            if step_number == 1:
                return instruction
            # Upstream: a user reply replaces the observation + USER_MESSAGE
            # pair entirely, it is not appended to them.
            reply = user_response_for(step_number)
            if reply:
                return reply
            idx = step_number - 2  # produced by step_number-1's action
            obs = ""
            if 0 <= idx < len(self.observations):
                obs = self.observations[idx]
            if obs:
                return f"{obs}\n{USER_MESSAGE}"
            return USER_MESSAGE

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt()}
        ]

        for step in range(first_step, current_step + 1):
            # The task instruction must survive every eviction and every
            # history window: it is the only place the goal is stated.
            is_original = step == 1 or step == first_step
            preserve_text = is_original or bool(user_response_for(step))
            text = user_text(step)
            b64 = screenshot_for_step(step) if keep_image(step) else None
            if b64:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            _data_image_part(b64),
                            {"type": "text", "text": text},
                        ],
                    }
                )
            elif preserve_text:
                # Upstream keeps the text of the original / user-reply turns.
                messages.append({"role": "user", "content": text})
            # Otherwise upstream drops the whole turn, producing consecutive
            # assistant messages. Do the same rather than collapsing to text.
            if step <= current_step - 1:
                messages.append(
                    {"role": "assistant", "content": self.responses[step - 1]}
                )
        if first_step > 1:
            # A trimmed window would otherwise lose the goal entirely.
            messages[1]["content"] = _prepend_instruction(
                messages[1]["content"], instruction
            )
        return messages

    # -- model call -----------------------------------------------------------

    def predict(self, instruction: str, obs: Dict[str, Any]) -> Tuple[str, List[str]]:
        try:
            screenshot = _decode_screenshot(
                obs.get("screenshot") if isinstance(obs, dict) else None
            )
        except InvalidScreenshotError as exc:
            raise InvalidScreenshotError(
                f"[gui_step {len(self.responses) + 1}] {exc}"
            ) from exc

        # Native OSWorld resolution defines the coordinate target space.
        self.screen_width, self.screen_height = screenshot.size
        scaled = self._scale_screenshot(screenshot)
        screenshot_b64 = _encode_png(scaled)

        messages = self._build_messages(instruction, screenshot_b64)
        self.last_messages = messages

        response = self.call_llm(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature,
            },
            self.model,
        )
        self.logger.info("Fara1.5 output: %s", response)

        pyautogui_code, feedback = self.parse_response(
            response,
            original_width=self.screen_width,
            original_height=self.screen_height,
        )
        self.logger.info("Fara1.5 pyautogui code: %s", pyautogui_code)
        self.logger.info("Fara1.5 action: %s", self.last_action_description)

        self.responses.append(response)
        self.actions.append(pyautogui_code)
        self.observations.append(feedback)
        # ``_dispatch_action`` sets this when auto_user_reply fires; it becomes
        # the *next* turn's user text instead of the observation.
        self.user_responses.append(self._pending_user_response)
        self._pending_user_response = ""
        self.screenshot_b64_history.append(screenshot_b64)
        return response, pyautogui_code

    def call_llm(self, payload: dict[str, Any], model: str) -> str:
        if self.api_backend == "openai":
            return self._call_llm_openai(payload["messages"], model)
        raise ValueError(f"Unknown API backend: {self.api_backend}")

    def _call_llm_openai(self, messages: list[dict[str, Any]], model: str) -> str:
        base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        import openai

        client = openai.OpenAI(base_url=base_url, api_key=api_key)
        last_error = None
        for attempt in range(1, MAX_RETRY_TIMES + 1):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                self.logger.error(
                    "[OpenAI] Fara1.5 call failed attempt %s/%s: %s",
                    attempt,
                    MAX_RETRY_TIMES,
                    exc,
                )
                if attempt < MAX_RETRY_TIMES:
                    time.sleep(min(5.0, 1.5 * attempt))
        raise RuntimeError(f"Fara1.5 OpenAI-compatible call failed: {last_error}")

    # -- parsing --------------------------------------------------------------

    def parse_thoughts_and_action(self, message: str) -> Tuple[str, Dict[str, Any]]:
        """Verbatim port of upstream ``_parse_thoughts_and_action``.

        Splits on ``<tool_call>\\n`` and keeps only the first tool call.
        """
        tmp = message.split("<tool_call>\n")
        thoughts = tmp[0].strip()
        action_text = tmp[1].split("\n</tool_call>")[0]
        try:
            action = json.loads(action_text)
        except json.decoder.JSONDecodeError:
            self.logger.error("Invalid action text: %s", action_text)
            action = ast.literal_eval(action_text)
        return thoughts, action

    def parse_response(
        self,
        response: str,
        original_width: int | None = None,
        original_height: int | None = None,
    ) -> Tuple[List[str], str]:
        """Return ``(pyautogui_actions, feedback_text)``.

        ``feedback_text`` is what upstream would put in the *next* user turn.
        Upstream only does that for ``read_page_answer_question``; for every
        other action the next turn is a bare ``USER_MESSAGE``. The human-readable
        description of the action is kept on ``self.last_action_description`` for
        logging instead of being fed back to the model.

        Unparseable output yields ``([], "")`` so the runtime records
        ``empty_actions`` and ends the episode — the same failure mode the MAGE
        agent has, keeping the two comparable.
        """
        self.last_action_description = ""
        if not response or not response.strip():
            return [], ""
        try:
            _thoughts, action = self.parse_thoughts_and_action(response)
        except Exception:
            self.logger.error("Error parsing thoughts and action: %s", response[:500])
            return [], ""
        if not isinstance(action, dict):
            self.logger.error("Parsed tool call is not an object: %r", action)
            return [], ""
        if action.get("name") != "computer_use":
            self.logger.warning("Unsupported Fara tool name: %s", action.get("name"))
            return [], ""
        args = action.get("arguments")
        if not isinstance(args, dict):
            self.logger.error("Fara tool call arguments are not an object: %r", args)
            return [], ""
        action_type = str(args.get("action") or "").strip()
        if action_type not in self.allowed_actions:
            self.logger.warning("Unsupported Fara action: %s", action_type)
            return [], ""

        width = original_width or self.screen_width
        height = original_height or self.screen_height
        try:
            actions, description = self._dispatch_action(action_type, args, width, height)
        except Exception:
            self.logger.exception(
                "Failed to convert Fara action: %s args=%s", action_type, args
            )
            return [], ""
        self.last_action_description = description
        feedback = description if action_type in TEXT_OBSERVATION_ACTIONS else ""
        return actions, feedback

    def _proc(
        self, coordinate: Any, width: int, height: int
    ) -> Optional[tuple[int, int]]:
        """Upstream ``proc_coords``: ``x * viewport / DISPLAY_SIZE``.

        Note this is ``/1000 * width`` — not MAGE's ``/999 * (width - 1)``.
        """
        if not isinstance(coordinate, (list, tuple)) or len(coordinate) != 2:
            return None
        try:
            x = float(coordinate[0]) * width / self.DISPLAY_SIZE
            y = float(coordinate[1]) * height / self.DISPLAY_SIZE
        except Exception:
            return None
        px = int(round(x))
        py = int(round(y))
        # Clamp into the screen so a slightly out-of-range prediction still lands.
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        return px, py

    def _norm_scroll_to_clicks(self, pixels: Any) -> int:
        value = _to_int(pixels, 0)
        clicks = int(round(value / SCROLL_NORM_PER_CLICK))
        if clicks == 0:
            clicks = 1 if value > 0 else -1
        return clicks

    def _dispatch_action(
        self, action_type: str, args: dict, width: int, height: int
    ) -> Tuple[List[str], str]:
        """Map one Fara action to pyautogui code plus its observation text.

        Mirrors upstream ``_dispatch_action``: the observation strings are the
        same sentences upstream feeds back into the next turn.
        """
        if action_type == "left_click":
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [f"import pyautogui\npyautogui.moveTo({x}, {y})\npyautogui.click()"],
                f"I clicked at coordinates ({x}, {y}).",
            )

        if action_type == "double_click":
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [
                    f"import pyautogui\npyautogui.moveTo({x}, {y})\npyautogui.doubleClick()"
                ],
                f"I double-clicked at coordinates ({x}, {y}).",
            )

        if action_type == "right_click":
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [
                    f"import pyautogui\npyautogui.moveTo({x}, {y})\npyautogui.click(button='right')"
                ],
                f"I right-clicked at coordinates ({x}, {y}).",
            )

        if action_type == "triple_click":
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [
                    f"import pyautogui\npyautogui.moveTo({x}, {y})\n"
                    f"pyautogui.click(clicks=3, interval=0.05)"
                ],
                f"I triple-clicked at coordinates ({x}, {y}).",
            )

        if action_type == "mouse_move":
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [f"import pyautogui\npyautogui.moveTo({x}, {y})"],
                f"I moved the cursor to ({x}, {y}).",
            )

        if action_type == "left_click_drag":
            # Upstream drags from the *current* cursor position to the target.
            xy = self._proc(args.get("coordinate"), width, height)
            if xy is None:
                return [], ""
            x, y = xy
            return (
                [
                    f"import pyautogui\npyautogui.dragTo({x}, {y}, duration=0.5, button='left')"
                ],
                f"I dragged to ({x}, {y}).",
            )

        if action_type == "key":
            keys = args.get("keys", [])
            if isinstance(keys, str):
                keys = [k.strip() for k in keys.split("+")] if "+" in keys else [keys]
            if not isinstance(keys, (list, tuple)):
                keys = [keys]
            mapped = [
                FARA_KEY_TO_PYAUTOGUI.get(str(k).lower(), str(k))
                for k in keys
                if str(k)
            ]
            if not mapped:
                return [], ""
            keys_str = ", ".join(repr(k) for k in mapped)
            code = (
                f"import pyautogui\npyautogui.hotkey({keys_str})"
                if len(mapped) > 1
                else f"import pyautogui\npyautogui.press({keys_str})"
            )
            return [code], f"I pressed the following keys: {list(keys)}"

        if action_type == "type":
            text = str(args.get("text", args.get("text_value", "")))
            return [_type_command(text)], f"I typed '{text}'."

        if action_type == "scroll":
            # Upstream: pixels * viewport_height / DISPLAY_SIZE, then env.scroll.
            # pyautogui.scroll shares Fara's sign convention (positive = up).
            clicks = self._norm_scroll_to_clicks(args.get("pixels"))
            direction = "up" if clicks > 0 else "down"
            return (
                [f"import pyautogui\npyautogui.scroll({clicks})"],
                f"I scrolled {direction}.",
            )

        if action_type == "hscroll":
            clicks = self._norm_scroll_to_clicks(args.get("pixels"))
            return (
                [f"import pyautogui\npyautogui.hscroll({clicks})"],
                f"I scrolled horizontally by {clicks} clicks.",
            )

        if action_type == "wait":
            duration = args.get("time", args.get("duration", 3.0))
            try:
                secs = max(0.1, float(duration))
            except Exception:
                secs = 3.0
            return [f"import time\ntime.sleep({secs})"], f"I waited {secs}s."

        # --- OSWorld adaptations of FARA's browser-only actions ---------------

        if action_type == "visit_url":
            url = str(args.get("url", ""))
            target = _resolve_visit_url(url)
            return _address_bar_navigation(target), f"I navigated to {url}."

        if action_type == "web_search":
            query = str(args.get("query", ""))
            target = _bing_search_url(query)
            return _address_bar_navigation(target), f"I searched for '{query}'."

        if action_type == "history_back":
            return (
                ["import pyautogui\npyautogui.hotkey('alt', 'left')"],
                "I clicked the browser back button.",
            )

        if action_type == "read_page_answer_question":
            question = str(args.get("question", ""))
            return (
                ["WAIT"],
                truncate_observation(
                    f"I read the page to answer: {question}\n"
                    f"Answer: page text extraction is not available on this desktop "
                    f"environment; read the answer from the screenshot instead."
                ),
            )

        if action_type == "pause_and_memorize_fact":
            fact = str(args.get("fact", ""))
            self.facts.append(fact)
            return ["WAIT"], f"I memorized the following fact: {fact}"

        if action_type == "ask_user_question":
            question = str(args.get("question", ""))
            if self.auto_user_reply:
                # Upstream auto_user_reply: inject the canned reply, keep going.
                self._pending_user_response = AUTO_USER_REPLY
                return ["WAIT"], f"I asked the user: {question}"
            return ["FAIL"], f"I asked the user: {question}"

        if action_type == "terminate":
            # Upstream's terminate carries only an answer and no success/failure
            # status, so a correct "this task is impossible" verdict would score
            # 0 on OSWorld's `infeasible` tasks, which award credit only when the
            # final action is FAIL.  MAGE gets that credit from its explicit
            # status field; detect the same claim in Fara's free text so the two
            # agents are scored on equal terms.
            answer = args.get("answer")
            answer_text = str(answer) if answer is not None else ""
            if self.map_infeasible_terminate_to_fail and _claims_infeasible(answer_text):
                return ["FAIL"], answer_text
            return ["DONE"], answer_text

        self.logger.warning("Unhandled Fara action: %s", action_type)
        return [], ""


# --- helpers ----------------------------------------------------------------


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except Exception:
        return default


def _resolve_visit_url(url: str) -> str:
    """Verbatim port of upstream ``visit_url`` target resolution."""
    from urllib.parse import quote_plus

    if url.startswith(("https://", "http://", "file://", "about:")):
        return url
    if " " in url:
        return f"https://www.bing.com/search?q={quote_plus(url)}&FORM=QBLH"
    return "https://" + url


def _bing_search_url(query: str) -> str:
    from urllib.parse import quote_plus

    return f"https://www.bing.com/search?q={quote_plus(query)}&FORM=QBLH"


def _address_bar_navigation(target: str) -> list[str]:
    """Desktop equivalent of Playwright ``goto_url``.

    Deliberately *not* ctrl+L-and-type: Fara is a browser-only model and will
    reach for ``visit_url`` on desktop tasks too.  Ctrl+L is Align-Left in
    LibreOffice Writer, the Layers dialog in GIMP and clear-screen in a
    terminal, so typing a URL plus Enter into whatever happens to be focused can
    permanently corrupt the document under evaluation.  ``xdg-open`` opens the
    URL in the default browser with no keyboard side effects, which is much
    closer to what ``goto_url`` actually does.
    """
    return [
        "import subprocess\n"
        f"subprocess.Popen(['xdg-open', {target!r}],\n"
        "                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
    ]


def _claims_infeasible(text: str) -> str:
    """Return the matched phrase when ``text`` asserts the task is impossible.

    Mirrors the rules in ``scripts/osworld/detect_infeasible_claim.py``, which
    does the same rescue for MAGE terminate calls.  Kept deliberately narrow:
    the claim must be about the task, not a transient UI obstacle.
    """
    if not text:
        return ""
    if _STILL_TRYING_RE.search(text):
        return ""
    match = _IMPOSSIBLE_RE.search(text)
    return match.group(0) if match else ""


def _prepend_instruction(content: Any, instruction: str) -> Any:
    """Re-state the task in the first kept turn when ``history_n`` trimmed it away."""
    prefix = f"Task: {instruction}\n\n"
    if isinstance(content, str):
        return prefix + content
    if isinstance(content, list):
        out = list(content)
        for i, part in enumerate(out):
            if isinstance(part, dict) and part.get("type") == "text":
                out[i] = {"type": "text", "text": prefix + part.get("text", "")}
                return out
        out.append({"type": "text", "text": prefix.rstrip()})
        return out
    return content


# Task-level impossibility assertions, from
# scripts/osworld/detect_infeasible_claim.py.
_IMPOSSIBLE_RE = re.compile(
    r"""(
 not\s+possible | impossible | infeasible
 | cannot\s+be\s+(done|completed|fulfilled|achieved)
 | can'?t\s+be\s+(done|completed|fulfilled|achieved)
 | unable\s+to\s+(complete|fulfill|perform)\s+(this|the)\s+(task|request)
 | does\s+not\s+exist | doesn'?t\s+exist
 | no\s+such\s+(user|option|feature|setting|command|application|app)
 | there\s+is\s+no\s+(such\s+)?(option|feature|setting|way|battery|bluetooth|device)
 | not\s+supported | isn'?t\s+supported | no\s+longer\s+(exists|available)
)""",
    re.I | re.X,
)

# Still-working language means the model has not returned a final verdict.
_STILL_TRYING_RE = re.compile(
    r"(i'?ll (try|proceed|click|type|press|check|search|open)|let me |i'?m still trying"
    r"|next,? i|i should (try|click|type|check|open))",
    re.I,
)


def _type_command(text: str) -> str:
    """Same text-entry strategy as the MAGE agent: direct typing for plain ASCII,
    clipboard paste for anything else."""
    if not text:
        return "import time\ntime.sleep(0.1)"
    if text.isascii() and "\n" not in text:
        return f"import pyautogui\npyautogui.typewrite({text!r}, interval=0.03)"
    if text.isascii():
        commands = ["import pyautogui"]
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            if line:
                commands.append(f"pyautogui.typewrite({line!r}, interval=0.03)")
            if idx < len(lines) - 1:
                commands.append("pyautogui.press('enter')")
        return "\n".join(commands)
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return (
        "import base64, time, pyautogui, pyperclip\n"
        f"_text = base64.b64decode('{encoded}').decode('utf-8')\n"
        "pyperclip.copy(_text)\n"
        "time.sleep(0.1)\n"
        "pyautogui.hotkey('ctrl', 'v')\n"
        "time.sleep(0.1)"
    )
