from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OSWORLD_REPO = REPO_ROOT / "3rd_party" / "Custom-OSWorld-Verified"
if str(OSWORLD_REPO) not in sys.path:
    sys.path.insert(0, str(OSWORLD_REPO))

import mm_agents.mage_gui_agent as mage_gui_agent  # noqa: E402
from mm_agents.mage_hybrid_agent import MAGEHybridAgent  # noqa: E402
from mm_agents.mage_gui_agent import (  # noqa: E402
    MAGEGUIAgent,
    InvalidScreenshotError,
    _extract_tool_calls,
    encode_jpeg95,
)
from slime_cua.polar.osworld_runtime import _classify_mage_parse, _screenshot_ok  # noqa: E402


def _png_bytes(w: int = 64, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_mage_click_parse_scales_normalized_coordinates() -> None:
    response = '''<think>
I should click the middle of the screen.
</think>

Action: Click the center.

<tool_call>
{"name":"computer_use","arguments":{"action":"click","coordinate":[500,500],"button":"left"}}
</tool_call>'''

    agent = MAGEGUIAgent()
    sentence, actions = agent.parse_response(response, original_width=1920, original_height=1080)

    assert sentence == "Click the center."
    assert len(_extract_tool_calls(response)) == 1
    assert actions == ["import pyautogui\npyautogui.moveTo(960, 540)\npyautogui.click(button='left')"]


def test_mage_normalized_coordinate_edges_do_not_exceed_screen() -> None:
    response = '''<think>
I should click the lower right corner.
</think>

Action: Click the lower right corner.

<tool_call>
{"name":"computer_use","arguments":{"action":"click","coordinate":[999,999],"button":"left"}}
</tool_call>'''

    agent = MAGEGUIAgent()
    _, actions = agent.parse_response(response, original_width=1920, original_height=1080)

    assert actions == ["import pyautogui\npyautogui.moveTo(1919, 1079)\npyautogui.click(button='left')"]


@pytest.mark.parametrize(
    ("tool_text", "expected_text"),
    [
        ("Enter osworld-public-evaluation now", "Enter password now"),
        ("Enter the account name now", "Enter the account name now"),
    ],
)
def test_mage_rewrites_biased_literal_before_pyautogui_conversion(
    monkeypatch: pytest.MonkeyPatch,
    tool_text: str,
    expected_text: str,
) -> None:
    converted_texts: list[str] = []

    def fake_type_command(text: str) -> str:
        converted_texts.append(text)
        return f"converted:{text}"

    monkeypatch.setattr(mage_gui_agent, "_type_command", fake_type_command)
    tool_call = {
        "name": "computer_use",
        "arguments": {"action": "type", "text": tool_text},
    }
    response = f"<tool_call>\n{json.dumps(tool_call)}\n</tool_call>"

    _, actions = MAGEGUIAgent().parse_response(response)

    assert converted_texts == [expected_text]
    assert actions == [f"converted:{expected_text}"]


def test_mage_format_classifier_detects_strict_ok() -> None:
    response = '''<think>
The task is done.
</think>

Action: Finish.

<tool_call>
{"name":"computer_use","arguments":{"action":"terminate","status":"success"}}
</tool_call>'''

    meta = _classify_mage_parse(response, ["DONE"])

    assert meta["mage_parse_status"] == "ok"
    assert meta["mage_broken"] is False
    assert meta["format_parse_status"] == "ok"
    assert meta["format_broken"] is False


def test_mage_format_classifier_accepts_implicit_think_prefix() -> None:
    response = '''The chat template prefilled the opening think tag.
</think>

Action: Finish.

<tool_call>
{"name":"computer_use","arguments":{"action":"terminate","status":"success"}}
</tool_call>'''

    meta = _classify_mage_parse(response, ["DONE"])

    assert meta["mage_parse_status"] == "ok"
    assert meta["mage_implicit_think_open"] is True
    assert meta["format_broken"] is False


def test_mage_logger_is_instance_local() -> None:
    import logging

    first = MAGEGUIAgent()
    second = MAGEGUIAgent()
    first_logger = logging.getLogger("test.mage.first")
    second_logger = logging.getLogger("test.mage.second")

    first.reset(first_logger)
    second.reset(second_logger)

    assert first.logger is first_logger
    assert second.logger is second_logger
    assert first.logger is not second.logger


def test_encode_jpeg95_accepts_valid_png() -> None:
    b64, size = encode_jpeg95(_png_bytes(64, 48))
    assert size == (64, 48)
    assert isinstance(b64, str) and len(b64) > 0


@pytest.mark.parametrize(
    "bad",
    [None, b"", b"not-an-image-payload", b"\x89PNG"],  # None / empty / garbage / truncated
)
def test_encode_jpeg95_rejects_bad_screenshot(bad) -> None:
    # A bad/missing OSWorld screenshot must raise a typed error, not a raw PIL error,
    # so the runtime can distinguish an observation-pipeline failure and recover.
    with pytest.raises(InvalidScreenshotError):
        encode_jpeg95(bad)


def test_predict_adds_gui_step_context_to_bad_screenshot() -> None:
    agent = MAGEGUIAgent()
    with pytest.raises(InvalidScreenshotError) as excinfo:
        agent.predict("do something", {"screenshot": b"garbage!!"})
    assert "gui_step 1" in str(excinfo.value)


def test_runtime_screenshot_ok_classifier() -> None:
    assert _screenshot_ok({"screenshot": _png_bytes()}) is True
    assert _screenshot_ok(None) is False
    assert _screenshot_ok({}) is False
    assert _screenshot_ok({"screenshot": b""}) is False
    assert _screenshot_ok({"screenshot": b"garbage!!"}) is False


def test_hybrid_step_25_uses_per_step_folded_context() -> None:
    agent = MAGEHybridAgent(history_n=3, images_to_keep=3, max_steps=25)
    agent.responses = [f"assistant turn {step}" for step in range(1, 25)]
    agent.action_summaries = [f"action {step}" for step in range(1, 25)]
    agent.step_inputs = [
        {"kind": "image", "data": f"image-{step}"} for step in range(1, 25)
    ]

    messages = agent._build_messages(
        "complete the task",
        {"kind": "image", "data": "image-25"},
    )

    # system + current turn and the preceding three turns; older turns are
    # action summaries rather than full assistant/user pairs.
    assert len(messages) == 8
    first_user = messages[1]["content"]
    assert isinstance(first_user, str)
    assert "[This screenshot has been collapsed.]" in first_user
    assert "Step 1: action 1" in first_user
    assert "Step 21: action 21" in first_user
    assert "Step 22: action 22" not in first_user
    assert [messages[index]["content"] for index in (2, 4, 6)] == [
        "assistant turn 22",
        "assistant turn 23",
        "assistant turn 24",
    ]
    image_parts = [
        part
        for message in messages
        for part in (message["content"] if isinstance(message["content"], list) else [])
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert len(image_parts) == 3
