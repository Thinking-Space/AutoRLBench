from __future__ import annotations

import base64
import io

from PIL import Image
import pytest

from slime_cua.polar.osworld_runtime import _classify_qwen3vl_parse
from slime_cua.polar.qwen3vl_generate_client import Qwen3VLGenerateClient, _pil_to_payload


def test_classify_qwen3vl_parse_detects_ok_tool_call() -> None:
    response = '''Action: click the button
<tool_call>
{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1,2]}}
</tool_call>'''

    meta = _classify_qwen3vl_parse(response, ["pyautogui.click(1, 2)"])

    assert meta["qwen3vl_parse_status"] == "ok"
    assert meta["qwen3vl_broken"] is False
    assert meta["qwen3vl_tool_call_open_tags"] == 1
    assert meta["qwen3vl_tool_call_close_tags"] == 1
    assert meta["qwen3vl_json_tool_count"] == 1
    assert meta["qwen3vl_has_action_line"] is True
    assert meta["qwen3vl_strict_format_ok"] is True


def test_classify_qwen3vl_parse_detects_unclosed_tool_call() -> None:
    response = 'Action: click\n<tool_call>\n{"name":"computer_use","arguments":{"action":"wait"}}'

    meta = _classify_qwen3vl_parse(response, [])

    assert meta["qwen3vl_parse_status"] == "unclosed_tool_call"
    assert meta["qwen3vl_broken"] is True


def test_classify_qwen3vl_parse_masks_parser_recovered_format() -> None:
    response = '''Action: click the button
{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1,2]}}'''

    meta = _classify_qwen3vl_parse(response, ["pyautogui.click(1, 2)"])

    assert meta["qwen3vl_parse_status"] == "ok_non_strict_format"
    assert meta["qwen3vl_strict_format_ok"] is False
    assert meta["qwen3vl_broken"] is True


def test_image_payload_keeps_bare_base64_for_sglang_image_data() -> None:
    image = Image.new("RGB", (16, 8), "white")

    payload = _pil_to_payload(image, image_max_long_side=None)

    assert not payload.base64_data.startswith("data:")
    assert payload.data_url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(payload.base64_data)
    assert Image.open(io.BytesIO(decoded)).size == (16, 8)


def test_thinking_budget_stays_metadata_not_sglang_sampling_param(monkeypatch) -> None:
    captured_payload = {}
    client = Qwen3VLGenerateClient(
        base_url="http://polar.example/v1",
        api_key="session-1",
        processor_model_name="dummy-processor",
        max_tokens=32,
        temperature=0.7,
        thinking_budget=32,
    )

    monkeypatch.setattr(client, "_render_prompt", lambda _messages: "rendered prompt")

    def fake_post_generate(payload):
        captured_payload.update(payload)
        return {
            "text": "Action: wait",
            "meta_info": {
                "_polar_completion_id": "completion-1",
                "output_token_logprobs": [[-0.25, 1, "wait"]],
            },
            "output_ids": [1],
        }

    monkeypatch.setattr(client, "_post_generate", fake_post_generate)

    client.generate([{"role": "user", "content": "hello"}], model="qwen")

    assert "thinking_budget" not in captured_payload["sampling_params"]
    assert captured_payload["metadata"]["thinking_budget"] == 32
    assert client.last_result is not None
    assert set(client.last_result.timing_ms) == {
        "image_extract_encode",
        "prompt_render",
        "generate_http_roundtrip",
        "response_parse",
        "client_total",
    }
    assert all(value >= 0 for value in client.last_result.timing_ms.values())


@pytest.mark.parametrize(
    "response,match",
    [
        (
            {"text": "x", "meta_info": {}, "output_ids": [1]},
            "missing meta_info.output_token_logprobs",
        ),
        (
            {
                "text": "x",
                "meta_info": {"output_token_logprobs": [[-0.1, 2, "x"]]},
                "output_ids": [1],
            },
            "output_ids differ",
        ),
    ],
)
def test_generate_fails_closed_on_untrusted_rollout_logprobs(
    monkeypatch, response, match
) -> None:
    client = Qwen3VLGenerateClient(
        base_url="http://polar.example/v1",
        api_key="session-1",
        processor_model_name="dummy-processor",
        max_tokens=4,
        temperature=0.7,
    )
    monkeypatch.setattr(client, "_render_prompt", lambda _messages: "prompt")
    monkeypatch.setattr(client, "_post_generate", lambda _payload: response)

    with pytest.raises(ValueError, match=match):
        client.generate([{"role": "user", "content": "hello"}], model="qwen")


def test_generate_accepts_audited_forced_prefix_and_keeps_only_sampled_ids(
    monkeypatch,
) -> None:
    client = Qwen3VLGenerateClient(
        base_url="http://polar.example/v1",
        api_key="session-1",
        processor_model_name="dummy-processor",
        max_tokens=4,
    )
    monkeypatch.setattr(client, "_render_prompt", lambda _messages: "prompt")
    monkeypatch.setattr(
        client,
        "_post_generate",
        lambda _payload: {
            "text": "ok",
            "output_ids": [151644, 77091, 198, 151667, 198, 40, 4249],
            "meta_info": {
                "output_token_logprobs": [[-0.1, 40, "I"], [-0.2, 4249, " did"]]
            },
        },
    )

    assert client.generate([{"role": "user", "content": "hello"}], model="qwen") == "ok"
    assert client.last_result is not None
    assert client.last_result.output_ids == [40, 4249]


def test_processor_load_is_single_flight_across_threads(monkeypatch) -> None:
    import concurrent.futures
    import threading
    import time

    from slime_cua.polar import qwen3vl_generate_client as generate_client

    calls = []
    call_lock = threading.Lock()

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, name_or_path, trust_remote_code):
            with call_lock:
                calls.append((name_or_path, trust_remote_code))
            time.sleep(0.05)
            return object()

    monkeypatch.setattr(generate_client, "AutoProcessor", FakeAutoProcessor)
    generate_client._PROCESSOR_CACHE.clear()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        processors = list(
            executor.map(
                generate_client._load_processor,
                ["processor-under-test"] * 16,
            )
        )

    assert len(calls) == 1
    assert calls == [("processor-under-test", True)]
    assert all(processor is processors[0] for processor in processors)
    generate_client._PROCESSOR_CACHE.clear()
