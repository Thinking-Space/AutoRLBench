from __future__ import annotations

import pytest

from polar.gateway.engine import SGLangEngine, VLLMEngine, get_engine
from polar.gateway.server import _sglang_generate_to_openai_record_response


def test_get_engine_returns_the_right_strategy() -> None:
    assert isinstance(get_engine("sglang"), SGLangEngine)
    assert isinstance(get_engine("vllm"), VLLMEngine)


def test_get_engine_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown inference engine"):
        get_engine("tgi")


def test_sglang_engine_requests_logprobs_and_passes_through() -> None:
    engine = SGLangEngine()
    request = {"messages": []}
    out = engine.prepare_request(request)
    assert out is request and out["logprobs"] is True
    response = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
    assert engine.normalize_response(response) is response


def test_vllm_prepare_request_requests_token_ids_and_logprobs() -> None:
    out = VLLMEngine().prepare_request({"messages": [], "logprobs": True})
    assert out["logprobs"] is True
    assert out["return_token_ids"] is True
    assert out["top_logprobs"] == 0


def test_vllm_prepare_request_keeps_explicit_top_logprobs() -> None:
    out = VLLMEngine().prepare_request({"logprobs": True, "top_logprobs": 5})
    assert out["top_logprobs"] == 5


def test_vllm_prepare_request_forces_logprobs_when_absent() -> None:
    out = VLLMEngine().prepare_request({"messages": []})
    assert out["logprobs"] is True
    assert out["return_token_ids"] is True
    assert out["top_logprobs"] == 0


def test_vllm_normalize_renames_reasoning_to_reasoning_content() -> None:
    response = {
        "choices": [
            {"message": {"role": "assistant", "content": "a", "reasoning": "because"}}
        ]
    }
    message = VLLMEngine().normalize_response(response)["choices"][0]["message"]
    assert message["reasoning_content"] == "because"
    assert "reasoning" not in message


def test_vllm_normalize_keeps_existing_reasoning_content() -> None:
    response = {"choices": [{"message": {"reasoning": "new", "reasoning_content": "kept"}}]}
    message = VLLMEngine().normalize_response(response)["choices"][0]["message"]
    assert message["reasoning_content"] == "kept"


def test_vllm_normalize_without_reasoning_is_noop() -> None:
    response = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
    out = VLLMEngine().normalize_response(response)
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "hi"}


def test_vllm_normalize_stamps_token_ids_onto_logprobs() -> None:
    response = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "hi"},
                "token_ids": [10, 11],
                "logprobs": {
                    "content": [
                        {"token": "h", "logprob": -0.1},
                        {"token": "i", "logprob": -0.2},
                    ]
                },
            }
        ]
    }
    content = VLLMEngine().normalize_response(response)["choices"][0]["logprobs"]["content"]
    assert [entry["token_id"] for entry in content] == [10, 11]


def test_vllm_normalize_skips_token_id_stamp_on_length_mismatch() -> None:
    response = {
        "choices": [
            {
                "token_ids": [10, 11, 12],
                "logprobs": {"content": [{"token": "h", "logprob": -0.1}]},
            }
        ]
    }
    content = VLLMEngine().normalize_response(response)["choices"][0]["logprobs"]["content"]
    assert "token_id" not in content[0]


def test_sglang_generate_record_response_fills_output_ids_from_logprobs() -> None:
    response = _sglang_generate_to_openai_record_response(
        {
            "text": "Hi",
            "meta_info": {
                "input_token_ids": [1, 2],
                "output_token_logprobs": [[-0.1, 3, "H"], [-0.2, 4, "i"]],
                "finish_reason": {"type": "stop"},
            },
        }
    )

    choice = response["choices"][0]
    assert choice["token_ids"] == [3, 4]
    assert response["token_ids"] == [3, 4]
    assert [item["token_id"] for item in choice["logprobs"]["content"]] == [3, 4]


def test_sglang_generate_record_rejects_missing_or_misaligned_logprobs() -> None:
    with pytest.raises(ValueError, match="missing meta_info.output_token_logprobs"):
        _sglang_generate_to_openai_record_response(
            {"text": "x", "output_ids": [3], "meta_info": {}}
        )

    with pytest.raises(ValueError, match="output_ids differ"):
        _sglang_generate_to_openai_record_response(
            {
                "text": "x",
                "output_ids": [3],
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 4, "x"]]
                },
            }
        )


def test_sglang_generate_record_accepts_only_audited_forced_prefix() -> None:
    sampled = [40, 4249, 518]
    forced = [151644, 77091, 198, 151667, 198]
    response = _sglang_generate_to_openai_record_response(
        {
            "text": "sampled",
            "output_ids": forced + sampled,
            "meta_info": {
                "output_token_logprobs": [
                    [-0.1, 40, "I"], [-0.2, 4249, " did"], [-0.3, 518, " it"]
                ]
            },
        }
    )
    assert response["choices"][0]["token_ids"] == sampled

    with pytest.raises(ValueError, match="outside the audited OV2 forced"):
        _sglang_generate_to_openai_record_response(
            {
                "text": "bad",
                "output_ids": [999] + sampled,
                "meta_info": {
                    "output_token_logprobs": [
                        [-0.1, 40, "I"], [-0.2, 4249, " did"], [-0.3, 518, " it"]
                    ]
                },
            }
        )

    with pytest.raises(ValueError, match="sampled-logprob token ids are empty"):
        _sglang_generate_to_openai_record_response(
            {
                "text": "",
                "output_ids": forced,
                "meta_info": {"output_token_logprobs": []},
            }
        )
