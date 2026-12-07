from __future__ import annotations

import asyncio

from polar.trajectory.models import CompletionRecord, CompletionSession
from slime_cua.polar.osworld_vlm_builder import OSWorldVLMBuilder


def _completion(*, broken: bool) -> CompletionRecord:
    return CompletionRecord(
        completion_id="completion-1",
        request={
            "messages": [{"role": "user", "content": "<image>Do x"}],
            "text": "rendered prompt",
        },
        original_request={
            "messages": [{"role": "user", "content": "<image>Do x"}],
            "text": "rendered prompt",
            "image_data": ["data:image/png;base64,AAAA"],
            "sampling_params": {"max_new_tokens": 8},
        },
        response={
            "choices": [
                {
                    "input_token_ids": [1, 2],
                    "token_ids": [3, 4],
                    "message": {"role": "assistant", "content": "bad" if broken else "ok"},
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [
                            {"token_id": 3, "logprob": -0.1},
                            {"token_id": 4, "logprob": -0.2},
                        ]
                    },
                }
            ],
            "meta_info": {"finish_reason": {"type": "stop"}},
        },
        metadata={
            "processor_model_name": "Qwen/Qwen3-VL-4B-Thinking",
            "qwen3vl_parse_status": "parser_empty_actions" if broken else "ok",
            "qwen3vl_broken": broken,
        },
    )


def test_osworld_vlm_builder_masks_broken_completion() -> None:
    session = CompletionSession(
        session_id="session-1",
        task_id="task-1",
        completions=[_completion(broken=True)],
        metadata={"group_id": 9},
    )

    traj = asyncio.run(OSWorldVLMBuilder().build(session))

    assert traj.status == "COMPLETED"
    assert traj.metadata["builder"] == "osworld_vlm"
    assert traj.metadata["qwen3vl_broken_count"] == 1
    assert traj.metadata["qwen3vl_parse_status_counts"] == {"parser_empty_actions": 1}
    assert traj.metadata["group_id"] == 9
    trace = traj.traces[0]
    assert trace.loss_mask == [0, 0]
    assert trace.response_logprobs == [-0.1, -0.2]
    assert trace.metadata["images"] == ["data:image/png;base64,AAAA"]
    assert trace.metadata["prompt_text"] == "rendered prompt"


def test_osworld_vlm_builder_keeps_good_completion_trainable() -> None:
    session = CompletionSession(session_id="session-1", completions=[_completion(broken=False)])

    traj = asyncio.run(OSWorldVLMBuilder().build(session))

    assert traj.metadata["qwen3vl_broken_count"] == 0
    assert traj.traces[0].loss_mask == [1, 1]


def test_osworld_vlm_builder_explodes_25_turns_without_prefix_merge() -> None:
    completions = []
    for step in range(25):
        completion = _completion(broken=False)
        completions.append(
            completion.model_copy(
                update={
                    "completion_id": f"completion-{step:02d}",
                    "timestamp": f"2026-08-30T00:00:{step:02d}Z",
                    "metadata": {
                        **completion.metadata,
                        "format_step_index": step,
                    },
                }
            )
        )

    traj = asyncio.run(
        OSWorldVLMBuilder().build(
            CompletionSession(session_id="session-25", completions=completions)
        )
    )

    assert traj.metadata["record_count"] == 25
    assert traj.metadata["trace_count"] == 25
    assert len(traj.traces) == 25
    assert [trace.metadata["format_step_index"] for trace in traj.traces] == list(range(25))
    assert all(trace.response_ids == [3, 4] for trace in traj.traces)
    assert all(trace.loss_mask == [1, 1] for trace in traj.traces)
