from __future__ import annotations

from enum import Enum

import pytest

from polar.rollout.models import SessionResult, SessionStatus, SessionTiming
from polar.trajectory.models import Trace, Trajectory
from slime_bridge import adapter
from slime_bridge.adapter import RolloutLogprobError, session_result_to_samples


class FakeSample:
    class Status(str, Enum):
        COMPLETED = "completed"
        ABORTED = "aborted"
        FAILED = "failed"
        TRUNCATED = "truncated"

    def __init__(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


def _session_result(*, trace: Trace, status: SessionStatus = SessionStatus.COMPLETED) -> SessionResult:
    return SessionResult(
        session_id="session-1",
        task_id="task-1",
        status=status,
        node_id="node-a",
        timing=SessionTiming(init_ms=1.0, run_ms=2.0, postrun_ms=3.0),
        metadata={"policy_version": 5},
        trajectory=Trajectory(
            status="COMPLETED" if status == SessionStatus.COMPLETED else "TIMEOUT",
            metadata={"rollout_step": 7},
            traces=[trace],
        ),
    )


def test_session_result_to_samples_converts_trace_to_slime_like_sample(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    trace = Trace(
        prompt_ids=[1, 2],
        response_ids=[3, 4],
        loss_mask=[1, 0],
        prompt_messages=[{"role": "user", "content": "Say hi"}],
        response_messages=[{"role": "assistant", "content": "Hi"}],
        response_logprobs=[-0.1, -0.2],
        reward=1.0,
        metadata={
            "group_id": "group-1",
            "sglang_meta_info": {"weight_version": "6"},
        },
    )

    samples = session_result_to_samples(
        _session_result(trace=trace),
        group_index=11,
        trajectory_index=2,
        reward_key="score",
    )

    assert len(samples) == 1
    sample = samples[0]
    assert sample.group_index == 11
    assert sample.index == 2
    assert sample.rollout_id == 2
    assert sample.session_id == "session-1"
    assert sample.prompt == [{"role": "user", "content": "Say hi"}]
    assert sample.tokens == [1, 2, 3, 4]
    assert sample.response == "[assistant] Hi"
    assert sample.response_length == 2
    assert sample.reward == {"score": 1.0}
    assert sample.loss_mask == [1, 0]
    assert sample.rollout_log_probs == [-0.1, -0.2]
    assert sample.weight_versions == ["6"]
    assert sample.status == FakeSample.Status.COMPLETED
    assert sample.metadata["polar"]["group_id"] == "group-1"
    assert sample.metadata["polar"]["policy_version"] == 5
    assert sample.metadata["polar"]["rollout_step"] == 7
    assert sample.metadata["polar"]["behavior_weight_version"] == "6"


def test_each_turn_keeps_its_own_behavior_policy_version(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    traces = [
        Trace(
            prompt_ids=[1],
            response_ids=[10 + index],
            loss_mask=[1],
            response_logprobs=[-0.1],
            metadata={
                "sglang_meta_info": {"weight_version": version}
            },
        )
        for index, version in enumerate(("1", "2", "2", "3"))
    ]
    result = SessionResult(
        session_id="session-mixed",
        task_id="task-mixed",
        status=SessionStatus.COMPLETED,
        node_id="node-a",
        trajectory=Trajectory(status="COMPLETED", traces=traces),
    )

    samples = session_result_to_samples(
        result,
        group_index=4,
        trajectory_index=9,
    )

    assert [sample.weight_versions for sample in samples] == [
        ["1"],
        ["2"],
        ["2"],
        ["3"],
    ]
    assert [
        sample.metadata["polar"]["behavior_weight_version"]
        for sample in samples
    ] == ["1", "2", "2", "3"]


def test_session_result_to_samples_keeps_25_turns_as_independent_sequences(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    traces = [
        Trace(
            prompt_ids=[step + 1],
            response_ids=[100 + step],
            loss_mask=[1],
            response_logprobs=[-0.01 * (step + 1)],
            reward=1.0,
            metadata={"format_step_index": step},
        )
        for step in range(25)
    ]
    result = SessionResult(
        session_id="session-25",
        task_id="task-25",
        status=SessionStatus.COMPLETED,
        node_id="node-a",
        trajectory=Trajectory(status="COMPLETED", traces=traces),
    )

    samples = session_result_to_samples(
        result,
        group_index=11,
        trajectory_index=2,
        reward_key="score",
    )

    assert len(samples) == 25
    assert {sample.rollout_id for sample in samples} == {2}
    assert {sample.index for sample in samples} == {2}
    assert [sample.tokens for sample in samples] == [
        [step + 1, 100 + step] for step in range(25)
    ]
    assert all(sample.response_length == 1 for sample in samples)


def test_session_result_to_samples_emits_placeholder_when_trace_is_unusable(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    trace = Trace(
        prompt_ids=[],
        response_ids=[],
        loss_mask=[],
    )

    samples = session_result_to_samples(
        _session_result(trace=trace),
        group_index=1,
        trajectory_index=2,
    )

    assert len(samples) == 1
    assert samples[0].remove_sample is True
    assert samples[0].loss_mask == [0]
    assert samples[0].metadata["polar"]["placeholder"] is True


def test_session_result_to_samples_reconstructs_vlm_prompt_ids(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    monkeypatch.setattr(
        adapter,
        "_build_multimodal_fields",
        lambda _trace: ({"images": ["img"], "videos": None}, {"pixel_values": "tensor"}, [9, 8]),
    )
    trace = Trace(
        prompt_ids=[],
        response_ids=[3],
        loss_mask=[1],
        response_messages=[{"role": "assistant", "content": "Hi"}],
        response_logprobs=[-0.1],
        reward=1.0,
        metadata={"images": ["dummy"], "prompt_text": "rendered"},
    )

    samples = session_result_to_samples(
        _session_result(trace=trace),
        group_index=1,
        trajectory_index=2,
    )

    assert len(samples) == 1
    assert samples[0].tokens == [9, 8, 3]
    assert samples[0].loss_mask == [1]
    assert samples[0].multimodal_train_inputs == {"pixel_values": "tensor"}


def test_session_result_to_samples_drops_vlm_prompt_token_mismatch(monkeypatch, caplog) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    monkeypatch.setattr(
        adapter,
        "_build_multimodal_fields",
        lambda _trace: ({"images": ["img"], "videos": None}, {"pixel_values": "tensor"}, [9, 8]),
    )
    trace = Trace(
        prompt_ids=[9, 7],
        response_ids=[3],
        loss_mask=[1],
        response_messages=[{"role": "assistant", "content": "Hi"}],
        response_logprobs=[-0.1],
        reward=1.0,
        metadata={"images": ["dummy"], "prompt_text": "rendered"},
    )

    samples = session_result_to_samples(
        _session_result(trace=trace),
        group_index=1,
        trajectory_index=2,
    )

    assert len(samples) == 1
    assert samples[0].remove_sample is True
    assert "rollout/trainer prompt token mismatch" in caplog.text


def test_build_multimodal_fields_prefers_trainer_local_processor(monkeypatch) -> None:
    seen: dict[str, str] = {}

    class FakeProcessor:
        def __call__(self, **kwargs):
            assert kwargs["text"] == "rendered prompt"
            return {"input_ids": [[9, 8]], "pixel_values": "tensor"}

    def load_processor(name_or_path: str):
        seen["name_or_path"] = name_or_path
        return FakeProcessor()

    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/trainer/local/processor")
    monkeypatch.setattr(adapter, "_decode_image", lambda _value: "image")
    monkeypatch.setattr(adapter, "_load_processor", load_processor)
    trace = Trace(
        prompt_ids=[],
        response_ids=[3],
        loss_mask=[1],
        metadata={
            "images": ["encoded"],
            "prompt_text": "rendered prompt",
            "processor_model_name": "/cpu/worker/processor",
        },
    )

    multimodal_inputs, train_inputs, prompt_ids = adapter._build_multimodal_fields(trace)

    assert seen["name_or_path"] == "/trainer/local/processor"
    assert multimodal_inputs == {"images": ["image"], "videos": None}
    assert train_inputs == {"pixel_values": "tensor"}
    assert prompt_ids == [9, 8]


def test_build_multimodal_fields_lazy_keeps_compressed_images(monkeypatch) -> None:
    class FakeProcessor:
        def __call__(self, **kwargs):
            return {"input_ids": [[9, 8]], "pixel_values": "large-tensor"}

    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/trainer/local/processor")
    monkeypatch.setenv("SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS", "1")
    monkeypatch.setattr(adapter, "_decode_image", lambda _value: "decoded-image")
    monkeypatch.setattr(adapter, "_load_processor", lambda _name: FakeProcessor())
    trace = Trace(
        prompt_ids=[],
        response_ids=[3],
        loss_mask=[1],
        metadata={"images": ["compressed-jpeg"], "prompt_text": "rendered prompt"},
    )

    multimodal_inputs, train_inputs, prompt_ids = adapter._build_multimodal_fields(trace)

    assert multimodal_inputs is None
    assert train_inputs == {
        adapter._LAZY_MULTIMODAL_KEY: {
            "prompt_text": "rendered prompt",
            "images": ["compressed-jpeg"],
        }
    }
    assert "large-tensor" not in repr(train_inputs)
    assert prompt_ids == [9, 8]


def test_materialize_lazy_multimodal_rechecks_ids_and_casts_bf16(monkeypatch) -> None:
    import torch

    class FakeProcessor:
        def __call__(self, **kwargs):
            assert kwargs["text"] == "rendered prompt"
            assert kwargs["images"] == ["decoded-image"]
            return {
                "input_ids": [[9, 8]],
                "attention_mask": [[1, 1]],
                "pixel_values": torch.tensor([[1.25]], dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 3]], dtype=torch.int64),
            }

    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/trainer/local/processor")
    monkeypatch.setenv("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "bfloat16")
    monkeypatch.setattr(adapter, "_decode_image", lambda _value: "decoded-image")
    monkeypatch.setattr(adapter, "_load_processor", lambda _name: FakeProcessor())
    monkeypatch.setattr(adapter, "_prepare_ov2_images_for_processor", lambda images, _processor: images)
    value = {
        adapter._LAZY_MULTIMODAL_KEY: {
            "prompt_text": "rendered prompt",
            "images": ["compressed-jpeg"],
        }
    }

    materialized = adapter.materialize_lazy_multimodal_train_inputs(
        value,
        expected_tokens=torch.tensor([9, 8, 3]),
        response_length=1,
    )

    assert materialized["pixel_values"].dtype == torch.bfloat16
    assert materialized["image_grid_thw"].dtype == torch.int64
    with pytest.raises(ValueError, match="prompt ids differ"):
        adapter.materialize_lazy_multimodal_train_inputs(
            value,
            expected_tokens=torch.tensor([9, 7, 3]),
            response_length=1,
        )


def test_build_multimodal_fields_reconstructs_text_only_prompt_ids(monkeypatch) -> None:
    class FakeProcessor:
        def __call__(self, **kwargs):
            assert kwargs["text"] == "rendered text-only prompt"
            assert "images" not in kwargs or kwargs["images"] is None
            return {"input_ids": [[7, 6, 5]], "attention_mask": [[1, 1, 1]]}

    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/trainer/local/processor")
    monkeypatch.setattr(adapter, "_load_processor", lambda _name: FakeProcessor())
    trace = Trace(
        prompt_ids=[],
        response_ids=[3],
        loss_mask=[1],
        metadata={"images": [], "prompt_text": "rendered text-only prompt"},
    )

    multimodal_inputs, train_inputs, prompt_ids = adapter._build_multimodal_fields(trace)

    assert multimodal_inputs is None
    assert train_inputs is None
    assert prompt_ids == [7, 6, 5]


def test_prepare_ov2_images_matches_production_patch16_geometry(monkeypatch) -> None:
    from PIL import Image

    processor = type(
        "Processor",
        (),
        {
            "image_processor": type(
                "ImageProcessor",
                (),
                {
                    "patch_size": 16,
                    "merge_size": 2,
                    "min_pixels": 3136,
                    "max_pixels": 602112,
                    "size": {
                        "shortest_edge": 3136,
                        "longest_edge": 602112,
                    },
                },
            )()
        },
    )()
    monkeypatch.setenv("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE", "1")
    monkeypatch.setenv("SGLANG_MIN_PIXELS", "100352")
    monkeypatch.setenv("SGLANG_MAX_PIXELS", "4000000")

    resized = adapter._prepare_ov2_images_for_processor(
        [Image.new("RGB", (1920, 1080))], processor
    )

    assert resized[0].size == (1920, 1088)
    assert processor.image_processor.patch_size == 16
    assert processor.image_processor.min_pixels == 100352
    assert processor.image_processor.max_pixels == 4000000
    assert processor.image_processor.size == {
        "shortest_edge": 100352,
        "longest_edge": 4000000,
    }


def test_prepare_ov2_images_is_opt_in(monkeypatch) -> None:
    from PIL import Image

    processor = type(
        "Processor",
        (),
        {
            "image_processor": type(
                "ImageProcessor",
                (),
                {"patch_size": 16, "merge_size": 2},
            )()
        },
    )()
    image = Image.new("RGB", (1920, 1080))
    monkeypatch.delenv("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE", raising=False)

    prepared = adapter._prepare_ov2_images_for_processor([image], processor)

    assert prepared == [image]
    assert prepared[0].size == (1920, 1080)


def test_session_result_to_samples_requires_logprobs_for_trainable_tokens(monkeypatch) -> None:
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: FakeSample)
    trace = Trace(
        prompt_ids=[1],
        response_ids=[2],
        loss_mask=[1],
        response_logprobs=None,
    )

    with pytest.raises(RolloutLogprobError, match="missing rollout_log_probs"):
        session_result_to_samples(
            _session_result(trace=trace),
            group_index=1,
            trajectory_index=2,
        )
