"""CPU-only exact producer parity. Set SLIME_TEST_REAL_MM_MODEL for pinned tests."""
from __future__ import annotations

import base64
import copy
from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from slime.utils import mm_preprocess as m
from slime_bridge import adapter, mm_geometry as geometry


@pytest.fixture
def pinned(monkeypatch):
    model = os.environ.get("SLIME_TEST_REAL_MM_MODEL")
    if not model:
        pytest.skip("set SLIME_TEST_REAL_MM_MODEL to audited local OV2 processor")
    assert Path(model).is_dir()
    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", model)
    monkeypatch.setenv("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE", "1")
    monkeypatch.setenv("SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS", "1")
    monkeypatch.setenv("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "bf16")
    monkeypatch.setenv("SLIME_BRIDGE_CPU_PREPROCESS_METADATA", "1")
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "geometry")
    monkeypatch.setenv("SGLANG_MIN_PIXELS", "100352")
    monkeypatch.setenv("SGLANG_MAX_PIXELS", "4000000")
    return adapter._load_processor(model)


def encoded_image(size, fmt="JPEG", mode="RGB"):
    width, height = size
    y, x = np.indices((height, width))
    pixels = np.stack(((x + y) % 256, (7 * x + y) % 256, (x + 11 * y) % 256), axis=-1).astype(np.uint8)
    image = Image.fromarray(pixels).convert(mode)
    stream = BytesIO()
    image.save(stream, format=fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(stream.getvalue()).decode()


def trace_for(images):
    # Real history with differently sized images, special tokens and Unicode.
    prompt = "<|im_start|>system\nGUI assistant. café 中文 🖱️<|im_end|>\n"
    for i in range(len(images)):
        prompt += ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                   f"Observation {i}<|im_end|>\n")
        if i + 1 < len(images):
            prompt += f"<|im_start|>assistant\nclick({i}, 12)<|im_end|>\n"
    if not images:
        prompt += "<|im_start|>user\nText-only action, 2 + 2?<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return SimpleNamespace(metadata={"prompt_text": prompt, "images": images})


def shard_for(value, ids):
    return {"partition": [3], "total_lengths": [5, 6, 7, len(ids) + 2],
            "tokens": [ids + [123, 124]], "response_lengths": [2],
            "multimodal_train_inputs": [value], "rewards": [0.7],
            "loss_masks": [[1, 0]], "rollout_log_probs": [[-0.3, -0.2]],
            "weight_versions": [["15"]], "micro_batch_indices": [[0]]}


@pytest.mark.parametrize("sizes,fmt,mode", [
    ([(389, 251)], "JPEG", "RGB"),
    ([(1920, 1080)], "JPEG", "RGB"),
    ([(1, 1)], "PNG", "RGBA"),
    ([(4096, 2160)], "JPEG", "RGB"),
    ([(256, 256), (319, 731), (1024, 768), (256, 256)], "PNG", "L"),
    ([], "JPEG", "RGB"),
])
def test_real_processor_ids_pixels_budget_history_exact(pinned, monkeypatch, sizes, fmt, mode):
    trace = trace_for([encoded_image(size, fmt, mode) for size in sizes])
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "full")
    _, full, full_ids = adapter._build_multimodal_fields(trace)
    full_spec = m.capture_spec()
    full_shard = shard_for(full, full_ids)
    full_estimate = m.estimate_shard(full_shard, full_spec)
    full_pixels = adapter.materialize_lazy_multimodal_train_inputs(full, expected_tokens=full_ids + [123, 124], response_length=2)
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "geometry")
    _, compact, ids = adapter._build_multimodal_fields(trace)
    assert ids == full_ids
    spec = m.capture_spec()
    shard = shard_for(compact, ids)
    estimate = m.estimate_shard(shard, spec)
    assert estimate["output_bytes"] == full_estimate["output_bytes"]
    assert estimate["reservation_bytes"] >= full_estimate["reservation_bytes"]
    if not sizes:
        assert compact is full is full_pixels is None
        return
    a, b = copy.deepcopy(compact[m.LAZY_KEY][m.ESTIMATE_KEY]), copy.deepcopy(full[m.LAZY_KEY][m.ESTIMATE_KEY])
    assert a.pop("spec_digest") != b.pop("spec_digest")  # mode intentionally bound
    assert a.pop("image_resources")["raster_scratch_bytes"] > 0
    assert a == b
    prepared = m.materialize_shard(shard, spec)
    for key in shard:
        if key != "multimodal_train_inputs":
            assert prepared[key] is shard[key]
    pixels = prepared["multimodal_train_inputs"][0]
    assert pixels.keys() == full_pixels.keys()
    for key in pixels:
        assert pixels[key].dtype == full_pixels[key].dtype
        assert torch.equal(pixels[key], full_pixels[key]), key
    assert not torch.cuda.is_initialized()


def test_producer_performs_no_decode_resize_or_pixel_work(pinned, monkeypatch):
    trace = trace_for([encoded_image((513, 479)), encoded_image((711, 321), "PNG")])
    original_image_processor = pinned.image_processor
    def prohibited(*args, **kwargs):
        pytest.fail("geometry producer performed full image work")
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_decode_image", prohibited)
        patch.setattr(Image.Image, "convert", prohibited)
        patch.setattr(Image.Image, "resize", prohibited)
        patch.setattr(type(original_image_processor), "__call__", prohibited)
        _, compact, ids = adapter._build_multimodal_fields(trace)
    assert pinned.image_processor is original_image_processor
    assert compact and ids
    adapter.materialize_lazy_multimodal_train_inputs(compact, expected_tokens=ids + [1], response_length=1)


@pytest.mark.parametrize("bounds", [(3136, 12001), (100352, 130003), (3136, 4000000)])
def test_both_resize_rounds_exact(pinned, monkeypatch, bounds):
    monkeypatch.setenv("SGLANG_MIN_PIXELS", str(bounds[0]))
    monkeypatch.setenv("SGLANG_MAX_PIXELS", str(bounds[1]))
    trace = trace_for([encoded_image((31, 97)), encoded_image((517, 299))])
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "full")
    _, full, full_ids = adapter._build_multimodal_fields(trace)
    full_meta = copy.deepcopy(full[m.LAZY_KEY][m.ESTIMATE_KEY])
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "geometry")
    _, value, ids = adapter._build_multimodal_fields(trace)
    assert ids == full_ids
    geo_meta = copy.deepcopy(value[m.LAZY_KEY][m.ESTIMATE_KEY])
    full_meta.pop("spec_digest"); geo_meta.pop("spec_digest"); geo_meta.pop("image_resources")
    assert geo_meta == full_meta
    adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)


@pytest.mark.parametrize("fault", ["images", "extra_image", "missing_image", "prompt", "video", "config", "lazy", "resize", "dtype", "source", "kwargs"])
def test_unsupported_producer_fails_not_drops(pinned, monkeypatch, fault):
    trace = trace_for([encoded_image((64, 64))])
    if fault == "images": trace.metadata["images"] = ["invalid-base64", ""]
    elif fault == "extra_image": trace.metadata["images"] *= 2
    elif fault == "missing_image": trace.metadata["images"] = []
    elif fault == "prompt": trace.metadata["prompt_text"] = None
    elif fault == "video": trace.metadata["prompt_text"] += pinned.video_token
    elif fault == "config": monkeypatch.setattr(pinned.image_processor, "temporal_patch_size", 2)
    elif fault == "lazy": monkeypatch.setenv("SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS", "0")
    elif fault == "resize": monkeypatch.setenv("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE", "0")
    elif fault == "dtype": monkeypatch.setenv("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "fp32")
    elif fault == "source":
        monkeypatch.setattr(geometry, "_check_source", lambda *a: (_ for _ in ()).throw(ValueError("unsupported source")))
    else: monkeypatch.setattr(adapter, "_processor_kwargs", lambda _: {"return_tensors": "pt"})
    with pytest.raises(adapter.CpuPreprocessContractError):
        adapter._build_multimodal_fields(trace)


@pytest.mark.parametrize("fault", ["spec", "image", "prompt_text", "ids", "shape", "bytes", "source"])
def test_inline_fallback_validates_present_contract(pinned, fault):
    _, value, ids = adapter._build_multimodal_fields(trace_for([encoded_image((193, 253))]))
    payload = value[m.LAZY_KEY]
    meta = payload[m.ESTIMATE_KEY]
    if fault == "spec": meta["spec_digest"] = "wrong"
    elif fault == "image": payload["images"][0] += "different"
    elif fault == "prompt_text": payload["prompt_text"] += "different"
    elif fault == "ids": ids[0] = 123
    elif fault == "shape": meta["tensors"]["pixel_values"]["shape"].reverse()
    elif fault == "bytes": meta["output_bytes"] += 1
    else: meta["source_tensor_bytes"] = 1
    with pytest.raises(ValueError):
        adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)


def test_corrupt_body_rejected_at_destination_not_silently_dropped(pinned):
    encoded = encoded_image((640, 480)).split(",")[1]
    raw = base64.b64decode(encoded)
    # A valid JPEG header and SOF size, but an incomplete entropy-coded body.
    truncated = base64.b64encode(raw[:len(raw) // 2]).decode()
    _, value, ids = adapter._build_multimodal_fields(trace_for([truncated]))
    with pytest.raises(OSError):
        adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)


def test_missing_legacy_estimate_fallback_keeps_exact_data(pinned):
    _, value, ids = adapter._build_multimodal_fields(trace_for([encoded_image((197, 383))]))
    expected = adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)
    del value[m.LAZY_KEY][m.ESTIMATE_KEY]
    assert m.estimate_shard(shard_for(value, ids), m.capture_spec())["reason"] == "missing_estimate"
    actual = adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)
    assert all(torch.equal(actual[k], expected[k]) for k in actual)
    with pytest.raises(ValueError, match="prompt ids differ"):
        adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=[42] + ids[1:] + [1], response_length=1)


def test_geometry_prompt_mismatch_is_fatal_not_trace_drop(monkeypatch):
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "geometry")
    monkeypatch.setattr(adapter, "_build_multimodal_fields", lambda _: (None, None, [1, 2]))
    trace = SimpleNamespace(response_ids=[3], prompt_ids=[4, 5], prompt_messages=[], response_messages=[])
    with pytest.raises(adapter.CpuPreprocessContractError, match="prompt token mismatch"):
        adapter._build_sample(Sample=object, result=SimpleNamespace(session_id="test"), trace=trace,
                              trace_index=0, group_index=0, index=0, reward_key="reward")


def test_invalid_mode_is_fatal_and_default_full(monkeypatch):
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", "unknown")
    with pytest.raises(adapter.CpuPreprocessContractError):
        adapter._build_multimodal_fields(SimpleNamespace(metadata={}))
    monkeypatch.delenv("SLIME_BRIDGE_MM_PRODUCER_MODE")
    assert adapter._build_multimodal_fields(SimpleNamespace(metadata={})) == (None, None, None)


def test_source_guard_rejects_unlisted_or_changed_file(tmp_path):
    path = tmp_path / "source.py"
    path.write_text("different source")
    with pytest.raises(ValueError, match="source"):
        geometry._check_source("transformers.processing_utils", str(path))
    with pytest.raises(ValueError, match="source"):
        geometry._check_source("unknown.processor", str(path))


def test_exactly_one_full_pixel_pass_and_decode_at_destination(pinned, monkeypatch):
    trace = trace_for([encoded_image((512, 383)), encoded_image((257, 619))])
    count = {"decode": 0, "pixels": 0}
    decode = adapter._decode_image
    preprocess = type(pinned.image_processor)._preprocess
    def counted_decode(*args, **kwargs):
        count["decode"] += 1
        return decode(*args, **kwargs)
    def counted_pixels(*args, **kwargs):
        count["pixels"] += 1
        return preprocess(*args, **kwargs)
    monkeypatch.setattr(adapter, "_decode_image", counted_decode)
    monkeypatch.setattr(type(pinned.image_processor), "_preprocess", counted_pixels)
    for mode, expected in [("full", {"decode": 4, "pixels": 2}), ("geometry", {"decode": 2, "pixels": 1})]:
        count.update(decode=0, pixels=0)
        monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", mode)
        _, value, ids = adapter._build_multimodal_fields(trace)
        adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)
        assert count == expected


def test_complete_training_sample_semantics_unchanged(pinned, monkeypatch):
    from polar.rollout.models import SessionResult, SessionStatus
    from polar.trajectory.models import Trace, Trajectory
    from slime.utils.types import Sample

    traces = []
    images = [encoded_image((197, 323)), encoded_image((427, 259), "PNG")]
    for index in range(2):
        metadata = trace_for(images[:index + 1]).metadata
        metadata["sglang_meta_info"] = {"weight_version": str(14 + index)}
        traces.append(Trace(prompt_ids=[], response_ids=[123, 124], loss_mask=[1, 0],
                            response_logprobs=[-0.2, -0.3], reward=0.75,
                            prompt_messages=[{"role": "user", "content": f"turn {index}"}],
                            response_messages=[{"role": "assistant", "content": "click"}],
                            metadata=metadata))
    result = SessionResult(session_id="session", task_id="task", status=SessionStatus.COMPLETED,
                           node_id="node", trajectory=Trajectory(status="COMPLETED", traces=traces))
    monkeypatch.setattr(adapter, "_load_sample_type", lambda: Sample)
    values = []
    for mode in ("full", "geometry"):
        monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", mode)
        samples = adapter.session_result_to_samples(result, 7, trajectory_index=2)
        assert len(samples) == 2
        cleaned = []
        for sample in samples:
            data = copy.deepcopy(vars(sample))
            data["multimodal_train_inputs"][m.LAZY_KEY][m.ESTIMATE_KEY].pop("spec_digest")
            data["multimodal_train_inputs"][m.LAZY_KEY][m.ESTIMATE_KEY].pop("image_resources", None)
            cleaned.append(data)
        values.append(cleaned)
    assert values[0] == values[1]
    assert [sample["reward"] for sample in values[1]] == [{"score": 0.75}] * 2
    assert [sample["weight_versions"] for sample in values[1]] == [["14"], ["15"]]


@pytest.mark.parametrize("mode", ["full", "geometry"])
def test_invalid_zero_dimension_resize_is_error_not_drop(pinned, monkeypatch, mode):
    monkeypatch.setenv("SLIME_BRIDGE_MM_PRODUCER_MODE", mode)
    monkeypatch.setenv("SGLANG_MIN_PIXELS", "1000")
    monkeypatch.setenv("SGLANG_MAX_PIXELS", "1201")
    with pytest.raises(adapter.CpuPreprocessContractError):
        adapter._build_multimodal_fields(trace_for([encoded_image((31, 97))]))


@pytest.mark.parametrize("fault", ["null", "nan", "inf", "bool", "float", "tensors", "source_underestimate"])
def test_invalid_present_estimate_never_legacy_fallback(pinned, fault):
    _, value, ids = adapter._build_multimodal_fields(trace_for([encoded_image((193, 253))]))
    meta = value[m.LAZY_KEY][m.ESTIMATE_KEY]
    if fault == "null": value[m.LAZY_KEY][m.ESTIMATE_KEY] = None
    elif fault == "nan": meta["source_tensor_bytes"] = float("nan")
    elif fault == "inf": meta["source_tensor_bytes"] = float("inf")
    elif fault == "bool": meta["output_bytes"] = True
    elif fault == "float": meta["output_bytes"] = float(meta["output_bytes"])
    elif fault == "tensors": meta["tensors"] = []
    else: meta["source_tensor_bytes"] = meta["output_bytes"]
    with pytest.raises(ValueError):
        adapter.materialize_lazy_multimodal_train_inputs(value, expected_tokens=ids + [1], response_length=1)


def test_concurrent_geometry_does_not_mutate_shared_processor_state(pinned):
    from concurrent.futures import ThreadPoolExecutor

    trace = trace_for([encoded_image((397, 299)), encoded_image((257, 593), "PNG")])
    image_processor = pinned.image_processor
    tokenizer = pinned.tokenizer
    image_config = copy.deepcopy(image_processor.to_dict())
    tokenizer_config = copy.deepcopy(tokenizer.init_kwargs)
    tokenizer_backend = tokenizer.backend_tokenizer.to_str()
    with geometry._TOKENIZER_CACHE_LOCK:
        geometry._isolated_tokenizer.cache_clear()
    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(executor.map(adapter._build_multimodal_fields, [trace] * 12))
    assert all(output == outputs[0] for output in outputs)
    assert pinned.image_processor is image_processor
    assert pinned.image_processor.to_dict() == image_config
    assert pinned.tokenizer is tokenizer
    assert tokenizer.init_kwargs == tokenizer_config
    assert tokenizer.backend_tokenizer.to_str() == tokenizer_backend
    assert geometry._isolated_tokenizer.cache_info().misses == 1
    isolated, _ = geometry._isolated_tokenizer(pinned)
    assert isolated is not tokenizer
    assert isolated.backend_tokenizer is not tokenizer.backend_tokenizer


def test_source_raster_bound_precedes_admission(pinned,monkeypatch):
    monkeypatch.setenv("SGLANG_MAX_PIXELS","100352")
    _, value, ids = adapter._build_multimodal_fields(trace_for([encoded_image((4096,4096),"PNG")]))
    estimate=m.estimate_shard(shard_for(value,ids),m.capture_spec())
    assert estimate["scratch_bytes"] >= 16*4096*4096
    meta=value[m.LAZY_KEY][m.ESTIMATE_KEY]
    meta["tensors"]["pixel_values"]={"shape":[4,768],"dtype":"torch.bfloat16","bytes":6144}
    meta["output_bytes"]=6168;meta["source_tensor_bytes"]=12312
    with pytest.raises(ValueError,match="geometry.*byte"):
        m.estimate_shard(shard_for(value,ids),m.capture_spec())


def test_present_resource_bound_cannot_be_omitted(pinned):
    _, value, ids = adapter._build_multimodal_fields(trace_for([encoded_image((128,128))]))
    del value[m.LAZY_KEY][m.ESTIMATE_KEY]["image_resources"]
    with pytest.raises(ValueError,match="resource bound"):
        m.estimate_shard(shard_for(value,ids),m.capture_spec())
