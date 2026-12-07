"""Real-processor parity for chunked CPU prep and the exact identity check.

Gated on EARLY_MM_TEST_PROCESSOR (a local audited OV2 processor directory), like
test_early_mm.py's real-data parity test. CPU-only; Ray is never started.
"""
from __future__ import annotations

import base64
import copy
import os
import random
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from slime.ray import mm_preprocess as runtime
from slime.utils import mm_preprocess as util
from slime.utils.mm_preprocess import LAZY_KEY, chunk_bounds, chunk_weights, shard_key
from test_mm_preprocess_runtime import ledger_handle, worker

_IMAGES = [
    [("RGB", (160, 120), "JPEG")],
    [("RGBA", (93, 157), "PNG"), ("L", (128, 128), "PNG")],
    [("RGB", (300, 200), "PNG")],
    [("RGB", (64, 480), "JPEG"), ("RGB", (250, 90), "JPEG"), ("L", (77, 77), "PNG")],
    [("RGB", (128, 128), "PNG")],
]
_INPUT_KEYS = ("tokens", "response_lengths", "multimodal_train_inputs", "partition")


@pytest.fixture(autouse=True)
def prohibit_ray_start(monkeypatch):
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("Ray startup is forbidden"))
    assert not ray.is_initialized()


def _noise_image(mode, size, fmt, seed):
    from PIL import Image
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    image = Image.frombytes(mode, size, random.Random(seed).randbytes(size[0] * size[1] * channels))
    buf = BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def real_shard(monkeypatch):
    root = os.environ.get("EARLY_MM_TEST_PROCESSOR")
    if not root:
        pytest.skip("set EARLY_MM_TEST_PROCESSOR to a local audited OV2 processor for real-data parity")
    assert Path(root).is_dir()
    for name, value in {"SLIME_BRIDGE_PROCESSOR_MODEL": root, "SLIME_BRIDGE_MM_PRODUCER_MODE": "geometry",
                        "SLIME_BRIDGE_OV2_PREPROCESS_RESIZE": "1", "SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE": "bf16",
                        "SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS": "1", "SLIME_BRIDGE_CPU_PREPROCESS_METADATA": "1",
                        "SGLANG_MIN_PIXELS": "100352", "SGLANG_MAX_PIXELS": "4000000"}.items():
        monkeypatch.setenv(name, value)
    from slime_bridge import adapter
    tokens, values = [], []
    for i, specs in enumerate(_IMAGES):
        images = [_noise_image(mode, size, fmt, 1000 * i + j) for j, (mode, size, fmt) in enumerate(specs)]
        prompt = ("<|im_start|>user\n" + "<|vision_start|><|image_pad|><|vision_end|>\n" * len(images)
                  + f"Step {i}.\n<|im_end|>\n<|im_start|>assistant\n")
        _, value, ids = adapter._build_multimodal_fields(NS(metadata={"images": images, "prompt_text": prompt}))
        tokens.append(ids + [151645])
        values.append(value)
    n = len(tokens)
    shard = {"tokens": tokens, "response_lengths": [1] * n, "multimodal_train_inputs": values,
             "partition": list(range(n)), "rewards": [1.0] * n, "raw_reward": [1.0] * n,
             "total_lengths": [len(t) for t in tokens], "micro_batch_indices": [list(range(n))],
             "loss_masks": [[1]] * n}
    return shard, util.capture_spec()


def _assert_same_pixels(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert list(got) == list(want)
        for name, tensor in want.items():
            assert got[name].dtype == tensor.dtype and got[name].shape == tensor.shape, name
            assert torch.equal(got[name], tensor), name


@pytest.mark.parametrize("chunks", [2, 3, 5])
def test_real_processor_chunked_materialize_is_bitwise_equal(real_shard, chunks):
    shard, spec = real_shard
    expected = util.materialize_shard(shard, spec)["multimodal_train_inputs"]
    merged = []
    for start, end in chunk_bounds(chunk_weights(shard), chunks):
        part = {key: shard[key][start:end] for key in _INPUT_KEYS}
        merged.extend(util.materialize_shard(part, spec)["multimodal_train_inputs"])
    _assert_same_pixels(merged, expected)


def _exact_skeleton(shard):
    skeleton = {key: copy.deepcopy(shard[key]) for key in _INPUT_KEYS}
    contract = {"nonce": "real-exact", "manifest": "m", "plan": "p", "identity_check": "exact"}
    return skeleton, {**skeleton, "_pixel_contract": contract}


def test_real_processor_exact_key_worker_and_bind(real_shard, monkeypatch):
    shard, spec = real_shard
    expected = util.materialize_shard(shard, spec)["multimodal_train_inputs"]
    snapshot, submitted = _exact_skeleton(shard)
    key = shard_key("real", 2, 0, submitted)
    assert "pixel_input_fingerprint" in key and "pixel_input_digest" not in key
    ledger = ledger_handle(30 * 1024**3)
    w = worker(monkeypatch, spec, ledger)
    monkeypatch.setattr(runtime.ray, "put", lambda x: copy.deepcopy(x))
    result, receipt = w.prepare(submitted, key, "real-exact-lease")
    assert receipt["status"] == "prepared"
    ticket = runtime.PixelPreparationTicket(result, receipt, key, spec["digest"], "node", ledger, "real-exact-lease")
    ticket.snapshot = snapshot
    box = runtime.bind_pixels(ticket, shard)
    merged = runtime.merge_pixels(box, box.inner, 0)
    _assert_same_pixels(merged["multimodal_train_inputs"], expected)
    runtime.release_prepared_shards([box], 10)
    assert ledger.value.stats()["reserved"] == 0


def test_real_processor_exact_key_rejects_swapped_image_bytes(real_shard, monkeypatch):
    # The exact-mode worker key names images by producer hashes; estimate_shard must
    # still catch image bytes that differ from those hashes.
    shard, spec = real_shard
    _, submitted = _exact_skeleton(shard)
    key = shard_key("real", 2, 0, submitted)
    tampered = copy.deepcopy(submitted)
    images = tampered["multimodal_train_inputs"][0][LAZY_KEY]["images"]
    images[0] = _noise_image("RGB", (160, 120), "JPEG", seed=424242)
    assert shard_key("real", 2, 0, tampered) == key  # the key alone cannot see the swap
    w = worker(monkeypatch, spec, ledger_handle(30 * 1024**3))
    with pytest.raises(ValueError, match="image content does not match preprocessing estimate"):
        w.prepare(tampered, key, "real-tamper-lease")
