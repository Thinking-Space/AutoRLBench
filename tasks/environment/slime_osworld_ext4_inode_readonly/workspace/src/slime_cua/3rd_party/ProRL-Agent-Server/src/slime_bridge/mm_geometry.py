"""Pinned OV2 image geometry producer: no decode, resize, or pixel allocation.

This is deliberately NOT a generic HF processor implementation. The source and
configuration allowlist describes the audited transformers 4.57.3 OV2 contract.
A dependency upgrade requires parity revalidation and an explicit allowlist
update; unsupported inputs fail the rollout rather than silently changing data.
The real processor still performs text expansion and tokenization on a private
shallow copy. Only its image-input provider is replaced with exact small grids.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import inspect
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

# Full module hashes include inherited kwargs/tokenization/image behavior, not
# just the small formulas copied here. Artifact hashes remain in capture_spec.
_SOURCE_SHA256 = {
    'transformers.image_utils': '4ee4b03eb9bc9d9b2d882c0ec3972d828a0fc1af9620f34ac9d196ddc816c47d',
    'transformers.image_transforms': '88e55f70d49404d85b4cca3b0826bf9e29630eb0afb828d37f4347c1fb07986e',
    "transformers.models.qwen2_5_vl.processing_qwen2_5_vl": "6a88107b85320ca9ee1154731530db584ba048a12aff1ebab2f7bdc77062184d",
    "transformers.processing_utils": "6c29de5c3fc674cf21ba6377a39cbafb2ba3e4bc2d1202d4b944f8cf840e6f33",
    "transformers.utils.hub": "bc8f49e9360b904c4382c830b58b5b70d7df5ed66fd90b298bfb0edc23e2e846",
    "transformers.models.qwen2_vl.image_processing_qwen2_vl_fast": "09bfa9b17df7c3f0c6159bc34008ee50f21d2472cd5bae7e5c21ba1ca13a423c",
    "transformers.image_processing_utils_fast": "038a4aa9e57716be46a18822f5f2f977c8a5b9d0e9cc3db63f032cddafd7d1ac",
    "transformers.image_processing_utils": "740d1fecbdf24983538443b24d9215b50c494b8abed460346bcd8f3c3d69d249",
    "transformers.image_processing_base": "c3766adb0df08caac6f278f5378c1864205af3b95d89ef3acdd866c80070f24f",
    "transformers.models.qwen2.tokenization_qwen2_fast": "1025a3b86526283bd86a447f0fe2d991d09775b32d3fdcc233c9e447b0611049",
    "transformers.tokenization_utils_fast": "558e454ee6850e90e8bc5d1782e35878dfda1da9bfdf997ae113fa7ff771a0f3",
    "transformers.tokenization_utils_base": "d9d46a3012baf4636dd5213043a5b983d975cac3cd99dc8cee074b8a9fee2b91",
    "transformers.models.qwen2_vl.image_processing_qwen2_vl": "7820a0fcca107e75605e08d9b774285ca2b0316f857bc0225c779794705ecf4f",
}
_IMAGE_CONFIG = {
    "_processor_class": "Qwen2_5_VLProcessor", "image_processor_type": "Qwen2VLImageProcessorFast",
    "crop_size": None, "data_format": "channels_first", "default_to_square": True,
    "device": None, "disable_grouping": None, "do_center_crop": None,
    "do_convert_rgb": True, "do_normalize": True, "do_pad": None, "do_rescale": True,
    "do_resize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711], "input_data_format": None,
    "merge_size": 2, "pad_size": None, "patch_size": 16, "resample": 3,
    "rescale_factor": 1 / 255, "return_tensors": None, "temporal_patch_size": 1,
}


@lru_cache(maxsize=32)
def _check_source(module, filename):
    expected = _SOURCE_SHA256.get(module)
    if expected is None or hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
        raise ValueError(f"geometry producer does not support processor source: {module}")


def validate_processor(processor):
    from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast

    for obj, expected in ((processor, Qwen2_5_VLProcessor),
                          (processor.image_processor, Qwen2VLImageProcessorFast),
                          (processor.tokenizer, Qwen2TokenizerFast)):
        if type(obj) is not expected:
            raise ValueError(f"geometry producer does not support class {type(obj)}")
        for cls in type(obj).__mro__:
            if cls is not object:
                _check_source(cls.__module__, inspect.getfile(cls))
    _check_source(smart_resize.__module__, inspect.getfile(smart_resize))
    from transformers import image_transforms, image_utils
    for module in (image_transforms, image_utils):
        _check_source(module.__name__, module.__file__)
    # OV2 unconditionally installs these bounds before the real image call.
    config = processor.image_processor.to_dict()
    for name in ("size", "min_pixels", "max_pixels"):
        config.pop(name, None)
    if config != _IMAGE_CONFIG:
        raise ValueError("geometry producer does not support image processor configuration")
    if os.environ.get("SLIME_BRIDGE_OV2_PREPROCESS_RESIZE") != "1":
        raise ValueError("geometry producer requires OV2 preprocessing resize")
    if os.environ.get("SLIME_BRIDGE_LAZY_MULTIMODAL_TRAIN_INPUTS") != "1":
        raise ValueError("geometry producer requires lazy multimodal inputs")
    if os.environ.get("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "").lower() not in {"bf16", "bfloat16"}:
        raise ValueError("geometry producer requires BF16 multimodal tensors")


def _image_grid(encoded):
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from slime_bridge.adapter import _smart_resize_geometry

    if not isinstance(encoded, str) or not encoded:
        raise ValueError("geometry producer requires nonempty encoded image strings")
    if encoded.startswith("data:"):
        _, encoded = encoded.split(",", 1)
    # Header parsing only. In particular, no load(), convert(), or resize(). A
    # corrupt JPEG body can pass this check; the destination's exact full decode
    # must reject it before training, including the inline lazy fallback path.
    with Image.open(BytesIO(base64.b64decode(encoded, validate=False))) as image:
        if image.format not in {"JPEG", "PNG"} or getattr(image, "n_frames", 1) != 1:
            raise ValueError("geometry producer supports single-frame JPEG/PNG only")
        width, height = image.size
    min_pixels = int(os.environ.get("SGLANG_MIN_PIXELS", "100352"))
    max_pixels = int(os.environ.get("SGLANG_MAX_PIXELS", "4000000"))
    height, width = _smart_resize_geometry(height, width, factor=32,
                                         min_pixels=min_pixels, max_pixels=max_pixels)
    if min(height, width) <= 0:
        raise ValueError("OV2 preprocessing produced invalid image geometry")
    # Do NOT assume the HF second resize is always a no-op. Non-aligned bounds
    # can make it change the OV2 first result, so run the real pinned formula.
    height, width = smart_resize(height, width, factor=32, min_pixels=min_pixels, max_pixels=max_pixels)
    if min(height, width) <= 0 or height % 32 or width % 32:
        raise ValueError("HF preprocessing produced invalid image geometry")
    return [1, height // 16, width // 16]


# HF's tokenizer call can configure padding/truncation on its Rust backend.
# Isolate that mutable state from the shared real processor, without allocating
# one large vocabulary copy per sample or per bridge thread. Tokenization only
# is serialized per processor; header parsing/geometry run outside this lock.
_TOKENIZER_CACHE_LOCK = Lock()


@lru_cache(maxsize=8)
def _isolated_tokenizer(processor):
    return copy.deepcopy(processor.tokenizer), Lock()


class _GeometryImages:
    merge_size = 2

    def __init__(self, grids):
        self.grids = grids

    def __call__(self, *, images, **kwargs):
        import torch
        if kwargs not in ({}, {"return_tensors": "pt"}) or len(images) != len(self.grids):
            raise ValueError("unsupported geometry image-call kwargs")
        return {"image_grid_thw": torch.tensor(self.grids, dtype=torch.int64, device="cpu")}


def build_geometry_fields(trace):
    from slime_bridge import adapter
    from slime.utils.mm_preprocess import ESTIMATE_KEY, make_budget_metadata_from_specs

    metadata = getattr(trace, "metadata", {}) or {}
    images = metadata.get("images")
    if images is None:
        images = []
    if not isinstance(images, list):
        raise ValueError("geometry producer requires an image list")
    if metadata.get("videos") or metadata.get("audio"):
        raise ValueError("geometry producer only supports images and text")
    prompt = metadata.get("prompt_text")
    processor_name = os.environ.get("SLIME_BRIDGE_PROCESSOR_MODEL")
    if not processor_name or not Path(processor_name).is_dir() or not isinstance(prompt, str) or not prompt:
        raise ValueError("geometry producer requires a pinned local processor and prompt_text")
    processor = adapter._load_processor(processor_name)
    validate_processor(processor)
    if processor.video_token in prompt or prompt.count(processor.image_token) != len(images):
        raise ValueError("geometry producer prompt/image slots differ or video is unsupported")
    grids = [_image_grid(item) for item in images]
    # Never modify the cached processor; concurrent full/geometry callers and
    # spec capture must keep seeing the real image processor.
    private_processor = copy.copy(processor)
    private_processor.image_processor = _GeometryImages(grids)
    # This outer lock makes cache misses single-flight: functools.lru_cache by
    # itself can construct duplicate large tokenizer copies on parallel misses.
    with _TOKENIZER_CACHE_LOCK:
        private_processor.tokenizer, tokenizer_lock = _isolated_tokenizer(processor)
    inputs = {"images": images, "videos": None} if images else None
    kwargs = adapter._processor_kwargs(inputs)
    expected = {
        **(inputs or {}),
        "text_kwargs": {"return_tensors": None, "return_mm_token_type_ids": False},
        **{k: {"return_tensors": "pt"} for k in ("audio_kwargs", "images_kwargs", "videos_kwargs")},
    }
    if kwargs != expected:
        raise ValueError("geometry producer does not support processor kwargs")
    with tokenizer_lock:
        output = private_processor(text=prompt, **kwargs)
    ids = adapter._extract_processor_input_ids(output)
    if not ids:
        raise ValueError("geometry producer returned no prompt ids")
    if not images:
        return None, None, ids
    if set(output) != {"input_ids", "attention_mask", "image_grid_thw"}:
        raise ValueError("geometry producer does not support output fields")
    patches = sum(t * h * w for t, h, w in grids)
    original = {
        "pixel_values": {"shape": [patches, 768], "dtype": "torch.float32", "bytes": patches * 768 * 4},
        "image_grid_thw": {"shape": [len(images), 3], "dtype": "torch.int64", "bytes": len(images) * 3 * 8},
    }
    target = copy.deepcopy(original)
    target["pixel_values"].update(dtype="torch.bfloat16", bytes=patches * 768 * 2)
    payload = {"prompt_text": prompt, "images": list(images)}
    # Geometry mode always binds its estimate, also when node-prefetch is off.
    payload[ESTIMATE_KEY] = make_budget_metadata_from_specs(ids, payload, target, original)
    return None, {adapter._LAZY_MULTIMODAL_KEY: payload}, ids


def image_resource_contract(images):
    """Header-only lower bounds verified BEFORE admission/pixel expansion.

    PIL source decode/conversion retains original-sized raster buffers even if
    the HF output is tiny. Account all history images, both resize stages and
    bounded PNG text decompression, independently of untrusted tensor estimates.
    """
    from PIL import Image, PngImagePlugin
    from slime_bridge.adapter import _smart_resize_geometry

    if not isinstance(images, list) or not images:
        raise ValueError("geometry resource contract requires images")
    descriptors, grids, raster = [], [], 0
    for value in images:
        encoded = value.split(",", 1)[1] if value.startswith("data:") else value
        with Image.open(BytesIO(base64.b64decode(encoded, validate=False))) as image:
            width, height = image.size
            descriptor = {"width": width, "height": height, "format": image.format, "mode": image.mode}
        rh, rw = _smart_resize_geometry(height, width, factor=32,
            min_pixels=int(os.environ.get("SGLANG_MIN_PIXELS", "100352")),
            max_pixels=int(os.environ.get("SGLANG_MAX_PIXELS", "4000000")))
        grid = _image_grid(value)
        grids.append(grid)
        final_pixels = grid[1] * grid[2] * 256
        # 32 B/pixel covers simultaneously retained PIL source/conversion,
        # resize intermediates and RGB history. HF tensor scratch is added by
        # estimate_shard separately. PNG header text has an independent cap.
        raster += 32 * (width * height + rh * rw + final_pixels)
        if descriptor["format"] == "PNG":
            # Pillow counts text characters, not encoded bytes: allow UCS4,
            # overlapping header parses, dict/string and decompression overhead.
            raster += 16 * int(PngImagePlugin.MAX_TEXT_MEMORY)
        descriptors.append(descriptor)
    patches = sum(t * h * w for t, h, w in grids)
    tensors = {
        "pixel_values": {"shape": [patches, 768], "dtype": "torch.bfloat16", "bytes": patches * 768 * 2},
        "image_grid_thw": {"shape": [len(images), 3], "dtype": "torch.int64", "bytes": len(images) * 3 * 8},
    }
    return {"schema": 1, "images": descriptors, "raster_scratch_bytes": raster,
            "tensors": tensors, "source_tensor_bytes": patches * 768 * 4 + len(images) * 3 * 8}
