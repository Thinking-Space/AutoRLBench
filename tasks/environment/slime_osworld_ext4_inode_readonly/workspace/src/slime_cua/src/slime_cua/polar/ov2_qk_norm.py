"""One-round FP32 Q/K RMSNorm for the OV2 language tower only.

The installed Apex norm rounds the normalized activation before multiplying
gamma. SGLang multiplies gamma in FP32 and casts only the final output. Keep
this change separate from residual addition, RoPE, MLP and vision numerics.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


class FP32QKRMSNorm(nn.Module):
    """Reuse the original Parameter; use native autograd for the new math.

    No custom backward from Apex is reused. Parameter identity/attributes,
    requires_grad, checkpoint keys, devices and dtypes remain unchanged.
    """

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        weight = original.weight
        if not isinstance(weight, nn.Parameter) or weight.ndim != 1:
            raise ValueError("Q/K RMSNorm requires a one-dimensional Parameter")
        if weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError("Q/K RMSNorm expects a floating model weight")
        if set(original.state_dict()) != {"weight"}:
            raise ValueError("Unexpected Q/K RMSNorm state; refusing to drop it")
        if not getattr(original, "elementwise_affine", False):
            raise ValueError("OV2 Q/K RMSNorm requires affine weights")
        eps = float(original.eps)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Q/K RMSNorm epsilon must be finite and positive")
        if tuple(original.normalized_shape) != tuple(weight.shape):
            raise ValueError("Q/K RMSNorm normalized_shape does not match weight")
        self.weight = weight
        self.eps = eps
        self.normalized_shape = tuple(original.normalized_shape)
        self.elementwise_affine = True
        self.config = original.config
        self.sequence_parallel = original.sequence_parallel
        self.train(original.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1:] != self.normalized_shape:
            raise ValueError("Q/K RMSNorm input head dimension does not match weight")
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError("Q/K RMSNorm expects FP32, BF16 or FP16 activations")
        x32 = x.float()
        normalized = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def configure_ov2_qk_rmsnorm(model: Any, mode: str) -> int:
    """Configure a newly constructed model, before DDP/optimizer creation.

    Validate all target modules before replacing any. This is not a live
    model mutation API. Encoder-only stages have no language norms to change.
    """
    if mode not in ("fp32", "legacy"):
        raise ValueError(f"Unknown OV2 Q/K RMSNorm mode: {mode!r}")
    previous = getattr(model, "ov2_qk_rmsnorm_mode", None)
    if previous is not None and previous != mode:
        raise ValueError("Q/K RMSNorm mode cannot change on an existing model")
    if not hasattr(model, "language_model"):
        raise ValueError("Expected an OV2 model with an explicit language_model")
    language_model = model.language_model
    if language_model is None:
        if getattr(model, "add_decoder", True):
            raise ValueError("OV2 decoder is enabled but language_model is missing")
        model.ov2_qk_rmsnorm_mode = mode
        model.ov2_qk_rmsnorm_count = 0
        return 0
    layers = language_model.decoder.layers
    if not len(layers):
        raise ValueError("OV2 language decoder has no layers")
    replacements = []
    count = 0
    for layer in layers:
        attention = layer.self_attention
        for name in ("q_layernorm", "k_layernorm"):
            original = getattr(attention, name)
            if isinstance(original, FP32QKRMSNorm):
                if mode != "fp32":
                    raise ValueError("Cannot silently revert an installed FP32 Q/K norm")
            else:
                cls = type(original)
                if (cls.__module__, cls.__name__) != (
                    "aiak_training_llm.models.custom.common.local_norm", "FusedRMSNorm"
                ):
                    raise TypeError(f"Unexpected OV2 Q/K norm: {cls.__module__}.{cls.__name__}")
                if original.config.normalization != "RMSNorm":
                    raise ValueError("Only RMSNorm Q/K layers are supported")
                if mode == "fp32":
                    replacements.append((attention, name, FP32QKRMSNorm(original)))
            count += 1
    for attention, name, replacement in replacements:
        setattr(attention, name, replacement)
    model.ov2_qk_rmsnorm_mode = mode
    model.ov2_qk_rmsnorm_count = count
    return count
