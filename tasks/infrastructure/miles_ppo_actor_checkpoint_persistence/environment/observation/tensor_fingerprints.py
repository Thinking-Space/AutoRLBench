"""Content fingerprints and native names for dense model parameters."""

import hashlib
import re

import torch


def fingerprint(tensor: torch.Tensor) -> dict:
    value = tensor.detach().to(device="cpu").contiguous()
    raw = value.reshape(-1).view(torch.uint8).numpy()
    finite = all(
        bool(torch.isfinite(chunk).all().item())
        for chunk in value.reshape(-1).split(4 * 1024 * 1024)
    )
    return {
        "sha256": hashlib.sha256(memoryview(raw)).hexdigest(),
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "numel": value.numel(),
        "finite": finite,
    }


def native_location(name: str, *, tied_embeddings: bool) -> tuple[str, int | None]:
    prefix = "module.module."
    if not name.startswith(prefix):
        raise ValueError(f"Unsupported global parameter name: {name}")
    name = name.removeprefix(prefix)
    if name == "output_layer.weight" and tied_embeddings:
        return "embedding.word_embeddings.weight", None
    match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
    if match:
        return f"decoder.layers.{match[2]}", int(match[1])
    if name in {
        "embedding.word_embeddings.weight",
        "output_layer.weight",
        "output_layer.bias",
        "decoder.final_layernorm.weight",
    }:
        return name, None
    raise ValueError(f"Unsupported global parameter name: {name}")
