"""Byte-exact weight-content attestations, independent of version labels."""

import hashlib
import json

import torch


def tensor_fingerprint(name: str, tensor: torch.Tensor) -> dict:
    value = tensor.detach().contiguous().cpu()
    return {
        "name": name,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
    }


def manifest_digest(manifest: list[dict]) -> str:
    payload = json.dumps(sorted(manifest, key=lambda x: x["name"]), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_manifests(expected: list[dict], actual: list[dict]) -> str:
    if not expected or not isinstance(actual, list):
        raise ValueError("Weight content verification requires nonempty manifests")
    expected_names = [x["name"] for x in expected]
    actual_names = [x["name"] for x in actual]
    if len(set(expected_names)) != len(expected_names) or len(set(actual_names)) != len(actual_names):
        raise ValueError("Duplicate parameter in weight content manifest")
    a, b = {x["name"]: x for x in expected}, {x["name"]: x for x in actual}
    mismatch = [name for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)]
    if mismatch:
        raise ValueError(f"Weight content mismatch: {len(mismatch)} parameter(s), first={mismatch[:8]}")
    return manifest_digest(expected)
