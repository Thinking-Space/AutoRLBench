"""Erase image environment metadata before any container process starts.

``env -i`` in an entrypoint does not protect docker-init, image healthchecks,
or the dynamic loader which runs first. Create containers with every image
variable explicitly overridden, disable image healthchecks (or replace them
with a trusted check), and use the returned immutable image ID.
"""
from __future__ import annotations

import json
import re
import subprocess


DEFAULT_PATH = "/opt/venv/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_BIN = re.compile(r"/(?:s?bin|usr/(?:s?bin|local/(?:s?bin|cuda(?:-[0-9.]+)?/bin|nvidia/bin))|opt/(?:venv|conda|sglang)/bin)")
_LIB = re.compile(r"/(?:lib(?:64)?(?:/(?:x86_64|aarch64)-linux-gnu)?|usr/(?:lib(?:64)?(?:/(?:x86_64|aarch64)-linux-gnu)?|local/(?:lib(?:64)?|nvidia/lib(?:64)?|cuda(?:-[0-9.]+)?/(?:lib(?:64)?|compat|targets/(?:x86_64|aarch64)-linux/lib)))|opt/(?:venv|conda)/lib(?:64)?)")
_DEVICE = re.compile(r"(?:[0-9]+|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}|MIG-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})")


def _paths(value, pattern, name):
    if not value or len(value) > 8192 or any(not pattern.fullmatch(part) for part in value.split(":")):
        raise ValueError(f"unsafe image {name}")
    return value


def _devices(value, name):
    if value in {"", "none", "void", "all"} and name == "NVIDIA_VISIBLE_DEVICES":
        return value
    if value in {"", "-1"} and name == "CUDA_VISIBLE_DEVICES":
        return value
    if len(value) <= 1024 and all(_DEVICE.fullmatch(part) for part in value.split(",")):
        return value
    raise ValueError(f"unsafe image {name}")


def parse_image_metadata(stdout: str) -> tuple[str, dict[str, str]]:
    """Return immutable identity and complete image-variable overrides.

    Unknown values, including credential and task metadata, become empty. The
    only inherited values are validated system search paths and GPU selectors.
    No image secret is included in exception messages or returned data.
    """
    if not isinstance(stdout, str) or len(stdout) > 4 * 1024 * 1024:
        raise ValueError("invalid image metadata")
    try:
        records = json.loads(stdout)
    except ValueError as error:
        raise ValueError("invalid image metadata") from error
    if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("image metadata must identify exactly one image")
    record = records[0]
    identity = record.get("Id")
    if not isinstance(identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
        raise ValueError("image metadata has no immutable identity")
    config = record.get("Config")
    if not isinstance(config, dict):
        raise ValueError("image metadata has no configuration")
    entries = config.get("Env") or []
    if not isinstance(entries, list) or len(entries) > 4096:
        raise ValueError("invalid image environment")
    environment = {}
    for entry in entries:
        if not isinstance(entry, str) or "\0" in entry or "=" not in entry:
            raise ValueError("invalid image environment entry")
        key, value = entry.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) or key in environment:
            raise ValueError("invalid or duplicate image environment key")
        environment[key] = ""
        if key == "PATH":
            # The shared Miles image includes Cargo's build-time home prefix;
            # never inherit it into agent, broker or verifier containers.
            if len(value) > 8192:
                raise ValueError("unsafe image PATH")
            value = ":".join(part for part in value.split(":") if part != "/root/.cargo/bin")
            environment[key] = _paths(value, _BIN, key)
        elif key == "LD_LIBRARY_PATH" and value:
            environment[key] = _paths(value, _LIB, key)
        elif key in {"CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"}:
            environment[key] = _devices(value, key)
        elif key == "NVIDIA_DRIVER_CAPABILITIES" and value:
            if not set(value.split(",")) <= {"compute", "utility"}:
                raise ValueError("unsafe image NVIDIA_DRIVER_CAPABILITIES")
            environment[key] = value
    environment.setdefault("PATH", DEFAULT_PATH)
    # These must be empty even if a future runtime adds default startup values.
    environment.update({key: "" for key in (
        "LD_PRELOAD", "LD_AUDIT", "BASH_ENV", "ENV", "GLIBC_TUNABLES", "GCONV_PATH",
        "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE",
    )})
    return identity, environment


def image_environment(image: str) -> tuple[str, dict[str, str]]:
    """Resolve/pull an image before create, without ever running its contents."""
    if not isinstance(image, str) or not image or image.startswith("-") or "\0" in image:
        raise ValueError("invalid image reference")
    inspected = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                               text=True, timeout=60)
    if inspected.returncode:
        pulled = subprocess.run(["docker", "pull", image], capture_output=True, text=True, timeout=1800)
        if pulled.returncode:
            raise RuntimeError("cannot resolve image before isolation")
        inspected = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                                   text=True, timeout=60)
    if inspected.returncode:
        raise RuntimeError("cannot inspect image before isolation")
    return parse_image_metadata(inspected.stdout)
