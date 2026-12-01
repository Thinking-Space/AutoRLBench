"""Image metadata cannot retain a second environment in PID 1 or healthchecks."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autorlbench.evaluation.image_environment import image_environment, parse_image_metadata


IDENTITY = "sha256:" + "a" * 64
MILES_IMAGE_PATH = (
    "/root/.cargo/bin:/root/.cargo/bin:/opt/sglang/bin:/usr/local/nvidia/bin:"
    "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:"
    "/sbin:/bin:/usr/local/nvidia/bin"
)


def metadata(entries=()):
    return json.dumps([{"Id": IDENTITY, "Config": {"Env": list(entries)}}])


def test_all_image_credentials_and_metadata_are_explicitly_erased():
    image, overrides = parse_image_metadata(metadata([
        "PATH=/usr/local/bin:/usr/bin:/bin", "LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
        "OPENAI_API_KEY=private-key", "OTHER_AUTH=secret", "TASK_NAME=answer-bearing-name",
        "LD_PRELOAD=/root/steal.so", "BASH_ENV=/root/bootstrap.sh", "PYTHONPATH=/oracle",
        "NVIDIA_VISIBLE_DEVICES=all", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
    ]))
    assert image == IDENTITY
    assert overrides["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert overrides["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64:/usr/local/nvidia/lib64"
    assert overrides["NVIDIA_VISIBLE_DEVICES"] == "all"
    assert overrides["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    for key in ("OPENAI_API_KEY", "OTHER_AUTH", "TASK_NAME", "LD_PRELOAD", "BASH_ENV", "PYTHONPATH"):
        assert key in overrides and overrides[key] == ""
    assert "private-key" not in json.dumps(overrides)


def test_official_miles_image_keeps_runtime_path_without_private_build_tools():
    image, overrides = parse_image_metadata(metadata([
        "PATH=" + MILES_IMAGE_PATH, "API_KEY=private-key", "LD_PRELOAD=/root/bootstrap.so",
        "BASH_ENV=/root/bootstrap.sh",
    ]))
    assert image == IDENTITY
    assert overrides["PATH"] == ":".join(
        part for part in MILES_IMAGE_PATH.split(":") if part != "/root/.cargo/bin"
    )
    assert overrides["PATH"].startswith("/opt/sglang/bin:")
    assert overrides["API_KEY"] == overrides["LD_PRELOAD"] == overrides["BASH_ENV"] == ""


@pytest.mark.parametrize("path", [
    "/root/.cargo/bin/../payload:/usr/bin", "/root/.cargo/bin/:/usr/bin",
    "/root/.local/bin:/usr/bin", "/root/.cargo/bin:", "/root/.cargo/bin::/usr/bin",
    "/opt/sglang/bin/../private:/usr/bin", "/opt/sglang/bin/:/usr/bin",
    "/opt/sglang/private/bin:/usr/bin", "/opt/arbitrary/bin:/usr/bin",
    "/workspace/bin:/opt/sglang/bin", "/root/.cargo/bin", "",
])
def test_image_path_cleanup_does_not_accept_other_unsafe_paths(path):
    with pytest.raises(ValueError, match="unsafe image PATH"):
        parse_image_metadata(metadata(["PATH=" + path]))


def test_image_path_length_is_checked_before_private_prefix_removal():
    with pytest.raises(ValueError, match="unsafe image PATH"):
        parse_image_metadata(metadata(["PATH=" + "/root/.cargo/bin:" * 600 + "/usr/bin"]))


def test_sglang_binary_path_does_not_expand_library_path_allowlist():
    with pytest.raises(ValueError, match="unsafe image LD_LIBRARY_PATH"):
        parse_image_metadata(metadata(["PATH=/opt/sglang/bin:/usr/bin", "LD_LIBRARY_PATH=/opt/sglang/lib"]))


def test_image_without_path_keeps_the_existing_default():
    _, overrides = parse_image_metadata(metadata())
    assert overrides["PATH"] == "/opt/venv/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def test_inspected_miles_image_path_is_cleaned_before_container_creation():
    with patch("autorlbench.evaluation.image_environment.subprocess.run",
               return_value=SimpleNamespace(returncode=0, stdout=metadata(["PATH=" + MILES_IMAGE_PATH]))) as run:
        identity, overrides = image_environment("fixture:miles")
    assert identity == IDENTITY
    assert overrides["PATH"].startswith("/opt/sglang/bin:")
    assert "/root/.cargo/bin" not in overrides["PATH"].split(":")
    run.assert_called_once_with(["docker", "image", "inspect", "fixture:miles"],
                                capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("entry", [
    "PATH=/usr/bin:", "PATH=.:/usr/bin", "PATH=/workspace/bin:/usr/bin",
    "PATH=/usr/local/bin/../oracle", "PATH=/root/.local/bin:/usr/bin",
    "LD_LIBRARY_PATH=/tests", "LD_LIBRARY_PATH=/usr/lib:", "LD_LIBRARY_PATH=$ORIGIN/lib",
    "LD_LIBRARY_PATH=/usr/local/cuda/../../oracle", "CUDA_VISIBLE_DEVICES=answer",
    "NVIDIA_VISIBLE_DEVICES=private-device-name", "NVIDIA_DRIVER_CAPABILITIES=all",
    "NVIDIA_DRIVER_CAPABILITIES=compute,utility,", "BAD-NAME=x", "NO_EQUALS",
])
def test_only_fixed_system_runtime_paths_and_device_values_survive(entry):
    with pytest.raises(ValueError):
        parse_image_metadata(metadata([entry]))


@pytest.mark.parametrize("entries", [
    ["CUDA_VISIBLE_DEVICES=0,1", "NVIDIA_VISIBLE_DEVICES=none"],
    ["CUDA_VISIBLE_DEVICES=-1", "NVIDIA_VISIBLE_DEVICES=void"],
    ["NVIDIA_VISIBLE_DEVICES=GPU-12345678-1234-1234-1234-123456789abc"],
    ["PATH=/opt/venv/bin:/usr/local/cuda-13.0/bin:/usr/local/nvidia/bin:/usr/bin"],
    ["LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-13.0/compat:/opt/conda/lib"],
])
def test_supported_runtime_metadata_is_retained(entries):
    _, overrides = parse_image_metadata(metadata(entries))
    for entry in entries:
        key, value = entry.split("=", 1)
        assert overrides[key] == value


def test_ambiguous_or_unidentified_image_fails_closed():
    for value in ("[]", "{}", metadata(["PATH=/usr/bin", "PATH=/bin"]),
                  json.dumps([{"Config": {"Env": []}}]),
                  json.dumps([{"Id": "fixture:latest", "Config": {"Env": []}}])):
        with pytest.raises(ValueError):
            parse_image_metadata(value)


def test_image_metadata_is_available_before_any_container_is_created():
    with patch("autorlbench.evaluation.image_environment.subprocess.run", side_effect=[
        SimpleNamespace(returncode=1, stdout=""), SimpleNamespace(returncode=0, stdout=""),
        SimpleNamespace(returncode=0, stdout=metadata(["SECRET=never-deliver"])),
    ]) as run:
        identity, env = image_environment("fixture:latest")
    assert identity == IDENTITY and env["SECRET"] == ""
    assert [call.args[0] for call in run.call_args_list] == [
        ["docker", "image", "inspect", "fixture:latest"], ["docker", "pull", "fixture:latest"],
        ["docker", "image", "inspect", "fixture:latest"],
    ]


def test_failed_pull_never_uses_uninspected_metadata():
    with patch("autorlbench.evaluation.image_environment.subprocess.run",
               return_value=SimpleNamespace(returncode=1, stdout="", stderr="private-value")):
        with pytest.raises(RuntimeError, match="cannot resolve image") as failure:
            image_environment("fixture:latest")
    assert "private-value" not in str(failure.value)
