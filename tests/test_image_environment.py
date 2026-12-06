"""Image metadata cannot retain a second environment in PID 1 or healthchecks."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autorlbench.evaluation.image_environment import image_environment, parse_image_metadata


IDENTITY = "sha256:" + "a" * 64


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


@pytest.mark.parametrize("entry", [
    "PATH=/usr/bin:", "PATH=.:/usr/bin", "PATH=/workspace/bin:/usr/bin",
    "PATH=/usr/local/bin/../oracle", "PATH=/root/.local/bin:/usr/bin",
    "PATH=/root/.cargo/bin:/workspace/bin:/usr/bin", "PATH=/root/.cargo/bin:",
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


def test_slime_cargo_prefix_is_removed_before_using_the_original_image():
    image, overrides = parse_image_metadata(metadata([
        "PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
    ]))
    assert image == IDENTITY
    assert overrides["PATH"] == "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"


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
