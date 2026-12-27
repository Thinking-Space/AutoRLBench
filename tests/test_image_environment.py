"""Image metadata cannot retain a second environment in PID 1 or healthchecks."""
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autorlbench.evaluation.image_environment import image_environment, parse_image_metadata
from autorlbench.runtimes.agent_isolation import validate_image_path
from autorlbench.runtimes.base import AUTORLBENCH_ACTIVATE_BODY


IDENTITY = "sha256:" + "a" * 64
# Search order in the pinned Linux/amd64 Miles image, after its two Cargo entries.
MILES_PATH = ("/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:"
              "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin")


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
    "PATH=/root/.cargo/bin", "PATH=/root/.cargo/bin:/root/.cargo/bin",
    "PATH=/usr/bin::/root/.cargo/bin", "PATH=:/root/.cargo/bin:/usr/bin",
    "PATH=/root/.cargo/bin-tools:/usr/bin", "PATH=/opt/sglang/bin/../lib:/bin",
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


@pytest.mark.parametrize(("path", "expected"), [
    ("/root/.cargo/bin:/root/.cargo/bin:" + MILES_PATH, MILES_PATH),
    ("/root/.cargo/bin:/usr/local/cuda/bin:/usr/bin", "/usr/local/cuda/bin:/usr/bin"),
    ("/opt/sglang/bin:/root/.cargo/bin:/usr/bin:/root/.cargo/bin", "/opt/sglang/bin:/usr/bin"),
])
def test_image_and_namespace_keep_path_order_without_cargo(tmp_path, path, expected):
    image, overrides = parse_image_metadata(metadata(["PATH=" + path]))
    assert image == IDENTITY
    assert overrides["PATH"] == expected
    image_path = tmp_path / "autorlbench-image-path"
    image_path.write_text(path + "\n")
    assert validate_image_path(image_path, allow_root_local=False) == expected


def test_path_length_limit_applies_before_removing_cargo():
    with pytest.raises(ValueError, match="unsafe image PATH"):
        parse_image_metadata(metadata(["PATH=" + "/root/.cargo/bin:" * 512 + "/usr/bin"]))


def test_root_local_bin_remains_limited_to_legacy_image_metadata(tmp_path):
    image_path = tmp_path / "autorlbench-image-path"
    image_path.write_text("/root/.cargo/bin:/root/.local/bin:/usr/bin\n")
    assert validate_image_path(image_path) == "/root/.local/bin:/usr/bin"
    with pytest.raises(RuntimeError, match="unsafe image PATH metadata"):
        validate_image_path(image_path, allow_root_local=False)


def test_activation_does_not_restore_cargo_from_legacy_image_path(tmp_path):
    image_path = tmp_path / "image-path"
    image_path.write_text("/root/.cargo/bin:/opt/sglang/bin:/root/.cargo/bin:/usr/bin\n")
    hook = AUTORLBENCH_ACTIVATE_BODY.replace("/etc/autorlbench-image-path", '"$TEST_IMAGE_PATH"')
    env = {"PATH": "/usr/bin:/bin", "TEST_IMAGE_PATH": str(image_path),
           "AUTORLBENCH_STAGE": "verifier", "AUTORLBENCH_PREPARED": str(tmp_path)}
    path = subprocess.check_output(["/bin/sh", "-c", hook + '\nprintf "%s" "$PATH"'], env=env, text=True)
    assert path == "/opt/sglang/bin:/usr/bin:/bin"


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
