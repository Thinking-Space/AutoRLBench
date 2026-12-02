"""Public runtime imports preserve links without writable host mounts."""
import io
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import threading
from unittest.mock import patch

import pytest

from autorlbench.evaluation import container_io


STAGING = "/autorlbench-inputs-" + "a" * 32


def fixture_process(tmp_path, behavior="receive"):
    """Replace Docker only with a reviewed local pipe consumer."""
    actual = subprocess.Popen
    captured = tmp_path / "archive.tar"
    calls = []

    def launch(argv, **kwargs):
        calls.append(argv)
        if behavior == "receive":
            script = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())"
        elif behavior == "reject":
            script = "import sys; sys.stdin.buffer.read(); sys.exit(2)"
        else:
            script = "import time; time.sleep(30)"
        return actual([sys.executable, "-I", "-S", "-c", script, str(captured)], **kwargs)
    return launch, captured, calls


def test_import_preserves_public_links_and_removes_host_ownership(tmp_path):
    workspace = tmp_path / "workspace"
    prepared = tmp_path / "prepared"
    workspace.mkdir(); prepared.mkdir()
    executable = workspace / "run.sh"
    executable.write_text("echo public\n")
    executable.chmod(0o6755)
    (prepared / "weights").write_bytes(b"public model bytes")
    (workspace / "models").symlink_to("/autorlbench/prepared/weights")
    (workspace / "relative").symlink_to("run.sh")
    nested = workspace / "nested"; nested.mkdir()
    (nested / "script").symlink_to("../run.sh")
    (prepared / "workspace-link").symlink_to("/workspace/run.sh")
    launch, captured, calls = fixture_process(tmp_path)
    with patch.object(container_io.subprocess, "Popen", side_effect=launch):
        container_io.import_runtime_inputs("created-container", {workspace: "/workspace", prepared: "/autorlbench/prepared"}, staging_root=STAGING)
    assert calls == [["docker", "cp", "-", "created-container:/"]]
    with tarfile.open(captured) as archive:
        members = {item.name: item for item in archive}
        prefix = STAGING[1:]
        assert all(name == prefix or name.startswith(prefix + "/") for name in members)
        assert all(item.uid == item.gid == 0 and item.uname == item.gname == "" for item in members.values())
        assert all(item.mode & 0o7000 == 0 for item in members.values())
        assert members[prefix + "/workspace/run.sh"].mode == 0o755
        link = members[prefix + "/workspace/models"]
        assert link.issym() and link.linkname == "/autorlbench/prepared/weights"
        assert members[prefix + "/workspace/nested/script"].linkname == "../run.sh"
        assert archive.extractfile(prefix + "/autorlbench/prepared/weights").read() == b"public model bytes"


@pytest.mark.parametrize("link", ["/tests/oracle", "/autorlbench/prepared/../oracle", "../secret", "nested/../../secret"])
def test_import_rejects_private_or_escaping_links(tmp_path, link):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    (workspace / "link").symlink_to(link)
    with tarfile.open(fileobj=io.BytesIO(), mode="w|") as archive:
        with pytest.raises(RuntimeError, match="escapes"):
            container_io._runtime_archive(archive, workspace, STAGING[1:] + "/workspace")


@pytest.mark.parametrize("special", ["fifo", "hardlink", "rootlink"])
def test_import_rejects_nonregular_inputs_without_reading_them(tmp_path, special):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    if special == "fifo":
        os.mkfifo(workspace / "pipe")
    elif special == "hardlink":
        (workspace / "file").write_text("public")
        os.link(workspace / "file", workspace / "copy")
    else:
        linked = tmp_path / "linked"
        linked.symlink_to(workspace, target_is_directory=True)
        workspace = linked
    with tarfile.open(fileobj=io.BytesIO(), mode="w|") as archive:
        with pytest.raises(RuntimeError):
            container_io._runtime_archive(archive, workspace, STAGING[1:] + "/workspace")


def test_import_rejects_targets_or_cancellation_before_docker(tmp_path):
    cancelled = threading.Event(); cancelled.set()
    with patch.object(container_io.subprocess, "Popen") as launch:
        for root in ("/workspace", "/autorlbench-inputs-../private", "/autorlbench-inputs-short"):
            with pytest.raises(ValueError):
                container_io.import_runtime_inputs("created", {tmp_path: "/workspace"}, staging_root=root)
        with pytest.raises(ValueError):
            container_io.import_runtime_inputs("created", {tmp_path: "/tests"}, staging_root=STAGING)
        with pytest.raises(RuntimeError, match="cancelled"):
            container_io.import_runtime_inputs("created", {tmp_path: "/workspace"}, staging_root=STAGING, cancelled=cancelled)
    launch.assert_not_called()


def test_docker_rejection_is_not_success(tmp_path):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    launch, _, _ = fixture_process(tmp_path, "reject")
    with patch.object(container_io.subprocess, "Popen", side_effect=launch):
        with pytest.raises(RuntimeError, match="rejected"):
            container_io.import_runtime_inputs("created", {workspace: "/workspace"}, staging_root=STAGING)


@pytest.mark.parametrize("cancel", [False, True])
def test_watchdog_releases_blocked_pipe_and_reaps_process(tmp_path, cancel):
    workspace = tmp_path / "workspace"; workspace.mkdir()
    (workspace / "large-file").write_bytes(b"x" * (2 << 20))
    launch, _, _ = fixture_process(tmp_path, "blocked")
    processes = []
    def capture(*args, **kwargs):
        process = launch(*args, **kwargs)
        processes.append(process)
        return process
    cancelled = threading.Event()
    timer = threading.Timer(0.2, cancelled.set) if cancel else None
    if timer:
        timer.start()
    try:
        with patch.object(container_io.subprocess, "Popen", side_effect=capture), \
             patch.object(container_io, "IMPORT_TIMEOUT_S", 30 if cancel else 0.2):
            with pytest.raises(RuntimeError, match="cancelled" if cancel else "timed out"):
                container_io.import_runtime_inputs("created", {workspace: "/workspace"}, staging_root=STAGING, cancelled=cancelled)
    finally:
        if timer:
            timer.cancel()
    assert len(processes) == 1
    assert processes[0].poll() is not None
    assert processes[0].stdin.closed
