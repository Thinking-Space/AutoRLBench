import importlib.util
import subprocess
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts/polar/watch_and_replicate_local_checkpoints.py"
    spec = importlib.util.spec_from_file_location("checkpoint_replication_watcher", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_remote_tracker_read_does_not_use_ssh_unsafe_bash_lc(monkeypatch, tmp_path):
    module = _load_module()
    captured = []

    def fake_command(host, master, argv, *, timeout):
        captured.append((host, master, argv, timeout))
        return subprocess.CompletedProcess(argv, 0, stdout="4\n", stderr="")

    monkeypatch.setattr(module, "command", fake_command)
    source = tmp_path / "checkpoints-partial"
    assert module.tracker_on("worker-1", "master-0", source) == 4
    assert captured == [
        (
            "worker-1",
            "master-0",
            ["cat", str(source / "latest_checkpointed_iteration.txt")],
            30,
        )
    ]


def test_missing_remote_tracker_returns_none(monkeypatch, tmp_path):
    module = _load_module()
    monkeypatch.setattr(
        module,
        "command",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, stdout="", stderr="missing"),
    )
    assert module.tracker_on("worker-1", "master-0", tmp_path) is None
