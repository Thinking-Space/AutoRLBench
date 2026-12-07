from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_train_entrypoint():
    path = Path(__file__).resolve().parents[1] / "train.py"
    spec = importlib.util.spec_from_file_location("slime_train_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _RemoteCall:
    def __init__(self, events, name):
        self.events = events
        self.name = name

    def remote(self, policy_version):
        self.events.append((self.name, policy_version))
        return (self.name, policy_version)


class _RolloutManager:
    def __init__(self, events):
        self.prepare_policy_update = _RemoteCall(events, "prepare")
        self.finish_policy_update = _RemoteCall(events, "finish")
        self.abort_policy_update = _RemoteCall(events, "abort")
        self.get_updatable_engine_weight_versions = _VersionRemoteCall(events)


class _VersionRemoteCall:
    def __init__(self, events, versions=("8", "8")):
        self.events = events
        self.versions = list(versions)

    def remote(self):
        self.events.append(("versions", tuple(self.versions)))
        return self.versions


def test_weight_update_lifecycle_finishes_only_after_success(monkeypatch, tmp_path) -> None:
    train_entrypoint = _load_train_entrypoint()
    events = []
    debug_path = tmp_path / "light.jsonl"
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(debug_path))

    class Actor:
        def update_weights(self):
            events.append(("update", None))

    monkeypatch.setattr(train_entrypoint.ray, "get", lambda value: value)
    train_entrypoint._update_rollout_weights(
        Actor(), _RolloutManager(events), policy_version=7
    )

    assert events == [
        ("prepare", 7),
        ("update", None),
        ("versions", ("8", "8")),
        ("finish", 7),
    ]
    record = json.loads(debug_path.read_text())
    assert record["record_type"] == "policy_update"
    assert record["policy_version"] == 7
    assert record["status"] == "succeeded"
    assert record["expected_serving_weight_version"] == "8"
    assert record["observed_serving_weight_versions"] == ["8", "8"]
    assert set(record["timing_ms"]) == {
        "quiesce_and_prepare",
        "weight_update",
        "finish_and_resume",
        "total",
    }


def test_weight_update_lifecycle_aborts_without_finish_on_failure(monkeypatch, tmp_path) -> None:
    train_entrypoint = _load_train_entrypoint()
    events = []
    debug_path = tmp_path / "light.jsonl"
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(debug_path))

    class Actor:
        def update_weights(self):
            events.append(("update", None))
            raise RuntimeError("sync failed")

    monkeypatch.setattr(train_entrypoint.ray, "get", lambda value: value)
    with pytest.raises(RuntimeError, match="sync failed"):
        train_entrypoint._update_rollout_weights(
            Actor(), _RolloutManager(events), policy_version=8
        )

    assert events == [
        ("prepare", 8),
        ("update", None),
        ("abort", 8),
    ]
    record = json.loads(debug_path.read_text())
    assert record["record_type"] == "policy_update"
    assert record["policy_version"] == 8
    assert record["status"] == "failed"
    assert record["error_type"] == "RuntimeError"


def test_weight_update_version_mismatch_aborts_before_finish(monkeypatch, tmp_path) -> None:
    train_entrypoint = _load_train_entrypoint()
    events = []
    debug_path = tmp_path / "light.jsonl"
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(debug_path))

    class Actor:
        def update_weights(self):
            events.append(("update", None))

    manager = _RolloutManager(events)
    manager.get_updatable_engine_weight_versions = _VersionRemoteCall(events, ("8", "7"))
    monkeypatch.setattr(train_entrypoint.ray, "get", lambda value: value)
    with pytest.raises(RuntimeError, match="weight-version commit failed"):
        train_entrypoint._update_rollout_weights(Actor(), manager, policy_version=7)

    assert events == [
        ("prepare", 7),
        ("update", None),
        ("versions", ("8", "7")),
        ("abort", 7),
    ]


def test_weight_update_finish_failure_is_fail_closed(monkeypatch, tmp_path) -> None:
    train_entrypoint = _load_train_entrypoint()
    events = []
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(tmp_path / "light.jsonl"))

    class FailingFinish:
        def remote(self, policy_version):
            events.append(("finish", policy_version))
            raise RuntimeError("resume failed")

    class Actor:
        def update_weights(self):
            events.append(("update", None))

    manager = _RolloutManager(events)
    manager.finish_policy_update = FailingFinish()
    monkeypatch.setattr(train_entrypoint.ray, "get", lambda value: value)
    with pytest.raises(RuntimeError, match="resume failed"):
        train_entrypoint._update_rollout_weights(Actor(), manager, policy_version=7)

    assert events == [
        ("prepare", 7),
        ("update", None),
        ("versions", ("8", "8")),
        ("finish", 7),
        ("abort", 7),
    ]


def test_async_entrypoint_uses_shared_policy_update_lifecycle() -> None:
    source = (Path(__file__).resolve().parents[1] / "train_async.py").read_text()
    assert "from train import _update_rollout_weights" in source
    assert source.count("_update_rollout_weights(") == 2
    assert "actor_model.update_weights()" not in source
    assert '"record_type": "async_iteration"' in source
    assert '"rollout_wait"' in source
    assert '"update_boundary_rollout_wait"' in source
    assert "if not mixed_policy_episode:" in source


def test_mixed_policy_rollout_manager_has_control_concurrency() -> None:
    root = Path(__file__).resolve().parents[1]
    placement = (root / "slime/ray/placement_group.py").read_text()
    rollout = (root / "slime/ray/rollout.py").read_text()
    assert 'rollout_manager_options["max_concurrency"] = 2' in placement
    commit = 'self._call_policy_update_hook("commit_policy_update", policy_version)'
    resume = "engine.continue_generation.remote()"
    hook = 'self._call_policy_update_hook("finish_policy_update", policy_version)'
    assert commit in rollout
    assert resume in rollout
    assert rollout.index(commit) < rollout.index(resume)
    assert rollout.index(resume) < rollout.index(hook)


def test_live_weight_update_can_release_allocator_cache() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "slime/backends/megatron_utils/actor.py"
    ).read_text()
    update = source[source.index("    def update_weights(self) -> None:") :]
    release = 'print_memory("after update_weights cache release")'
    assert release in update
    assert update.index("self.weight_updater.update_weights()") < update.index(release)
    assert 'getattr(self.args, "empty_unused_memory_level", 0) >= 1' in update

    train_start = source.index("    def train(self, rollout_id:")
    train_end = source.index("    def train_critic", train_start)
    train = source[train_start:train_end]
    assert 'print_memory("after train cache release")' in train
    assert train.index("self.train_actor") < train.index(
        'print_memory("after train cache release")'
    )


def test_train_entrypoints_disconnect_weight_group_before_dispose() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("train.py", "train_async.py"):
        source = (root / name).read_text()
        disconnect = "actor_model.disconnect_rollout_engines()"
        dispose = "rollout_manager.dispose.remote()"
        assert disconnect in source
        assert source.rindex(disconnect) < source.rindex(dispose)


def test_external_weight_group_teardown_cannot_hang_job_exit() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "slime/backends/megatron_utils/update_weight/"
        "update_weight_from_distributed.py"
    ).read_text()
    method_start = source.index("    def disconnect_rollout_engines(self) -> None:")
    method_end = source.index("    @torch.no_grad()", method_start)
    method = source[method_start:method_end]
    external_guard = 'getattr(self.args, "rollout_external", False)'
    assert external_guard in method
    assert method.index(external_guard) < method.index(
        "disconnect_rollout_engines_from_distributed("
    )
