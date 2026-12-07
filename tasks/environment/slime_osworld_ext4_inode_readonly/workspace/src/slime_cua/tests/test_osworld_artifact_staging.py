"""Tests for gateway-side OSWorld artifact staging.

The gateway deletes each session directory immediately after pushing the result
(``polar.gateway.node`` ``_remove_session_dir_best_effort``), so
``OSWorldRuntime.stop()`` must claim the artifacts first.  These tests pin the
claim semantics and, above all, the failure isolation: staging must never be able
to fail a session.
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
from pathlib import Path

import pytest

from slime_cua.polar.osworld_runtime import OSWorldRuntime


def _runtime(session_dir: Path, **kwargs) -> OSWorldRuntime:
    runtime = object.__new__(OSWorldRuntime)
    runtime.session_id = "sk-polar-abc123"
    runtime.session_dir = session_dir
    runtime.artifacts_dir = session_dir / "artifacts"
    runtime.kwargs = dict(kwargs)
    runtime.task_config = {"id": "osworld-example-1"}
    runtime.last_agent_summary = {"steps": 4, "end_reason": "model_done"}
    runtime.last_score = 1.0
    runtime.env_obj = None
    runtime._destroyed = False
    runtime._cancel_requested = False
    runtime._cancel_event = threading.Event()
    return runtime


def _populate(artifacts: Path, steps: int = 3) -> None:
    artifacts.mkdir(parents=True, exist_ok=True)
    for i in range(steps):
        (artifacts / f"step_{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32)
        with (artifacts / "traj.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step_num": i, "screenshot_file": f"step_{i}.png"}) + "\n")
    (artifacts / "agent_summary.json").write_text("{}", encoding="utf-8")


def test_stage_moves_artifacts_and_writes_sentinel(tmp_path: Path) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_staging_root=str(staging),
        artifact_upload_task_id="batch-01-chrome-abc",
        artifact_upload_batch_id="mybatch",
    )

    runtime._stage_artifacts_for_upload()

    staged = list(staging.iterdir())
    assert len(staged) == 1
    payload = staged[0] / "payload"
    assert sorted(p.name for p in payload.iterdir()) == [
        "agent_summary.json",
        "step_0.png",
        "step_1.png",
        "step_2.png",
        "traj.jsonl",
    ]

    sentinel = json.loads((staged[0] / ".ready").read_text(encoding="utf-8"))
    assert sentinel["session_id"] == "sk-polar-abc123"
    assert sentinel["task_id"] == "batch-01-chrome-abc"
    assert sentinel["batch_id"] == "mybatch"
    assert sentinel["osworld_task_id"] == "osworld-example-1"
    assert sentinel["end_reason"] == "model_done"
    assert sentinel["score"] == 1.0
    assert sentinel["source_files"] == 5
    assert sentinel["source_bytes"] > 0

    # The gateway removes the session tree moments later, but a late writer must
    # not hit a missing directory in the meantime.
    assert runtime.artifacts_dir.is_dir()
    assert list(runtime.artifacts_dir.iterdir()) == []


def test_publish_is_atomic_and_payload_precedes_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A published directory must never be observable without payload+sentinel.

    Asserting on mtimes cannot show this: ``os.rename`` preserves the source
    mtime, so the payload always looks older than the sentinel regardless of
    write order.  Instead, intercept the publish rename and inspect what the
    directory actually contained at that instant.
    """
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    real_rename = os.rename
    observed: dict[str, object] = {}

    def _watch(src, dst):
        src_path = Path(src)
        if src_path.name.startswith(".partial-"):
            observed["payload"] = (src_path / "payload" / "step_0.png").exists()
            observed["sentinel"] = (src_path / ".ready").exists()
            observed["published_name"] = Path(dst).name
        return real_rename(src, dst)

    monkeypatch.setattr("slime_cua.polar.osworld_runtime.os.rename", _watch)

    runtime._stage_artifacts_for_upload()

    assert observed == {
        "payload": True,
        "sentinel": True,
        "published_name": "sk-polar-abc123",
    }
    published = staging / "sk-polar-abc123"
    assert (published / ".ready").is_file()
    assert not (published / ".ready.tmp").exists()
    assert not list(staging.glob(".partial-*"))


def test_interrupted_claim_leaves_only_a_partial_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash before publish must not create a directory the drain daemon
    ignores forever while it still counts against the backlog cap."""
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    real_write = Path.write_text

    def _boom(self, *args, **kwargs):
        if self.name == ".ready.tmp":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _boom)

    runtime._stage_artifacts_for_upload()

    published = [p for p in staging.iterdir() if not p.name.startswith(".partial-")]
    assert published == []
    assert len(list(staging.glob(".partial-*"))) == 1


def test_sentinel_records_the_agent_image_format(tmp_path: Path) -> None:
    """PNG-format agents must be flagged so the uploader does not re-encode the
    only surviving original into a lossy JPEG."""
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_staging_root=str(staging),
        image_output_format="PNG",
    )

    runtime._stage_artifacts_for_upload()

    sentinel = json.loads((next(staging.iterdir()) / ".ready").read_text(encoding="utf-8"))
    assert sentinel["image_output_format"] == "PNG"


def test_disabled_via_kwargs_stages_nothing(tmp_path: Path) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_enabled=False,
        artifact_upload_staging_root=str(staging),
    )

    runtime._stage_artifacts_for_upload()

    assert not staging.exists()


def test_env_kill_switch_overrides_enabled_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_enabled=True,
        artifact_upload_staging_root=str(staging),
    )
    monkeypatch.setenv("SLIME_CUA_OSWORLD_ARTIFACT_UPLOAD", "0")

    runtime._stage_artifacts_for_upload()

    assert not staging.exists()


def test_eval_runtime_session_is_skipped(tmp_path: Path) -> None:
    session_dir = tmp_path / "eval_runtime"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    runtime._stage_artifacts_for_upload()

    assert not staging.exists()


def test_empty_artifacts_dir_is_skipped(tmp_path: Path) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    (session_dir / "artifacts").mkdir(parents=True)
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    runtime._stage_artifacts_for_upload()

    assert not staging.exists()


def test_backlog_cap_drops_instead_of_filling_the_disk(tmp_path: Path) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    staging.mkdir()
    for i in range(3):
        (staging / f"already-{i}").mkdir()
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_staging_root=str(staging),
        artifact_upload_max_staged_sessions=3,
    )

    runtime._stage_artifacts_for_upload()

    assert sorted(p.name for p in staging.iterdir()) == [
        "already-0",
        "already-1",
        "already-2",
    ]
    assert (session_dir / "artifacts" / "step_0.png").exists()


def test_low_free_space_drops_instead_of_filling_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir,
        artifact_upload_staging_root=str(staging),
        artifact_upload_min_free_bytes=1 << 62,
    )

    runtime._stage_artifacts_for_upload()

    assert list(staging.iterdir()) == []


def test_staging_failure_never_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staging bug must not turn a finished evaluation into a failed session."""
    session_dir = tmp_path / "session-abc"
    _populate(session_dir / "artifacts")
    runtime = _runtime(
        session_dir, artifact_upload_staging_root=str(tmp_path / "staging")
    )
    monkeypatch.setattr(
        "slime_cua.polar.osworld_runtime.os.rename",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    runtime._stage_artifacts_for_upload()  # must not raise


def test_cross_filesystem_staging_falls_back_to_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staging root on another filesystem must degrade to a copy, not fail.

    Only the *claim* rename gets EXDEV; patching ``os.rename`` wholesale would
    also break the publish rename, leaving nothing published and making the
    assertions below pass for the wrong reason.
    """
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    real_rename = os.rename

    def _exdev_on_claim(src, dst):
        if Path(dst).name == "payload":
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(src, dst)

    monkeypatch.setattr("slime_cua.polar.osworld_runtime.os.rename", _exdev_on_claim)

    runtime._stage_artifacts_for_upload()

    published = staging / "sk-polar-abc123"
    assert (published / "payload" / "step_0.png").exists()
    assert (published / "payload" / "traj.jsonl").exists()
    assert (published / ".ready").is_file()
    assert not list(staging.glob(".partial-*"))


def test_existing_partial_claim_is_never_destroyed(tmp_path: Path) -> None:
    """A leftover .partial- dir may hold a recoverable claim; a new claim for the
    same session must sidestep it rather than delete it."""
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    staging.mkdir()
    stale = staging / ".partial-sk-polar-abc123"
    (stale / "payload").mkdir(parents=True)
    (stale / "payload" / "step_0.png").write_bytes(b"precious")
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    runtime._stage_artifacts_for_upload()

    assert (stale / "payload" / "step_0.png").read_bytes() == b"precious"
    assert (staging / "sk-polar-abc123" / ".ready").is_file()


def test_stop_stages_artifacts(tmp_path: Path) -> None:
    session_dir = tmp_path / "session-abc"
    staging = tmp_path / "staging"
    _populate(session_dir / "artifacts")
    runtime = _runtime(session_dir, artifact_upload_staging_root=str(staging))

    asyncio.run(runtime.stop())

    assert runtime._destroyed is True
    assert len(list(staging.iterdir())) == 1
    assert (next(staging.iterdir()) / ".ready").is_file()
