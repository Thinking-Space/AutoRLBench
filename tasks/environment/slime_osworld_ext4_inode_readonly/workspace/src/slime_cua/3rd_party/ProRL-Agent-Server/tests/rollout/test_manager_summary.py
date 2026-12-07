from __future__ import annotations

import threading
import time

from polar.rollout.manager import RolloutManager, _TaskRecord


class _ExplodingResults(list):
    """Prove the summary path does not inspect/copy large trajectories."""

    def __iter__(self):
        raise AssertionError("summary touched terminal results")

    def __len__(self):
        raise AssertionError("summary measured terminal results")


def test_task_summary_does_not_touch_terminal_results() -> None:
    manager = object.__new__(RolloutManager)
    manager._lock = threading.RLock()
    manager._tasks = {
        "task-large": _TaskRecord(
            task_id="task-large",
            status="completed",
            total_sessions=8,
            completed_sessions=8,
            results=_ExplodingResults(),
        )
    }

    assert manager.get_task_summary("task-large") == {
        "task_id": "task-large",
        "status": "completed",
        "total_sessions": 8,
        "completed_sessions": 8,
    }
    assert manager.get_task_summary("missing") is None


class _Pipeline:
    def status(self):
        return {"pending_sessions": 0}


class _Scheduler:
    def stats(self):
        return {"nodes": []}


def test_status_evicts_expired_results_but_preserves_task_status() -> None:
    manager = object.__new__(RolloutManager)
    manager._lock = threading.RLock()
    manager._retain_results = True
    manager._result_retention_seconds = 60.0
    manager._result_file_retention_seconds = 0.0
    manager._evicted_results = 0
    manager._evicted_result_files = 0
    manager.pipeline = _Pipeline()
    manager.scheduler = _Scheduler()
    manager._tasks = {
        "old": _TaskRecord(
            task_id="old",
            status="completed",
            total_sessions=2,
            completed_sessions=2,
            updated_at=time.time() - 61,
            results=[object(), object()],
        ),
        "recent": _TaskRecord(
            task_id="recent",
            status="completed",
            total_sessions=1,
            completed_sessions=1,
            updated_at=time.time(),
            results=[object()],
        ),
    }

    status = manager.status()

    assert status["tasks"] == {"old": "completed", "recent": "completed"}
    assert manager._tasks["old"].results == []
    assert len(manager._tasks["recent"].results) == 1
    assert status["retention"] == {
        "enabled": True,
        "seconds": 60.0,
        "retained_results": 1,
        "evicted_results": 2,
        "file_seconds": 0.0,
        "retained_result_files": 0,
        "evicted_result_files": 0,
    }


def test_status_evicts_old_result_files_only_after_file_ttl(tmp_path) -> None:
    manager = object.__new__(RolloutManager)
    manager._lock = threading.RLock()
    manager._retain_results = True
    manager._result_retention_seconds = 60.0
    manager._result_file_retention_seconds = 3600.0
    manager._evicted_results = 0
    manager._evicted_result_files = 0
    manager.pipeline = _Pipeline()
    manager.scheduler = _Scheduler()

    old_dir = tmp_path / "task_old"
    old_dir.mkdir()
    old_file = old_dir / "ses_old.json"
    old_file.write_text("{}")
    recent_dir = tmp_path / "task_recent"
    recent_dir.mkdir()
    recent_file = recent_dir / "ses_recent.json"
    recent_file.write_text("{}")
    manager._tasks = {
        "old": _TaskRecord(
            task_id="old",
            status="completed",
            total_sessions=1,
            updated_at=time.time() - 3601,
            result_paths=[str(old_file)],
        ),
        "recent": _TaskRecord(
            task_id="recent",
            status="completed",
            total_sessions=1,
            updated_at=time.time(),
            result_paths=[str(recent_file)],
        ),
    }

    status = manager.status()

    assert not old_file.exists()
    assert not old_dir.exists()
    assert recent_file.exists()
    assert status["retention"]["retained_result_files"] == 1
    assert status["retention"]["evicted_result_files"] == 1
