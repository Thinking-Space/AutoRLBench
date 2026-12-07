"""Control-plane manifest and lossless/atomic artifact publication contracts."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from polar.rollout.manager import RolloutManager, _TaskRecord
from polar.rollout.pipeline import Pipeline
from polar.rollout.models import SessionResult, SessionTiming
from polar.trajectory.models import Trajectory
from polar.rollout import server


def result():
    return SessionResult(task_id="task-v2", session_id="ses-a", status="ERROR",
                         error="outer-error", trajectory=Trajectory(status="ERROR", error="inner-error"),
                         timing=SessionTiming(run_ms=4.0))


def manager():
    m = object.__new__(RolloutManager)
    m._lock = threading.RLock()
    class Poison(list):
        def __iter__(self): raise AssertionError("heavy payload touched")
        def __len__(self): raise AssertionError("heavy payload touched")
    m._tasks = {"task-v2": _TaskRecord("task-v2", "running", 3,
        session_order=["ses-a", "ses-b", "ses-c"], persisted_sessions={"ses-c", "ses-a"},
        session_states={"ses-c":"TIMEOUT", "ses-a":"ERROR", "ses-b":"RUNNING"}, results=Poison())}
    return m


def test_manifest_original_order_ready_and_no_heavy_payload():
    m = manager()
    value = m.get_episode_manifest("task-v2")
    assert value["completed_sessions"] == 2
    assert value["sessions"] == [
        {"index":0,"session_id":"ses-a","ready":True,"status":"ERROR"},
        {"index":1,"session_id":"ses-b","ready":False,"status":"RUNNING"},
        {"index":2,"session_id":"ses-c","ready":True,"status":"TIMEOUT"},
    ]
    assert m.get_episode_manifest("missing") is None
    assert len(json.dumps(value)) < 1024


def test_expired_manifest_never_republishes_ready_files():
    m=manager();m._tasks["task-v2"].result_files_expired=True
    with pytest.raises(FileNotFoundError,match="retention"):
        m.get_episode_manifest("task-v2")


def test_v2_persist_is_full_lossless_and_atomic(tmp_path,monkeypatch):
    monkeypatch.setenv("POLAR_ROLLOUT_EPISODE_TRANSPORT","1")
    p=Pipeline(callback_url="http://control",save_dir=str(tmp_path),scheduler=None)
    r=result();import polar.rollout.pipeline as module
    original=module.os.replace;seen=[]
    def replace(src,dst):
        assert not dst.exists()
        assert json.loads(src.read_text())==r.model_dump(mode="json")
        seen.append(True);original(src,dst)
    monkeypatch.setattr(module.os,"replace",replace)
    p._persist_result(r)
    assert seen==[True]
    assert json.loads(p._result_path(r.task_id,r.session_id).read_text())==r.model_dump(mode="json")
    assert not list(tmp_path.rglob('*.tmp'))


def test_default_persist_retains_legacy_storage_contract(tmp_path,monkeypatch):
    monkeypatch.delenv("POLAR_ROLLOUT_EPISODE_TRANSPORT",raising=False)
    p=Pipeline(callback_url="http://control",save_dir=str(tmp_path),scheduler=None);r=result();p._persist_result(r)
    saved=json.loads(p._result_path(r.task_id,r.session_id).read_text())
    assert saved==p._storage_payload(r)
    assert "status" not in saved["trajectory"] and "error" not in saved["trajectory"]


def test_failed_persist_no_partial_artifact(tmp_path,monkeypatch):
    monkeypatch.setenv("POLAR_ROLLOUT_EPISODE_TRANSPORT","1")
    p=Pipeline(callback_url="http://control",save_dir=str(tmp_path),scheduler=None)
    def failure(*a,**k):raise OSError("disk full")
    monkeypatch.setattr("polar.rollout.pipeline.json.dump",failure)
    with pytest.raises(OSError,match="disk full"):p._persist_result(result())
    assert not list(tmp_path.rglob('*.json')) and not list(tmp_path.rglob('*.tmp'))


def test_manifest_route_opt_in_and_bulk_route_isolation(monkeypatch):
    m=manager();state=SimpleNamespace(manager=m,pipeline=SimpleNamespace(save_dir="/saved"))
    monkeypatch.setattr(server,"get_state",lambda:state)
    monkeypatch.delenv("POLAR_ROLLOUT_EPISODE_TRANSPORT",raising=False)
    with pytest.raises(HTTPException) as e:asyncio.run(server.get_task_episodes("task-v2"))
    assert e.value.status_code==404
    monkeypatch.setenv("POLAR_ROLLOUT_EPISODE_TRANSPORT","1")
    assert asyncio.run(server.get_task_episodes("task-v2"))["completed_sessions"]==2
    with pytest.raises(HTTPException) as e:asyncio.run(server.get_task("task-v2"))
    assert e.value.status_code==409  # never accidentally serialize Poison
    m._tasks["task-v2"].result_files_expired=True
    with pytest.raises(HTTPException) as e:asyncio.run(server.get_task_episodes("task-v2"))
    assert e.value.status_code==410
    state.pipeline.save_dir=None
    with pytest.raises(HTTPException) as e:asyncio.run(server.get_task_episodes("task-v2"))
    assert e.value.status_code==503


def test_default_file_mode_preserved(tmp_path,monkeypatch):
    import os,stat
    monkeypatch.delenv("POLAR_ROLLOUT_EPISODE_TRANSPORT",raising=False)
    p=Pipeline(callback_url="http://control",save_dir=str(tmp_path),scheduler=None)
    r=result();path=p._result_path(r.task_id,r.session_id);path.parent.mkdir()
    path.write_text('{}');path.chmod(0o640);p._persist_result(r)
    assert stat.S_IMODE(path.stat().st_mode)==0o640


def test_v2_stop_retains_live_singleton(monkeypatch):
    import slime_bridge.rollout as module
    worker=module.AsyncPolarRolloutWorker.__new__(module.AsyncPolarRolloutWorker)
    worker._running=True;worker.config=SimpleNamespace(result_transport="episode-v2")
    worker._thread=SimpleNamespace(is_alive=lambda:True,join=lambda timeout:None)
    monkeypatch.setattr(module,"_global_async_worker",worker)
    with pytest.raises(RuntimeError,match="still draining"):module.stop_global_worker()
    assert module._global_async_worker is worker
