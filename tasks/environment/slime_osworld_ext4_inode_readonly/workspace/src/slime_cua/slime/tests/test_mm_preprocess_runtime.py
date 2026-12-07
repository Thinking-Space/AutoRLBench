from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray

from slime.ray import mm_preprocess as runtime
from slime.utils.mm_preprocess import ByteLedger, shard_key

from test_mm_preprocess import sample_shard  # noqa: F401


class Remote:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def ledger_handle(limit):
    ledger = ByteLedger(limit)
    return SimpleNamespace(
        reserve=Remote(ledger.reserve), release=Remote(ledger.release), stats=Remote(ledger.stats), value=ledger
    )


def worker(monkeypatch, spec, ledger, overflow="fallback-lazy"):
    monkeypatch.setattr(runtime.ray, "get", lambda x, **kwargs: x)
    monkeypatch.setattr(runtime.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "node"))
    monkeypatch.setattr(runtime.ray, "get_gpu_ids", lambda: [])
    cls = runtime.CpuPreprocessWorker.__ray_metadata__.modified_class
    return cls(spec, "node", ledger, overflow, 10)


def test_worker_receipt_keeps_credit_until_consumer_release(sample_shard, monkeypatch):
    shard, spec = sample_shard
    ledger = ledger_handle(10**6)
    w = worker(monkeypatch, spec, ledger)
    key = shard_key("run", 205, 0, shard)
    prepared, receipt = w.prepare(shard, key, "lease")
    assert receipt["status"] == "prepared" and receipt["reserved"]
    assert ledger.value.stats()["reserved"] == receipt["reservation_bytes"] > 0
    box = runtime.PreparedBox(prepared, receipt, key, spec["digest"], "node", ledger, "lease")
    assert runtime.wait_prepared_shards([box], 205, 10, "run") == [receipt]
    runtime.release_prepared_shards([box], 10)
    assert box.inner is None and box.ready is None
    assert ledger.value.stats()["reserved"] == 0
    runtime.release_prepared_shards([box], 10)  # idempotent


def test_full_shard_overflow_falls_back_without_partial_work(sample_shard, monkeypatch):
    shard, spec = sample_shard
    ledger = ledger_handle(1)
    w = worker(monkeypatch, spec, ledger)
    monkeypatch.setattr(runtime, "materialize_shard", lambda *_: pytest.fail("must not partially prepare"))
    output, receipt = w.prepare(shard, shard_key("run", 205, 0, shard), "lease")
    assert output is shard
    assert receipt["status"] == "lazy_fallback"
    assert receipt["reason"] == "byte_or_prefetch_budget"
    assert ledger.value.stats()["reserved"] == 0


def test_strict_overflow_and_invalid_ids_fail_not_drop(sample_shard, monkeypatch):
    shard, spec = sample_shard
    w = worker(monkeypatch, spec, ledger_handle(1), overflow="error")
    with pytest.raises(MemoryError):
        w.prepare(shard, shard_key("run", 205, 0, shard), "lease")
    ledger = ledger_handle(10**6)
    w = worker(monkeypatch, spec, ledger)
    shard["tokens"][0][0] = 999
    with pytest.raises(ValueError, match="prompt ids differ"):
        w.prepare(shard, shard_key("run", 205, 0, shard), "lease")
    assert ledger.value.stats()["reserved"] == 0


@pytest.mark.parametrize("fault", ["stale_run", "wrong_node", "bad_spec", "wrong_step", "cuda", "no_credit"])
def test_ready_gate_rejects_before_training(sample_shard, monkeypatch, fault):
    shard, spec = sample_shard
    ledger = ledger_handle(10**6)
    w = worker(monkeypatch, spec, ledger)
    key = shard_key("run", 205, 0, shard)
    prepared, receipt = w.prepare(shard, key, "lease")
    box = runtime.PreparedBox(prepared, copy.deepcopy(receipt), key, spec["digest"], "node", ledger, "lease")
    run_id, step = "run", 205
    if fault == "stale_run":
        run_id = "new-run"
    elif fault == "wrong_step":
        step = 206
    elif fault == "wrong_node":
        box.ready["node_id"] = "remote-wrong-node"
    elif fault == "bad_spec":
        box.ready["spec_digest"] = "bad"
    elif fault == "cuda":
        box.ready["cuda_initialized"] = True
    else:
        box.ready["reserved"] = False
    with pytest.raises(ValueError):
        runtime.wait_prepared_shards([box], step, 10, run_id)


def _run_driver(monkeypatch, *, mode, checkpoint_every, mixed=True, error=None, early=False):
    """Execute the actual driver control flow without Ray or GPU work."""
    import sys
    import time
    from slime.utils.mm_preprocess import enabled, validate_options

    events = []
    args = SimpleNamespace(
        colocate=False, release_train=False, check_weight_update_equal=False, use_critic=False,
        start_rollout_id=0, num_rollout=3, save_interval=checkpoint_every, update_weights_interval=1,
        rollout_global_dataset=True, polar_allow_mixed_policy_episode=mixed, eval_interval=0,
        mm_preprocess_mode=mode, mm_preprocess_max_bytes_per_node=10**6,
        mm_preprocess_early_next_batch=early, frontier_sampling_enabled=True,
        mm_preprocess_timeout=5, mm_preprocess_run_id="run",
    )
    def record(name, value=None):
        events.append((name, value))
        if name == error:
            raise RuntimeError("injected " + name)
        return value
    manager = SimpleNamespace(
        generate=Remote(lambda i: record("generate", i)),
        start_next_cpu_prepare=Remote(lambda i: record("arm_pixels", i)),
        close_early_cpu_prepare=Remote(lambda: record("close_early")),
        save=Remote(lambda i: record("save_sampler", i)),
        eval=Remote(lambda i: record("eval", i)),
        dispose=Remote(lambda: record("dispose")),
        close_cpu_preprocess=Remote(lambda: record("close_cpu")),
    )
    actor = SimpleNamespace(
        async_train=lambda i, ref: [record("train", i)] if ref == i else pytest.fail("wrong batch"),
        save_model=lambda i, **kwargs: record("save_model", i),
        disconnect_rollout_engines=lambda: record("disconnect"),
        close_cpu_preprocess=lambda: record("close_cpu"),
    )
    fake_preprocessor = SimpleNamespace(
        wait_prepared_shards=lambda refs, i, *args: record("ready", i),
        release_prepared_shards=lambda refs, timeout: record("release", refs),
    )
    monkeypatch.setitem(sys.modules, "slime.ray.mm_preprocess", fake_preprocessor)
    path = Path(__file__).resolve().parents[1] / "train_async.py"
    node = next(x for x in ast.parse(path.read_text()).body if isinstance(x, ast.FunctionDef) and x.name == "train")
    ns = {
        "time": time, "ray": SimpleNamespace(get=lambda value, **kwargs: value),
        "validate_mm_options": validate_options, "mm_prefetch_enabled": enabled,
        "configure_logger": lambda: None, "create_placement_groups": lambda args: {"rollout": None},
        "init_tracking": lambda args: None, "finish_tracking": lambda args: None,
        "create_rollout_manager": lambda *args: (manager, None),
        "create_training_models": lambda *args: (actor, None),
        "_update_rollout_weights": lambda *args, policy_version: record("update", policy_version),
        "should_run_periodic_action": lambda i, interval, *args: bool(interval and (i+1) % interval == 0),
        "append_lightweight_debug": lambda x: record("iteration", x["rollout_id"]),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), ns)
    if error:
        with pytest.raises(RuntimeError, match="injected"):
            ns["train"](args)
    else:
        ns["train"](args)
    return events


@pytest.mark.parametrize("mixed", [True, False])
def test_driver_prefetch_and_checkpoint_gates_preserved(monkeypatch, mixed):
    ev = _run_driver(monkeypatch, mode="node-prefetch", checkpoint_every=2, mixed=mixed)
    assert ev.index(("generate", 1)) < ev.index(("train", 0))
    assert ev.index(("save_sampler", 1)) < ev.index(("generate", 2))
    for i in range(3):
        assert ev.index(("ready", i)) < ev.index(("train", i)) < ev.index(("release", i))


def test_default_driver_has_no_preprocess_side_effects(monkeypatch):
    ev = _run_driver(monkeypatch, mode="actor", checkpoint_every=2)
    assert not any(x[0] in {"ready", "release", "close_cpu"} for x in ev)


@pytest.mark.parametrize("error", ["ready", "train", "save_model", "update"])
def test_driver_failure_closes_only_owned_cpu_producers(monkeypatch, error):
    ev = _run_driver(monkeypatch, mode="node-prefetch", checkpoint_every=1, error=error)
    assert ev[-1] == ("close_cpu", None)
    if error in {"ready", "train"}:
        assert not any(x[0] == "release" for x in ev)


def test_invalid_ids_rejected_even_when_budget_insufficient(sample_shard, monkeypatch):
    shard, spec = sample_shard
    w = worker(monkeypatch, spec, ledger_handle(1))
    shard['tokens'][0][0] = 999
    with pytest.raises(ValueError, match='prompt ids differ'):
        w.prepare(shard, shard_key('run', 205, 0, shard), 'lease')


def test_ready_gate_requires_dp_order(sample_shard, monkeypatch):
    shard, spec = sample_shard
    ledger = ledger_handle(10**6)
    w = worker(monkeypatch, spec, ledger)
    boxes = []
    for rank in range(2):
        key = shard_key('run', 205, rank, shard)
        lease = str(rank)
        prepared, receipt = w.prepare(shard, key, lease)
        boxes.append(runtime.PreparedBox(prepared, receipt, key, spec['digest'], 'node', ledger, lease))
    assert len(runtime.wait_prepared_shards(boxes, 205, 10, 'run')) == 2
    with pytest.raises(ValueError, match='DP ticket'):
        runtime.wait_prepared_shards(boxes[::-1], 205, 10, 'run')


@pytest.mark.parametrize('refs', [[], [runtime.Box('unexpected plain ref')]])
def test_ready_gate_cannot_be_bypassed_by_plain_refs(refs):
    with pytest.raises(ValueError, match='requires prepared DP tickets'):
        runtime.wait_prepared_shards(refs, 205, 10, 'run')


def test_early_arm_overlaps_train_but_generate_stays_after_save(monkeypatch):
    ev = _run_driver(monkeypatch, mode="node-prefetch", checkpoint_every=1, early=True)
    for i in range(2):
        assert ev.index(("arm_pixels",i+1)) < ev.index(("train",i))
        assert ev.index(("save_sampler",i)) < ev.index(("generate",i+1))
        assert ev.index(("update",i+1)) < ev.index(("generate",i+1))
    assert ("arm_pixels",3) not in ev
    assert ev[-2:] == [("close_early",None),("close_cpu",None)]


@pytest.mark.parametrize("error", ["ready", "train", "save_model", "save_sampler", "update", "arm_pixels"])
def test_early_driver_failure_still_closes_owned_preparation(monkeypatch,error):
    ev = _run_driver(monkeypatch, mode="node-prefetch", checkpoint_every=1, early=True,error=error)
    assert ev[-2:] == [("close_early",None),("close_cpu",None)]
