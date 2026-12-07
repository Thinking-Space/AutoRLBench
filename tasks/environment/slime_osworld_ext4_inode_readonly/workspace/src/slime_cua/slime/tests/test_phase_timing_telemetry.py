"""Additive handoff/early/worker phase timing records (new record types only; never raise).

CPU-only; Ray is mocked and never started.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from mm_speedup_helpers import (  # noqa: F401  (fixtures)
    CountingLedger, make_manager, make_samples, make_worker, mm_env, prohibit_ray_start,
)
from slime.observability import phase_timing
from slime.ray import mm_preprocess as runtime
from slime.utils.early_mm import pixel_batch
from slime.utils.mm_preprocess import shard_key


@pytest.fixture(autouse=True)
def _no_ray(prohibit_ray_start):
    yield


ROLLOUT_HANDOFF_KEYS = {"record_type", "component", "rollout_id", "sample_count", "debug_rollout_only",
                        "timing_ms", "metrics"}
ROLLOUT_HANDOFF_TIMING = {"rollout_generate_and_bridge", "sample_to_train", "schedule_tensorize_ray_put"}


def _records(records, kind):
    return [r for r in records if r.get("record_type") == kind]


def test_handoff_phase_timing_on_miss_path_and_existing_record_unchanged(mm_env, monkeypatch):
    records = []
    manager, ledger = make_manager(monkeypatch, mm_env, make_samples(4), records=records)
    refs = manager.generate(2)
    runtime.release_prepared_shards(refs, 1)
    (handoff,) = _records(records, "rollout_handoff")
    assert set(handoff) == ROLLOUT_HANDOFF_KEYS and set(handoff["timing_ms"]) == ROLLOUT_HANDOFF_TIMING
    (timing,) = _records(records, "handoff_phase_timing")
    assert timing["path"] == "no_early" and timing["identity_check"] is None and timing["sample_count"] == 4
    assert {"get_rollout_data", "group_records", "log_rollout_data", "sample_to_train", "build_dp_schedule",
            "rank_slice", "tensorize", "ray_put", "cpu_submit", "schedule_tensorize_ray_put", "total"} <= set(timing["timing_ms"])
    assert "identity_check" not in timing["timing_ms"] and "bind_pixels" not in timing["timing_ms"]
    assert all(v >= 0 for v in timing["timing_ms"].values())
    assert timing["timing_ms"]["total"] >= timing["timing_ms"]["schedule_tensorize_ray_put"]


@pytest.mark.parametrize("mode", ["digest", "exact"])
def test_handoff_and_early_phase_timing_on_taken_path(mm_env, monkeypatch, mode):
    from slime.utils.early_mm import identity_check_mode
    records = []
    samples = make_samples(4)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, identity_check=mode, records=records)
    manager._early_snapshot_ms = (2, 12.5)
    with identity_check_mode(mode):
        prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    (early,) = _records(records, "early_pixel_phase_timing")
    assert early["identity_check"] == mode and early["tickets"] == 2 and early["timing_ms"]["snapshot_build"] == 12.5
    assert {"plan", "plan_digest", "submit", "submit_key", "submit_ray_put", "total"} <= set(early["timing_ms"])
    manager._early_pixels = NS(take=lambda i: prepared)
    refs = manager.generate(2)
    runtime.release_prepared_shards(refs, 1)
    (timing,) = _records(records, "handoff_phase_timing")
    assert timing["path"] == "early_taken" and timing["identity_check"] == mode
    assert {"take_join", "identity_check", "plan_check", "bind_pixels", "bind_identity_check"} <= set(timing["timing_ms"])
    assert timing["timing_ms"]["bind_pixels"] >= timing["timing_ms"]["bind_identity_check"]


def test_phase_telemetry_failure_never_reaches_training_path(mm_env, monkeypatch):
    records = []
    manager, ledger = make_manager(monkeypatch, mm_env, make_samples(4), records=records)
    monkeypatch.setattr(phase_timing.PhaseTimer, "timing_ms", lambda self, *a: 1 / 0)
    refs = manager.generate(2)
    assert len(refs) == 2 and _records(records, "rollout_handoff") and not _records(records, "handoff_phase_timing")
    runtime.release_prepared_shards(refs, 1)
    assert ledger.value.stats()["reserved"] == 0


def test_spans_are_noops_without_timer_and_never_swallow_errors():
    with phase_timing.span("x"):
        pass
    phase_timing.add("x", 1.0)
    timer = phase_timing.PhaseTimer()
    with pytest.raises(KeyError):
        with timer.activate():
            with phase_timing.span("inner"):
                raise KeyError("boom")
    assert phase_timing.active() is None and timer.ms["inner"] >= 0
    timer.add("bad", "not-a-number")  # ignored, never raises
    assert "bad" not in timer.ms


CPU_READY_KEYS = {"record_type", "component", "status", "reason", "key", "node_id", "spec_digest", "lease",
                  "reserved", "reservation_bytes", "output_bytes", "raw_image_bytes", "scratch_bytes",
                  "prepare_wall_seconds", "cuda_initialized"}


def test_worker_phase_timing_is_a_new_record_and_ready_record_unchanged(mm_env, monkeypatch):
    records = []
    monkeypatch.setattr(runtime, "append_lightweight_debug", records.append)
    ledger = CountingLedger(10**9)
    w = make_worker(monkeypatch, mm_env, ledger)
    samples = make_samples(2)
    batch = pixel_batch(samples)
    shard = {"partition": [0, 1], **{k: batch.data[k] for k in ("tokens", "response_lengths",
                                                                  "multimodal_train_inputs")}}
    shard["_pixel_contract"] = {"nonce": "n", "manifest": batch.manifest, "plan": "p"}
    w.prepare(shard, shard_key("run", 2, 0, shard), "lease")
    (ready,) = _records(records, "cpu_preprocess_ready")
    assert set(ready) == CPU_READY_KEYS
    (timing,) = _records(records, "cpu_preprocess_phase_timing")
    assert timing["status"] == "prepared" and timing["early"] and timing["identity_check"] == "digest"
    assert set(timing["timing_ms"]) == {"key_check", "estimate_verify", "reserve", "materialize", "package", "total"}


def test_worker_phase_timing_failure_is_swallowed(mm_env, monkeypatch):
    def sink(record):
        if record["record_type"] == "cpu_preprocess_phase_timing":
            raise OSError("disk full")
    monkeypatch.setattr(runtime, "append_lightweight_debug", sink)
    w = make_worker(monkeypatch, mm_env, CountingLedger(10**9))
    batch = pixel_batch(make_samples(1))
    shard = {"partition": [0], **{k: batch.data[k] for k in ("tokens", "response_lengths", "multimodal_train_inputs")}}
    _, receipt = w.prepare(shard, shard_key("run", 2, 0, shard), "lease")
    assert receipt["status"] == "prepared"


