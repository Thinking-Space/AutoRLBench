"""--mm-preprocess-chunks-per-rank K: contiguous node-local sub-shards merged back bit-for-bit.

CPU-only; Ray is mocked (identity ray.get, deepcopy ray.put) and never started.
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from mm_speedup_helpers import (  # noqa: F401  (fixtures)
    CountingLedger, assert_bitwise_equal, lazy_payload, make_manager, make_samples, make_worker, mm_env,
    prohibit_ray_start,
)
from slime.ray import mm_preprocess as runtime
from slime.utils.early_mm import identity_check_mode, pixel_batch
from slime.utils.mm_preprocess import LAZY_KEY, chunk_bounds, chunk_weights, shard_key, validate_options


@pytest.fixture(autouse=True)
def _no_ray(prohibit_ray_start):
    yield


# ---------------------------------------------------------------- pure split

@pytest.mark.parametrize("seed", range(40))
def test_chunk_bounds_tile_in_order_with_nonempty_chunks(seed):
    rng = random.Random(seed)
    n, k = rng.randrange(0, 30), rng.randrange(1, 12)
    weights = [rng.choice([0, 1, 5, 10**6, rng.randrange(1, 10**9)]) for _ in range(n)]
    bounds = chunk_bounds(weights, k)
    assert bounds[0][0] == 0 and bounds[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert len(bounds) == max(1, min(k, n))
    assert all(end > start for start, end in bounds) or n == 0
    assert chunk_bounds(weights, k) == bounds  # deterministic


def test_chunk_bounds_edge_cases():
    assert chunk_bounds([], 4) == [(0, 0)]
    assert chunk_bounds([7], 4) == [(0, 1)]
    assert chunk_bounds([1, 1, 1], 1) == [(0, 3)]
    assert chunk_bounds([1, 1, 1], 8) == [(0, 1), (1, 2), (2, 3)]
    assert chunk_bounds([10, 1, 1, 1], 2) == [(0, 1), (1, 4)]  # weight-balanced, not count-balanced
    assert chunk_bounds([0, 0, 5, 5], 2) == [(0, 3), (3, 4)]
    assert chunk_bounds([0, 0, 0], 2) == [(0, 1), (1, 3)]  # all-zero weights: equal counts
    assert chunk_bounds([1.5, 2], 2) == [(0, 1), (1, 2)]  # invalid weights: equal counts


def test_chunk_weights_use_producer_output_bytes(mm_env):
    shard = {"tokens": [[1]] * 3, "multimodal_train_inputs": [lazy_payload(0, 1), None, lazy_payload(1, 3)]}
    w = chunk_weights(shard)
    assert w[1] == 0 and w[2] == 3 * w[0] > 0
    del shard["multimodal_train_inputs"][0][LAZY_KEY]["cpu_preprocess_v1"]
    assert chunk_weights(shard) == [1, 1, 1]
    assert chunk_weights({"tokens": [[1], [2]]}) == [1, 1]


# ---------------------------------------------------------------- parity

def _consume(refs, dp_size):
    from slime.utils.data import process_rollout_data
    runtime.wait_prepared_shards(refs, 2, 1, "run")
    return [process_rollout_data(refs, r, dp_size) for r in range(dp_size)]


def _run_miss(monkeypatch, spec, samples, chunks, **kw):
    manager, ledger = make_manager(monkeypatch, spec, samples, chunks=chunks, **kw)
    refs = manager.generate(2)
    data = _consume(refs, 2)
    runtime.release_prepared_shards(refs, 1)
    assert ledger.value.stats()["reserved"] == 0
    return data, refs, ledger


def _run_early(monkeypatch, spec, samples, chunks, mode="digest", **kw):
    manager, ledger = make_manager(monkeypatch, spec, samples, chunks=chunks, identity_check=mode, **kw)
    with identity_check_mode(mode):
        batch = pixel_batch(samples)
    prepared = manager._prepare_pixel_batch(2, batch)
    manager._early_pixels = NS(take=lambda i: prepared)
    refs = manager.generate(2)
    data = _consume(refs, 2)
    runtime.release_prepared_shards(refs, 1)
    assert ledger.value.stats()["reserved"] == 0
    return data, refs, ledger, prepared


@pytest.mark.parametrize("chunks", [2, 3, 4, 8])
def test_miss_path_chunks_are_bitwise_equal_to_unchunked(mm_env, monkeypatch, chunks):
    samples = make_samples(10)  # 5 samples per rank; 8 > samples-in-rank
    expected, base_refs, _ = _run_miss(monkeypatch, mm_env, samples, 1)
    actual, refs, ledger = _run_miss(monkeypatch, mm_env, samples, chunks)
    assert all(isinstance(x, runtime.PreparedBox) and not isinstance(x, runtime.ChunkedPixelBox) for x in base_refs)
    assert all(isinstance(x, runtime.ChunkedPixelBox) and len(x.chunks) == min(chunks, 5) for x in refs)
    assert_bitwise_equal(actual, expected)  # includes dict key order
    leases = [c.lease for box in refs for c in box.chunks]
    assert len(set(leases)) == len(leases) == sorted(ledger.successful_releases()).__len__()
    assert sorted(ledger.successful_releases()) == sorted(leases)  # each chunk lease refunded exactly once


@pytest.mark.parametrize("mode", ["digest", "exact"])
@pytest.mark.parametrize("chunks", [2, 3, 4, 8])
def test_early_path_chunks_are_bitwise_equal_to_unchunked(mm_env, monkeypatch, chunks, mode):
    samples = make_samples(10)
    expected, *_ = _run_early(monkeypatch, mm_env, samples, 1, mode)
    actual, refs, ledger, prepared = _run_early(monkeypatch, mm_env, samples, chunks, mode)
    assert all(isinstance(x, runtime.ChunkedPixelBox) for x in refs)
    assert len(prepared["tickets"]) == sum(len(r) for r in prepared["rank_tickets"]) == 2 * min(chunks, 5)
    assert_bitwise_equal(actual, expected)
    assert sorted(ledger.successful_releases()) == sorted(t.lease for t in prepared["tickets"])
    miss, *_ = _run_miss(monkeypatch, mm_env, samples, chunks)
    assert_bitwise_equal(actual, miss, key_order=False)  # early and miss paths agree too


def test_text_only_batch_chunked(mm_env, monkeypatch):
    samples = make_samples(6, text=True)
    for runner in (_run_miss, _run_early):
        expected = runner(monkeypatch, mm_env, samples, 1)[0]
        actual = runner(monkeypatch, mm_env, samples, 3)[0]
        assert_bitwise_equal(actual, expected)
        assert all("multimodal_train_inputs" not in rank for rank in actual)


def _rank_data(samples):
    """A tensorized miss-path rank shard, exactly as _split_train_data_by_dp builds it."""
    from slime.observability.rollout_data_utils import tensorize_rollout_data_for_training
    data = {"partition": list(range(len(samples))), "tokens": [list(s.tokens) for s in samples],
            "multimodal_train_inputs": [copy.deepcopy(s.multimodal_train_inputs) for s in samples],
            "response_lengths": [s.response_length for s in samples], "rewards": [0.5] * len(samples),
            "loss_masks": [list(s.loss_mask) for s in samples], "raw_reward": [1.0] * len(samples),
            "total_lengths": [len(s.tokens) for s in samples], "micro_batch_indices": [[i] for i in range(len(samples))]}
    tensorize_rollout_data_for_training(data)
    return data


@pytest.mark.parametrize("n,chunks", [(7, 2), (7, 3), (7, 4), (3, 4), (1, 3), (0, 1), (0, 3)])
def test_direct_submit_chunks_uneven_and_empty_ranks(mm_env, monkeypatch, n, chunks):
    from slime.utils.data import process_rollout_data
    samples = make_samples(n)
    outputs = []
    for k in (1, chunks):
        manager, ledger = make_manager(monkeypatch, mm_env, samples or make_samples(1), dp_size=1, chunks=k)
        data = _rank_data(samples)
        if k == 1:
            box = manager._cpu_preprocessor.submit(2, 0, data, copy.deepcopy(data))
        else:
            box = manager._cpu_preprocessor.submit_chunks(2, 0, data, k)
            assert len(box.chunks) == max(1, min(k, n))
        runtime.wait_prepared_shards([box], 2, 1, "run")
        outputs.append(process_rollout_data([box], 0, 1))
        runtime.release_prepared_shards([box], 1)
        assert ledger.value.stats()["reserved"] == 0
    assert_bitwise_equal(outputs[1], outputs[0])
    assert len(outputs[0]["multimodal_train_inputs"]) == n


def test_mixed_prepared_and_fallback_chunks_materialize_identically(mm_env, monkeypatch):
    """Byte-budget fallback is per chunk; the actor's lazy materializer makes the result identical."""
    from slime_bridge.adapter import materialize_lazy_multimodal_train_inputs
    samples = make_samples(10)
    expected, *_ = _run_miss(monkeypatch, mm_env, samples, 1)
    _, _, probe = _run_miss(monkeypatch, mm_env, samples, 3)
    amounts = [amount for _, ok, amount in probe.reserve_amounts if ok]
    limit = sum(amounts[: len(amounts) // 2])  # first half of the chunks fit, the rest fall back
    actual, refs, ledger = _run_miss(monkeypatch, mm_env, samples, 3, ledger_limit=limit)
    lazy = [isinstance(v, dict) and LAZY_KEY in v for rank in actual for v in rank["multimodal_train_inputs"]]
    assert any(lazy) and not all(lazy), "fixture must mix prepared and fallback chunks"
    for rank in actual:
        rank["multimodal_train_inputs"] = [
            materialize_lazy_multimodal_train_inputs(v, expected_tokens=t, response_length=int(n))
            for v, t, n in zip(rank["multimodal_train_inputs"], rank["tokens"], rank["response_lengths"])]
    assert_bitwise_equal(actual, expected)


# ---------------------------------------------------------------- error / cancel paths

def test_early_partial_submission_failure_releases_every_chunk_once(mm_env, monkeypatch):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=3)
    submit, calls = manager._cpu_preprocessor.submit_pixels, []
    def flaky(rid, rank, shard, contract):
        calls.append((rank, shard["_pixel_chunk"]["index"]))
        if (rank, shard["_pixel_chunk"]["index"]) == (1, 1):
            raise RuntimeError("chunk submit failed")
        return submit(rid, rank, shard, contract)
    manager._cpu_preprocessor.submit_pixels = flaky
    with pytest.raises(RuntimeError, match="chunk submit failed"):
        manager._prepare_pixel_batch(2, pixel_batch(samples))
    assert calls == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    assert ledger.value.stats()["reserved"] == 0
    reserved = [lease for lease, ok in ledger.reserves if ok]
    assert len(reserved) == 4 and sorted(ledger.successful_releases()) == sorted(reserved)


@pytest.mark.parametrize("mode", ["digest", "exact"])
def test_early_partial_bind_failure_drains_all_chunks_without_pinned_alias(mm_env, monkeypatch, mode):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=3, identity_check=mode)
    with identity_check_mode(mode):
        prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    manager._early_pixels = NS(take=lambda i: prepared)
    original = runtime.bind_pixel_chunks
    def fail_second(tickets, data):
        if tickets[0].key["dp_rank"] == 1:
            raise RuntimeError("second bind failed")
        return original(tickets, data)
    monkeypatch.setattr(runtime, "bind_pixel_chunks", fail_second)
    pinned = []
    real_release = ledger.release.fn
    def observe(lease):
        tb = sys.exc_info()[2]
        while tb is not None:
            for box in tb.tb_frame.f_locals.get("rollout_data_refs", []):
                for chunk in getattr(box, "chunks", []):
                    if chunk.lease == lease and chunk.inner is not None:
                        pinned.append(lease)
            tb = tb.tb_next
        return real_release(lease)
    ledger.release.fn = observe
    with pytest.raises(RuntimeError, match="second bind failed"):
        manager.generate(2)
    assert not pinned and ledger.value.stats()["reserved"] == 0
    assert all(t.released for t in prepared["tickets"])
    assert sorted(ledger.successful_releases()) == sorted(t.lease for t in prepared["tickets"])


def test_early_rejected_batch_and_slot_close_drain_chunks(mm_env, monkeypatch):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=4)
    prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    manager._early_pixels = NS(take=lambda i: prepared)
    def reject(**kwargs):
        raise RuntimeError("format gate")
    manager._get_rollout_data = reject
    with pytest.raises(RuntimeError, match="format gate"):
        manager.generate(2)
    assert ledger.value.stats()["reserved"] == 0 and all(t.released for t in prepared["tickets"])
    prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    before = len(ledger.successful_releases())
    manager._discard_pixel_batch(prepared)  # what NextPixelSlot.close() does with an untaken result
    manager._discard_pixel_batch(prepared)  # idempotent: no second refund
    assert len(ledger.successful_releases()) - before == len(prepared["tickets"]) == 8
    assert ledger.value.stats()["reserved"] == 0


def test_chunk_worker_failure_refunds_only_its_own_lease(mm_env, monkeypatch):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=2)
    materialize = runtime.materialize_shard
    def fail_one(shard, spec):
        if shard.get("_pixel_chunk", {}).get("index") == 1 and shard["partition"][0] >= 5:
            raise RuntimeError("worker crashed")
        return materialize(shard, spec)
    monkeypatch.setattr(runtime, "materialize_shard", fail_one)
    with pytest.raises(RuntimeError, match="worker crashed"):
        manager._prepare_pixel_batch(2, pixel_batch(samples))
    assert ledger.value.stats()["reserved"] == 0
    assert sorted(ledger.successful_releases()) == sorted(lease for lease, ok in ledger.reserves if ok)


def test_release_is_idempotent_per_chunk(mm_env, monkeypatch):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=3)
    refs = manager.generate(2)
    _consume(refs, 2)
    runtime.release_prepared_shards(refs, 1)
    first = sorted(ledger.successful_releases())
    runtime.release_prepared_shards(refs, 1)
    assert sorted(ledger.successful_releases()) == first and len(first) == 6
    assert all(c.inner is None and c.ready is None for box in refs for c in box.chunks)


def _miss_refs(monkeypatch, spec, chunks=3):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, spec, samples, chunks=chunks)
    return manager.generate(2), ledger


@pytest.mark.parametrize("fault", ["receipt_key", "receipt_lease", "receipt_node", "order", "missing", "mixed",
                                   "wrong_step", "cuda"])
def test_wait_rejects_bad_chunk_sets(mm_env, monkeypatch, fault):
    refs, _ = _miss_refs(monkeypatch, mm_env)
    box = refs[0]
    if fault == "receipt_key":
        box.chunks[1].ready = dict(box.chunks[1].ready, key={**box.chunks[1].key, "sample_count": 99})
    elif fault == "receipt_lease":
        box.chunks[0].ready = dict(box.chunks[0].ready, lease="other")
    elif fault == "receipt_node":
        box.chunks[2].ready = dict(box.chunks[2].ready, node_id="elsewhere")
    elif fault == "cuda":
        box.chunks[2].ready = dict(box.chunks[2].ready, cuda_initialized=True)
    elif fault == "order":
        box.chunks.reverse()
    elif fault == "missing":
        box.chunks.pop()
    elif fault == "mixed":
        refs[1] = runtime.PreparedBox(None, {}, refs[1].key, "test-spec", "node", None, "lease")
    step = 3 if fault == "wrong_step" else 2
    with pytest.raises(ValueError):
        runtime.wait_prepared_shards(refs, step, 1, "run")


@pytest.mark.parametrize("fault", ["rank", "node", "partition", "tokens", "chunk_info", "dropped_ref", "order_meta",
                                   "swapped", "text_only_pixels"])
def test_merge_rejects_tampered_chunks(mm_env, monkeypatch, fault):
    from slime.utils.data import process_rollout_data
    refs, _ = _miss_refs(monkeypatch, mm_env)
    box, rank = refs[0], 0
    metadata = copy.deepcopy(box.inner)
    if fault == "rank":
        rank = 1
    elif fault == "node":
        box.node_id = "elsewhere"
    elif fault == "partition":
        box.chunks[1]._inner = dict(box.chunks[1].inner, partition=[9, 9])
    elif fault == "tokens":
        part = copy.deepcopy(box.chunks[0].inner)
        part["tokens"][0][0] = 5
        box.chunks[0]._inner = part
    elif fault == "chunk_info":
        box.chunks[0]._inner = dict(box.chunks[0].inner, _pixel_chunk={**box.chunks[0].key["chunk"], "end": 99})
    elif fault == "dropped_ref":
        box.chunks[1]._inner = None
    elif fault == "order_meta":
        metadata["_pixel_chunks"]["order"] = metadata["_pixel_chunks"]["order"][:-1]
    elif fault == "swapped":
        box.chunks[0]._inner, box.chunks[1]._inner = box.chunks[1].inner, box.chunks[0].inner
    elif fault == "text_only_pixels":
        metadata["_pixel_chunks"]["has_inputs"] = False
        metadata["_pixel_chunks"]["order"].remove("multimodal_train_inputs")
    with pytest.raises(ValueError):
        runtime.merge_pixel_chunks(box, metadata, rank)
    plain = runtime.Box(box.inner)  # chunk metadata can never be consumed as ordinary rollout data
    with pytest.raises(ValueError, match="uncommitted pixel sidecar"):
        process_rollout_data([plain], 0, 1)


def test_chunk_key_binds_offsets_on_the_worker(mm_env, monkeypatch):
    ledger = CountingLedger(10**9)
    w = make_worker(monkeypatch, mm_env, ledger)
    data = _rank_data(make_samples(4))
    chunk = {k: data[k][2:4] for k in ("partition", "tokens", "response_lengths", "multimodal_train_inputs")}
    chunk["_pixel_chunk"] = {"index": 1, "count": 2, "start": 2, "end": 4}
    key = shard_key("run", 2, 0, chunk)
    assert key["chunk"] == chunk["_pixel_chunk"]
    replay = dict(chunk, _pixel_chunk={"index": 0, "count": 2, "start": 0, "end": 2})
    with pytest.raises(ValueError, match="identity mismatch"):
        w.prepare(replay, key, "lease")
    assert "chunk" not in shard_key("run", 2, 0, {k: v for k, v in chunk.items() if k != "_pixel_chunk"})


def test_early_chunk_leases_and_keys(mm_env, monkeypatch):
    samples = make_samples(10)
    manager, ledger = make_manager(monkeypatch, mm_env, samples, chunks=2)
    prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    nonce = prepared["contract"]["nonce"]
    assert [t.lease for t in prepared["rank_tickets"][1]] == [f"run:2:1:pixels:{nonce}:chunk{i}" for i in range(2)]
    assert [t.key["chunk"]["index"] for t in prepared["tickets"]] == [0, 1, 0, 1]
    manager._discard_pixel_batch(prepared)
    assert ledger.value.stats()["reserved"] == 0


def test_default_k1_objects_and_leases_unchanged(mm_env, monkeypatch):
    samples = make_samples(4)
    manager, ledger = make_manager(monkeypatch, mm_env, samples)
    prepared = manager._prepare_pixel_batch(2, pixel_batch(samples))
    assert set(prepared) == {"contract", "tickets"} and set(prepared["contract"]) == {"nonce", "manifest", "plan"}
    nonce = prepared["contract"]["nonce"]
    assert [t.lease for t in prepared["tickets"]] == [f"run:2:{r}:pixels:{nonce}" for r in range(2)]
    assert all("chunk" not in t.key and "pixel_input_digest" in t.key for t in prepared["tickets"])
    manager._discard_pixel_batch(prepared)
    refs = manager.generate(2)
    assert [type(x) for x in refs] == [runtime.PreparedBox] * 2 and [x.lease for x in refs] == ["run:2:0", "run:2:1"]
    runtime.release_prepared_shards(refs, 1)


# ---------------------------------------------------------------- worker placement

class _FakeActorClass:
    def __init__(self, kind, created):
        self.kind, self.created = kind, created

    def options(self, **options):
        cls = self

        class _Bound:
            def remote(self, *args):
                handle = NS(kind=cls.kind, options=options, args=args,
                            ping=NS(remote=lambda: {"node_id": args[1] if cls.kind == "worker" else None,
                                                    "spec_digest": "test-spec", "cuda": False,
                                                    "cuda_visible_devices": "", "aiak_shims": "0"}))
                cls.created.append(handle)
                return handle
        return _Bound()


def _dispatcher(monkeypatch, spec, *, workers_per_node, chunks, num_cpus=None, cpu=32, ranks_per_node=6):
    from slime.utils import mm_preprocess as util
    spec = dict(spec, env={})
    monkeypatch.setattr(util, "capture_spec", lambda: spec)
    created = []
    monkeypatch.setattr(runtime, "CpuPreprocessWorker", _FakeActorClass("worker", created))
    monkeypatch.setattr(runtime, "NodeByteLedger", _FakeActorClass("ledger", created))
    monkeypatch.setattr(runtime.ray, "nodes", lambda: [{"NodeID": n, "Alive": True, "Resources": {"CPU": cpu}}
                                                      for n in ("A", "B")])
    monkeypatch.setattr(runtime.ray, "get", lambda x, **kw: x)
    monkeypatch.setattr(runtime.ray, "kill", lambda *a, **k: None)
    descriptors = [{"node_id": "AB"[r // ranks_per_node], "dp_rank": r, "tp_size": 1, "pp_size": 1, "cp_size": 1,
                    "spec": spec} for r in range(2 * ranks_per_node)]
    args = NS(mm_preprocess_mode="node-prefetch", mm_preprocess_max_bytes_per_node=10**9, mm_preprocess_timeout=5,
              mm_preprocess_workers_per_node=workers_per_node, mm_preprocess_overflow_policy="fallback-lazy",
              mm_preprocess_chunks_per_rank=chunks, mm_preprocess_worker_num_cpus=num_cpus)
    return runtime.CpuPreprocessDispatcher(args, descriptors), created


def test_default_worker_placement_is_unchanged(mm_env, monkeypatch):
    dispatcher, created = _dispatcher(monkeypatch, mm_env, workers_per_node=4, chunks=1)
    workers = [x for x in created if x.kind == "worker"]
    assert len(workers) == 8 and all(set(w.options) == {"scheduling_strategy", "runtime_env"} for w in workers)
    node_a = [w for w in workers if w.args[1] == "A"]
    assert [dispatcher.mapping[r][0] for r in range(6)] == [node_a[i % 4] for i in range(6)]
    assert dispatcher.chunk_mapping == {}


def test_chunked_worker_placement_spreads_chunks(mm_env, monkeypatch):
    dispatcher, created = _dispatcher(monkeypatch, mm_env, workers_per_node=24, chunks=4, num_cpus=0.5, cpu=12)
    workers = [x for x in created if x.kind == "worker"]
    assert len(workers) == 48 and all(w.options["num_cpus"] == 0.5 for w in workers)
    for rank in range(12):
        targets = [t[0] for t in dispatcher.chunk_mapping[rank]]
        assert len(set(map(id, targets))) == 4 and {t.args[1] for t in targets} == {"AB"[rank // 6]}
    used = [id(t[0]) for r in range(6) for t in dispatcher.chunk_mapping[r]]
    assert len(set(used)) == 24  # every worker on node A serves exactly one chunk slot
    # min(workers_per_node, ranks_on_node * K)
    dispatcher, created = _dispatcher(monkeypatch, mm_env, workers_per_node=64, chunks=2)
    assert len([x for x in created if x.kind == "worker"]) == 24


def test_chunked_worker_placement_checks_cpu_budget(mm_env, monkeypatch):
    with pytest.raises(ValueError, match="insufficient registered CPU"):
        _dispatcher(monkeypatch, mm_env, workers_per_node=24, chunks=4, cpu=18)
    _dispatcher(monkeypatch, mm_env, workers_per_node=24, chunks=4, num_cpus=0.75, cpu=18)


def test_chunk_flags_default_to_current_behaviour(monkeypatch):
    from test_megatron_argument_validation import load_slime_arguments_module
    parser = argparse.ArgumentParser()
    load_slime_arguments_module(monkeypatch).get_slime_extra_args_provider()(parser)
    args = parser.parse_args(["--rollout-batch-size", "1"])
    assert args.mm_preprocess_chunks_per_rank == 1 and args.mm_preprocess_worker_num_cpus is None
    args = parser.parse_args(["--rollout-batch-size", "1", "--mm-preprocess-chunks-per-rank", "4",
                              "--mm-preprocess-worker-num-cpus", "0.5"])
    assert args.mm_preprocess_chunks_per_rank == 4 and args.mm_preprocess_worker_num_cpus == 0.5


@pytest.mark.parametrize("field,value", [("mm_preprocess_chunks_per_rank", 0), ("mm_preprocess_chunks_per_rank", 1.5),
                                         ("mm_preprocess_worker_num_cpus", 0.0),
                                         ("mm_preprocess_worker_num_cpus", math.inf)])
def test_invalid_chunk_flags_rejected(field, value):
    base = dict(mm_preprocess_mode="node-prefetch", mm_preprocess_max_bytes_per_node=1,
                mm_preprocess_chunks_per_rank=4, mm_preprocess_worker_num_cpus=0.5)
    validate_options(NS(**base))
    with pytest.raises(ValueError):
        validate_options(NS(**{**base, field: value}))
