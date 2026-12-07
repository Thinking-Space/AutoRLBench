from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from slime.utils import mm_preprocess as m


@pytest.fixture
def sample_shard(monkeypatch):
    from slime_bridge import adapter

    spec = {"digest": "test-spec"}
    monkeypatch.setattr(m, "capture_spec", lambda: spec)
    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/fake/local/processor")
    monkeypatch.setenv("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "bf16")
    output = {
        "input_ids": [[101, 102]],
        "pixel_values": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "image_grid_thw": torch.tensor([[1, 2, 1]]),
    }
    monkeypatch.setattr(adapter, "_load_processor", lambda _: lambda **kwargs: output)
    monkeypatch.setattr(adapter, "_decode_image", lambda _: object())
    monkeypatch.setattr(adapter, "_prepare_ov2_images_for_processor", lambda images, _: images)
    payload = {"prompt_text": "fixed prompt", "images": ["compressed-image"]}
    payload[m.ESTIMATE_KEY] = m.make_budget_metadata(output, payload)
    shard = {
        "partition": [2], "total_lengths": [4, 5, 3],
        "tokens": [torch.tensor([101, 102, 103])], "response_lengths": [1],
        "loss_masks": [torch.tensor([1])], "rewards": [0.25], "raw_reward": [0, 1, 0.5],
        "rollout_log_probs": [torch.tensor([-0.5])], "micro_batch_indices": [[0]],
        "multimodal_train_inputs": [{m.LAZY_KEY: payload}],
    }
    return shard, spec


def test_default_disabled_and_config_guards():
    m.validate_options(SimpleNamespace())
    assert not m.enabled(SimpleNamespace())
    args = SimpleNamespace(mm_preprocess_mode="node-prefetch", mm_preprocess_max_bytes_per_node=1000)
    m.validate_options(args)
    for key, value in [
        ("rollout_data_transport", "nixl"), ("tensor_model_parallel_size", 2),
        ("pipeline_model_parallel_size", 2), ("context_parallel_size", 2),
        ("use_critic", True), ("release_train", True), ("debug_rollout_only", True),
        ("mm_preprocess_max_bytes_per_node", 0), ("mm_preprocess_prefetch_depth", 2),
        ("mm_preprocess_workers_per_node", 0), ("mm_preprocess_timeout", 0),
    ]:
        bad = copy.copy(args)
        setattr(bad, key, value)
        with pytest.raises(ValueError):
            m.validate_options(bad)


def test_budget_casts_floats_only_and_binds_images(sample_shard):
    shard, spec = sample_shard
    meta = shard["multimodal_train_inputs"][0][m.LAZY_KEY][m.ESTIMATE_KEY]
    assert meta["tensors"]["pixel_values"]["dtype"] == "torch.bfloat16"
    assert meta["tensors"]["image_grid_thw"]["dtype"] == "torch.int64"
    estimate = m.estimate_shard(shard, spec)
    assert estimate["reason"] is None
    assert estimate["output_bytes"] == 12 + 24
    assert estimate["reservation_bytes"] > 3 * estimate["output_bytes"]


@pytest.mark.parametrize("corruption", ["hash", "spec", "bytes", "shape", "source", "image_count"])
def test_corrupt_metadata_fails_closed(sample_shard, corruption):
    shard, spec = sample_shard
    payload = shard["multimodal_train_inputs"][0][m.LAZY_KEY]
    meta = payload[m.ESTIMATE_KEY]
    if corruption == "hash":
        payload["images"][0] += "changed"
    elif corruption == "spec":
        meta["spec_digest"] = "different"
    elif corruption == "bytes":
        meta["output_bytes"] += 1
    elif corruption == "shape":
        meta["tensors"]["pixel_values"]["shape"] = [-1, 3]
    elif corruption == "source":
        meta["source_tensor_bytes"] = 1
    else:
        payload["images"] = []
    with pytest.raises(ValueError):
        m.estimate_shard(shard, spec)


def test_legacy_missing_metadata_is_explicit_fallback(sample_shard):
    shard, spec = sample_shard
    del shard["multimodal_train_inputs"][0][m.LAZY_KEY][m.ESTIMATE_KEY]
    assert m.estimate_shard(shard, spec)["reason"] == "missing_estimate"


def test_passthrough_without_lazy(sample_shard):
    shard, spec = sample_shard
    shard["multimodal_train_inputs"] = [None]
    assert m.estimate_shard(shard, spec)["reason"] == "no_lazy_inputs"


def test_exact_materializer_and_no_metadata_double_partition(sample_shard):
    shard, spec = sample_shard
    result = m.materialize_shard(shard, spec)
    assert result is not shard
    for key in shard:
        if key != "multimodal_train_inputs":
            assert result[key] is shard[key]
    assert result["total_lengths"] == [4, 5, 3]  # remain GLOBAL until actor handles partition
    assert m.LAZY_KEY in shard["multimodal_train_inputs"][0]  # do not mutate the input
    assert torch.equal(result["multimodal_train_inputs"][0]["pixel_values"], torch.arange(6).reshape(2, 3))
    assert result["multimodal_train_inputs"][0]["pixel_values"].dtype == torch.bfloat16
    assert not torch.cuda.is_initialized()


def test_materializer_bad_prompt_ids_error_not_fallback(sample_shard):
    shard, spec = sample_shard
    shard["tokens"][0][0] = 999
    with pytest.raises(ValueError, match="prompt ids differ"):
        m.materialize_shard(shard, spec)


def test_bad_actual_size_is_error(sample_shard):
    shard, spec = sample_shard
    meta = shard["multimodal_train_inputs"][0][m.LAZY_KEY][m.ESTIMATE_KEY]
    meta["tensors"]["pixel_values"]["shape"] = [3, 2]
    with pytest.raises(ValueError, match="materialized tensors differ"):
        m.materialize_shard(shard, spec)


def test_same_partition_different_run_not_same_key(sample_shard):
    shard, _ = sample_shard
    a = m.shard_key("A", 205, 0, shard)
    b = m.shard_key("B", 205, 0, shard)
    assert a != b and a["partition_digest"] == b["partition_digest"]


def test_nonblocking_full_shard_reservation_and_idempotent_release():
    ledger = m.ByteLedger(100)
    assert not ledger.reserve("oversize", 101, 0)
    assert ledger.stats()["reserved"] == 0
    assert ledger.reserve("current", 60, 0)
    assert not ledger.reserve("next", 60, 1)
    assert ledger.stats()["reserved"] == 60  # no partial reservation/deadlock
    assert ledger.release("current")
    assert not ledger.release("current")
    assert ledger.reserve("next", 60, 1)
    with pytest.raises(ValueError, match="duplicate"):
        ledger.reserve("next", 1, 1)


def test_only_current_and_one_future_batch_can_reserve():
    ledger = m.ByteLedger(100)
    assert ledger.reserve("a", 10, 0)
    assert ledger.reserve("b", 10, 1)
    assert not ledger.reserve("c", 10, 2)
    ledger.release("a")
    assert ledger.reserve("c", 10, 2)


@pytest.mark.parametrize('timeout', [float('nan'), float('inf'), -float('inf')])
def test_timeout_must_be_finite(timeout):
    with pytest.raises(ValueError, match='finite'):
        m.validate_options(SimpleNamespace(mm_preprocess_mode='node-prefetch', mm_preprocess_max_bytes_per_node=1, mm_preprocess_timeout=timeout))


@pytest.mark.parametrize('fault', ['ids', 'text', 'length', 'eager'])
def test_fallback_cannot_bypass_present_contract(sample_shard, fault):
    shard, spec = sample_shard
    if fault == 'ids':
        shard['tokens'][0][0] = 999
    elif fault == 'text':
        shard['multimodal_train_inputs'][0][m.LAZY_KEY]['prompt_text'] += 'changed'
    elif fault == 'length':
        shard['response_lengths'][0] = 100
    else:
        shard['multimodal_train_inputs'][0] = {'pixel_values': torch.zeros(100)}
    with pytest.raises(ValueError):
        m.estimate_shard(shard, spec)


def _gloo_prepare_rank(rank, rendezvous, directory, fail):
    import datetime
    import json
    from pathlib import Path
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30))
    def prepare():
        if rank == 1 and fail:
            raise ValueError('legacy lazy prompt ids differ')
        return {'rank': rank}
    record = {'entered_model': False}
    try:
        value = m.collectively_prepare_data(prepare, dist.group.WORLD)
        record.update(entered_model=True, result=value)
    except RuntimeError as exc:
        record['error'] = str(exc)
    finally:
        Path(directory, f'{rank}.json').write_text(json.dumps(record))
        dist.destroy_process_group()


@pytest.mark.parametrize('fail', [False, True])
def test_real_gloo_all_rank_preprocess_gate(tmp_path, fail):
    import json
    import torch.multiprocessing as mp
    mp.spawn(_gloo_prepare_rank, args=(f'file://{tmp_path}/rendezvous', str(tmp_path), fail), nprocs=2, join=True)
    records = [json.loads((tmp_path / f'{i}.json').read_text()) for i in range(2)]
    assert all(x['entered_model'] == (not fail) for x in records)
    if fail:
        assert all('legacy lazy prompt ids differ' in x['error'] for x in records)


def test_producer_contract_error_is_not_silently_dropped(monkeypatch):
    from slime_bridge import adapter
    def fail(_):
        raise adapter.CpuPreprocessContractError('bad metadata')
    monkeypatch.setattr(adapter, '_build_multimodal_fields', fail)
    trace = SimpleNamespace(response_ids=[1], prompt_messages=[], response_messages=[])
    with pytest.raises(adapter.CpuPreprocessContractError, match='bad metadata'):
        adapter._build_sample(Sample=object, result=SimpleNamespace(session_id='test'), trace=trace, trace_index=0, group_index=0, index=0, reward_key='reward')


def test_producer_contract_error_is_not_task_retry_or_drop():
    import asyncio
    from slime_bridge import rollout, adapter
    async def fail(*args, **kwargs):
        raise adapter.CpuPreprocessContractError('producer-fatal')
    worker = SimpleNamespace(_running=True, _submit_attempt=fail)
    with pytest.raises(adapter.CpuPreprocessContractError, match='producer-fatal'):
        asyncio.run(rollout.AsyncPolarRolloutWorker._submit_and_collect(worker, None, None))
