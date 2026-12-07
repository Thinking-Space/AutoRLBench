"""Synthetic CPU-only fixtures for the handoff speed-up tests. No Ray runtime, no GPU.

Unlike ``test_mm_preprocess.sample_shard`` (one sample, constant pixels), the
fake processor here makes pixels depend on each sample's images and gives
samples different image counts, so any reordering, dropped or duplicated
chunk changes the merged tensors.
"""
from __future__ import annotations

import copy
import hashlib
import threading
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from slime.ray import mm_preprocess as runtime
from slime.utils import mm_preprocess as m
from slime.utils.types import Sample

PROMPT_IDS = [101, 102]


def _pixels_for(images):
    rows = []
    for image in images:
        seed = int.from_bytes(hashlib.sha256(image.encode()).digest()[:2], "little")
        rows.append(torch.arange(6, dtype=torch.float32).reshape(2, 3) + seed / 7.0)
    return torch.cat(rows)


def fake_processor(text, images=None, **kwargs):
    images = list(images or [])
    return {"input_ids": [list(PROMPT_IDS)], "pixel_values": _pixels_for(images),
            "image_grid_thw": torch.tensor([[1, 2, 1]] * len(images))}


@pytest.fixture
def prohibit_ray_start(monkeypatch):
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("Ray startup is forbidden"))
    assert not ray.is_initialized()
    assert not torch.cuda.is_initialized()
    yield
    assert not ray.is_initialized()
    assert not torch.cuda.is_initialized()


@pytest.fixture
def mm_env(monkeypatch):
    from slime_bridge import adapter
    spec = {"digest": "test-spec"}
    monkeypatch.setattr(m, "capture_spec", lambda: spec)
    monkeypatch.setenv("SLIME_BRIDGE_PROCESSOR_MODEL", "/fake/local/processor")
    monkeypatch.setenv("SLIME_BRIDGE_MULTIMODAL_TENSOR_DTYPE", "bf16")
    monkeypatch.delenv("SLIME_BRIDGE_MM_PRODUCER_MODE", raising=False)
    monkeypatch.setattr(adapter, "_load_processor", lambda _: fake_processor)
    monkeypatch.setattr(adapter, "_decode_image", lambda item: item)
    monkeypatch.setattr(adapter, "_prepare_ov2_images_for_processor", lambda images, _: images)
    return spec


def lazy_payload(i, n_images):
    images = [f"img-{i}-{k}-" + "x" * (10 + (i * 7 + k) % 5) for k in range(n_images)]
    payload = {"prompt_text": f"prompt {i}", "images": images}
    payload[m.ESTIMATE_KEY] = m.make_budget_metadata(fake_processor(payload["prompt_text"], images=images), payload)
    return {m.LAZY_KEY: payload}


def make_samples(count, text=False):
    return [
        Sample(group_index=i // 2, index=i, rollout_id=i, tokens=PROMPT_IDS + [200 + i, 300 + i], response_length=2,
               reward=float(i % 2), loss_mask=[1, i % 2], status=Sample.Status.COMPLETED,
               multimodal_train_inputs=None if text else lazy_payload(i, 1 + (i * 5) % 3),
               metadata={"polar": {"session_id": f"s{i}", "trace_index": i % 3},
                         "frontier_sampling": {"task_id": f"t{i // 2}"}})
        for i in range(count)
    ]


class CountingLedger:
    """ByteLedger handle that records every reserve/release RPC (Ray-free)."""

    def __init__(self, limit):
        self.value = m.ByteLedger(limit)
        self.reserves, self.releases, self.reserve_amounts = [], [], []
        ledger = self

        class _Call:
            def __init__(self, fn):
                self.fn = fn

            def remote(self, *args):
                return self.fn(*args)

        def reserve(lease, amount, rollout_id):
            ok = ledger.value.reserve(lease, amount, rollout_id)
            ledger.reserves.append((lease, ok))
            ledger.reserve_amounts.append((lease, ok, amount))
            return ok

        def release(lease):
            ok = ledger.value.release(lease)
            ledger.releases.append((lease, ok))
            return ok

        self.reserve, self.release, self.stats = _Call(reserve), _Call(release), _Call(self.value.stats)

    def successful_releases(self):
        return [lease for lease, ok in self.releases if ok]


def make_worker(monkeypatch, spec, ledger, overflow="fallback-lazy"):
    monkeypatch.setattr(runtime.ray, "get", lambda x, **kwargs: x)
    monkeypatch.setattr(runtime.ray, "get_runtime_context", lambda: NS(get_node_id=lambda: "node"))
    monkeypatch.setattr(runtime.ray, "get_gpu_ids", lambda: [])
    cls = runtime.CpuPreprocessWorker.__ray_metadata__.modified_class
    return cls(spec, "node", ledger, overflow, 10)


class _Remote:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def actual_manager_class(records=None):
    """The real RolloutManager class body, without the Ray actor decorator or GPU serving imports."""
    import ast
    import importlib
    import logging
    import time
    import uuid
    from pathlib import Path
    from typing import Any

    from slime.observability.rollout_data_utils import tensorize_rollout_data_for_training
    from slime.utils.dp_schedule import build_dp_schedule

    path = Path(__file__).parents[1] / "slime/ray/rollout.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RolloutManager")
    cls.decorator_list = []
    sink = records.append if records is not None else (lambda record: None)
    ns = dict(Any=Any, Sample=Sample, ray=runtime.ray, threading=threading, uuid=uuid, time=time, importlib=importlib,
              logger=logging.getLogger(__name__), build_dp_schedule=build_dp_schedule,
              tensorize_rollout_data_for_training=tensorize_rollout_data_for_training,
              get_source=lambda s: "test", set_current_rollout_id=lambda i: None,
              _lightweight_scalar_metrics=lambda x: x or {}, build_rollout_group_records=lambda *x: [],
              append_lightweight_debug=sink, save_debug_rollout_data=lambda *a, **kw: None,
              log_rollout_data=lambda *x: None)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), ns)
    return ns["RolloutManager"]


def make_manager(monkeypatch, spec, samples, *, dp_size=2, chunks=1, identity_check="digest",
                 workers_per_rank=None, ledger_limit=10**9, overflow="fallback-lazy", records=None):
    """The real RolloutManager methods (AST-extracted, like test_early_mm_manager) over fake Ray."""
    ledger = CountingLedger(ledger_limit)
    monkeypatch.setattr(runtime.ray, "put", lambda v: copy.deepcopy(v))
    workers = [make_worker(monkeypatch, spec, ledger, overflow) for _ in range(workers_per_rank or max(1, chunks))]
    dispatcher = runtime.CpuPreprocessDispatcher.__new__(runtime.CpuPreprocessDispatcher)
    dispatcher.closed = False
    dispatcher.run_id = "run"
    dispatcher.spec = spec
    dispatcher.mapping = {r: (NS(prepare=_Remote(workers[0].prepare)), ledger, "node") for r in range(dp_size)}
    dispatcher.chunks_per_rank = chunks
    dispatcher.chunk_mapping = {
        r: [(NS(prepare=_Remote(workers[c % len(workers)].prepare)), ledger, "node") for c in range(chunks)]
        for r in range(dp_size)} if chunks > 1 else {}
    cls = actual_manager_class(records)
    manager = cls.__new__(cls)
    manager.args = NS(ci_test=False, use_fault_tolerance=False, save_debug_rollout_data=None, debug_rollout_only=False,
                      rollout_top_p=1., use_dynamic_batch_size=False, micro_batch_size=1, balance_data=False,
                      balance_by_flops=False, global_batch_size=len(samples), rollout_data_transport="object-store",
                      mm_preprocess_mode="node-prefetch", mm_preprocess_timeout=1, mm_preprocess_early_next_batch=True,
                      num_rollout=4, mm_preprocess_chunks_per_rank=chunks, mm_preprocess_identity_check=identity_check)
    manager.train_parallel_config = dict(dp_size=dp_size, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    manager._cpu_preprocessor = dispatcher
    manager._early_pixels = None
    manager._pixel_transaction = None
    manager._generation_lock = threading.Lock()
    manager.health_monitoring_resume = lambda: None
    manager.custom_convert_samples_to_train_data_func = None
    manager.custom_reward_post_process_func = lambda args, s: ([x.reward for x in s], [x.reward - .5 for x in s])
    manager.samples = samples
    manager._get_rollout_data = lambda rollout_id: (copy.deepcopy(manager.samples), {})
    return manager, ledger


_BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32,
              torch.float64: torch.int64}


def _bits(tensor):
    view = _BIT_VIEWS.get(tensor.dtype)
    return tensor if view is None else tensor.contiguous().view(view)


def assert_bitwise_equal(a, b, *, key_order=True, path="root"):
    assert type(a) is type(b), (path, type(a), type(b))
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride(), path
        assert torch.equal(_bits(a), _bits(b)), path
    elif isinstance(a, dict):
        if key_order:
            assert list(a) == list(b), (path, list(a), list(b))
        else:
            assert set(a) == set(b), (path, set(a) ^ set(b))
        for key in a:
            assert_bitwise_equal(a[key], b[key], key_order=key_order, path=f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_bitwise_equal(x, y, key_order=key_order, path=f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)
