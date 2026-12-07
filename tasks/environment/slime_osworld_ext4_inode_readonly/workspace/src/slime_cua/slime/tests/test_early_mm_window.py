"""--mm-preprocess-early-window: how long the early-next pixel thread polls for a ready snapshot.

Default None keeps the original deadline (mm_preprocess_timeout from arm); take()/close()
joins always use mm_preprocess_timeout. CPU-only, Ray never started.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import math
import threading
import time
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from mm_speedup_helpers import make_manager, make_samples, mm_env  # noqa: F401  (fixture)
from slime.ray import mm_preprocess as runtime
from slime.utils.early_mm import NextPixelSlot
from slime.utils.mm_preprocess import validate_options


@pytest.fixture(autouse=True)
def prohibit_ray_start(monkeypatch):
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("Ray startup is forbidden"))
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    yield
    assert not ray.is_initialized() and not torch.cuda.is_initialized()


def _wait_done(slot, limit=5.0):
    deadline = time.monotonic() + limit
    while not slot._slot[2].done():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_default_window_is_the_timeout():
    slot = NextPixelSlot(lambda i: None, lambda *a: pytest.fail("submit"), lambda x: None, 0.3)
    assert slot.window is None
    started = time.monotonic()
    slot.arm(2)
    _wait_done(slot)
    assert 0.25 <= time.monotonic() - started < 3
    assert slot.take(2) is None
    slot.close()


def test_short_window_stops_polling_but_take_keeps_timeout():
    polls = []
    slot = NextPixelSlot(lambda i: polls.append(i), lambda *a: pytest.fail("submit"), lambda x: None, 30,
                         window=0.05)
    slot.arm(2)
    _wait_done(slot, 2)
    n = len(polls)
    time.sleep(0.15)
    assert len(polls) == n  # no more polling after the window
    assert slot.take(2) is None
    slot.close()


@pytest.mark.parametrize("window,expected", [(None, None), (math.inf, "prepared"), (5.0, "prepared")])
def test_window_decoupled_from_timeout_for_late_snapshots(window, expected):
    ready_at = time.monotonic() + 0.4
    slot = NextPixelSlot(lambda i: "batch" if time.monotonic() >= ready_at else None,
                         lambda i, b: "prepared", lambda x: None, 0.2, window=window)
    slot.arm(2)
    time.sleep(0.6)
    _wait_done(slot)
    assert slot.take(2) == expected
    slot.close()


def test_infinite_window_is_still_cancelled_by_take_and_close():
    slot = NextPixelSlot(lambda i: None, lambda *a: pytest.fail("submit"), lambda x: None, 1, window=math.inf)
    slot.arm(2)
    time.sleep(0.05)
    started = time.monotonic()
    assert slot.take(2) is None and time.monotonic() - started < 0.5
    slot.arm(3)
    time.sleep(0.05)
    started = time.monotonic()
    slot.close()
    assert time.monotonic() - started < 0.5


def test_take_join_still_bounded_by_timeout_with_infinite_window():
    release = threading.Event()
    def slow_submit(i, b):
        release.wait(5)
        return "prepared"
    discarded = []
    slot = NextPixelSlot(lambda i: "batch", slow_submit, discarded.append, 0.1, window=math.inf)
    slot.arm(2)
    time.sleep(0.05)
    with pytest.raises(concurrent.futures.TimeoutError):
        slot.take(2)
    assert slot._slot is not None  # retained for cleanup, never claimed cancelled
    release.set()
    _wait_done(slot)
    slot.close()
    assert discarded == ["prepared"]


def test_manager_passes_window_to_slot(mm_env, monkeypatch):
    import sys
    import types
    samples = make_samples(2)
    module = types.ModuleType("fake_rollout_plugin")
    module.snapshot_ready_pixel_batch = lambda *a: None
    monkeypatch.setitem(sys.modules, "fake_rollout_plugin", module)
    managers = {window: make_manager(monkeypatch, mm_env, samples)[0] for window in (None, 12.5)}
    monkeypatch.setattr(runtime, "CpuPreprocessDispatcher",
                        lambda args, descriptors: NS(run_id="r", spec={"digest": "d"}, workers=[], ledgers=[]))
    for window, manager in managers.items():
        manager.args.mm_preprocess_early_window = window
        manager.args.mm_preprocess_max_bytes_per_node = 1
        manager.train_parallel_config["dp_size"] = 1
        manager.generate_rollout = NS(__module__="fake_rollout_plugin")
        manager._cpu_preprocessor = None
        manager.configure_cpu_preprocess([{}])
        assert manager._early_pixels.window == window and manager._early_pixels.timeout == 1
        manager._early_pixels.close()




def _parser(monkeypatch):
    from test_megatron_argument_validation import load_slime_arguments_module
    module = load_slime_arguments_module(monkeypatch)
    parser = argparse.ArgumentParser()
    module.get_slime_extra_args_provider()(parser)
    return module, parser


def test_window_flag_defaults_to_timeout_behaviour(monkeypatch):
    _, parser = _parser(monkeypatch)
    assert parser.parse_args(["--rollout-batch-size", "1"]).mm_preprocess_early_window is None
    assert parser.parse_args(["--rollout-batch-size", "1", "--mm-preprocess-early-window", "inf"]
                             ).mm_preprocess_early_window == math.inf


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_invalid_window_rejected(value):
    base = dict(mm_preprocess_mode="node-prefetch", mm_preprocess_max_bytes_per_node=1)
    for ok in (None, 0.5, math.inf):
        validate_options(NS(**base, mm_preprocess_early_window=ok))
    with pytest.raises(ValueError, match="early window"):
        validate_options(NS(**base, mm_preprocess_early_window=value))
