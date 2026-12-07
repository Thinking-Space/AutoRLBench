"""--rollout-flush-cache-retry-interval: flush_cache retry spacing after pause (default 1 s, unchanged).

No network (requests is patched), no Ray, no GPU.
"""
from __future__ import annotations

import argparse
import math
from types import SimpleNamespace as NS

import pytest
import ray
import torch


@pytest.fixture(autouse=True)
def prohibit_ray_start(monkeypatch):
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("Ray startup is forbidden"))
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    yield
    assert not ray.is_initialized() and not torch.cuda.is_initialized()


def _engine(args, statuses, monkeypatch):
    from slime.backends.sglang_utils import sglang_engine
    engine = sglang_engine.SGLangEngine.__new__(sglang_engine.SGLangEngine)
    engine.node_rank, engine.server_host, engine.server_port, engine.args = 0, "127.0.0.1", 30001, args
    calls, sleeps = [], []
    def get(url, timeout):
        calls.append((url, timeout))
        code = statuses.pop(0) if statuses else 503
        return NS(status_code=code, text="busy")
    monkeypatch.setattr(sglang_engine.requests, "get", get)
    monkeypatch.setattr(sglang_engine, "time", NS(sleep=sleeps.append))
    return engine, calls, sleeps


@pytest.mark.parametrize("args", [NS(), NS(rollout_flush_cache_retry_interval=1.0)])
def test_flush_cache_default_retry_schedule_unchanged(monkeypatch, args):
    engine, calls, sleeps = _engine(args, [503, 503, 200], monkeypatch)
    engine.flush_cache()
    assert sleeps == [1.0, 1.0] and len(calls) == 3
    assert calls[0] == ("http://127.0.0.1:30001/flush_cache", 30)
    engine, calls, sleeps = _engine(args, [], monkeypatch)
    with pytest.raises(TimeoutError):
        engine.flush_cache()
    assert len(calls) == 60 and sleeps == [1.0] * 60


def test_flush_cache_custom_interval_keeps_retry_budget(monkeypatch):
    args = NS(rollout_flush_cache_retry_interval=0.25)
    engine, calls, sleeps = _engine(args, [503, 200], monkeypatch)
    engine.flush_cache()
    assert sleeps == [0.25] and len(calls) == 2
    engine, calls, sleeps = _engine(args, [], monkeypatch)
    with pytest.raises(TimeoutError):
        engine.flush_cache()
    assert len(calls) == 240 and sum(sleeps) == pytest.approx(60.0)




def _parser(monkeypatch):
    from test_megatron_argument_validation import load_slime_arguments_module
    module = load_slime_arguments_module(monkeypatch)
    parser = argparse.ArgumentParser()
    module.get_slime_extra_args_provider()(parser)
    return module, parser


def test_flush_interval_flag_defaults_to_one_second(monkeypatch):
    _, parser = _parser(monkeypatch)
    assert parser.parse_args(["--rollout-batch-size", "1"]).rollout_flush_cache_retry_interval == 1.0
    assert parser.parse_args(["--rollout-batch-size", "1", "--rollout-flush-cache-retry-interval", "0.1"]
                             ).rollout_flush_cache_retry_interval == 0.1


@pytest.mark.parametrize("value,ok", [(1.0, True), (0.05, True), (60.0, True), (0.0, False), (-1.0, False),
                                      (math.nan, False), (math.inf, False)])
def test_flush_interval_validation(monkeypatch, value, ok):
    from test_megatron_argument_validation import make_slime_validate_args
    module, _ = _parser(monkeypatch)
    args = make_slime_validate_args(rollout_flush_cache_retry_interval=value)
    if ok:
        module.slime_validate_args(args)
    else:
        with pytest.raises(ValueError, match="flush-cache-retry-interval"):
            module.slime_validate_args(args)
