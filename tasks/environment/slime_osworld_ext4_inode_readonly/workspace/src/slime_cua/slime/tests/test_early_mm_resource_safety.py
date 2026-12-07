"""Independent CPU-only regressions. These assert desired safety, initially failed on the first candidate.
No Ray runtime is initialized; actual installed exception types are used.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import pytest
import torch
import ray
from slime.ray import mm_preprocess as runtime
from slime.utils.mm_preprocess import ByteLedger, shard_key, estimate_shard
from slime.utils.early_mm import pixel_batch, NextPixelSlot
from slime.utils.types import Sample

CANDIDATE = Path(__file__).resolve().parents[2]

@pytest.fixture(autouse=True)
def prohibit_ray_start(monkeypatch):
    monkeypatch.setattr(ray, 'init', lambda *a, **k: pytest.fail('Ray startup is forbidden'))
    assert not ray.is_initialized()
    assert not torch.cuda.is_initialized()


def test_actor_temporarily_unavailable_must_not_refund_or_drop_refs(monkeypatch):
    ledger = ByteLedger(100)
    ledger.reserve('live-producer', 100, 2)
    ledger_handle = NS(release=NS(remote=ledger.release))
    data, ready = object(), object()
    ticket = runtime.PixelPreparationTicket(data, ready, {}, 'spec', 'node', ledger_handle, 'live-producer')
    unavailable = ray.exceptions.ActorUnavailableError('simulated RPC disconnect; producer still running', None)
    assert isinstance(unavailable, ray.exceptions.RayActorError)
    def get(ref, **kw):
        if ref is ready:
            raise unavailable
        return ref
    monkeypatch.setattr(ray, 'get', get)
    propagated = False
    try:
        runtime.discard_pixel_tickets([ticket], .1)
    except ray.exceptions.ActorUnavailableError:
        propagated = True
    assert (propagated and ticket.data is data and ticket.ready is ready
            and ledger.stats()['reserved'] == 100), {
                'propagated': propagated, 'retained_data': ticket.data is data,
                'retained_ready': ticket.ready is ready, 'ledger': ledger.stats(),
                'new_allocation_while_old_producer_alive': ledger.reserve('other', 100, 1),
            }


def test_text_only_batch_remains_supported_at_ordinary_conversion_boundary(monkeypatch):
    # Execute the actual ordinary converter, without importing GPU server setup.
    tree = ast.parse((CANDIDATE / 'slime/slime/ray/rollout.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RolloutManager')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_convert_samples_to_train_data')
    ns = {'Sample': Sample, 'torch': torch, 'get_source': lambda _: ''}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<actual converter>', 'exec'), ns)
    sample = Sample(group_index=1, index=1, rollout_id=1, tokens=[101, 102, 103], response_length=1, reward=1.0)
    snapshot = pixel_batch([sample])
    raw = {k: snapshot.data[k] for k in ('tokens', 'response_lengths', 'multimodal_train_inputs')}
    raw.update(partition=[0], _pixel_contract={'nonce': 'n', 'manifest': snapshot.manifest, 'plan': 'p'})
    ticket = runtime.PixelPreparationTicket(object(), object(), shard_key('run', 2, 0, raw), 'spec', 'node', None, 'lease')
    manager = NS(custom_convert_samples_to_train_data_func=None,
                 _post_process_rewards=lambda samples: ([1.0], [1.0]), args=NS(rollout_top_p=1.0))
    committed = ns['_convert_samples_to_train_data'](manager, [sample])
    committed['partition'] = [0]
    assert 'multimodal_train_inputs' not in committed
    assert estimate_shard(committed, {})['reason'] == 'no_lazy_inputs'  # original supported path
    monkeypatch.setattr(ray, 'put', lambda x: x)
    box = runtime.bind_pixels(ticket, committed)  # should remain valid, audit-v1 raises KeyError
    assert isinstance(box, runtime.BoundPixelBox)


def test_discard_release_timeout_must_remain_retryable(monkeypatch):
    ledger = ByteLedger(100)
    ledger.reserve('lease', 100, 2)
    # First RPC fails before executing; a second release attempt would succeed.
    release_ref = object()
    calls = []
    def release(lease):
        calls.append(lease)
        if len(calls) == 1:
            return release_ref
        return ledger.release(lease)
    ticket = runtime.PixelPreparationTicket(object(), object(), {}, 'spec', 'node', NS(release=NS(remote=release)), 'lease')
    def get(ref, **kw):
        if ref is release_ref:
            raise ray.exceptions.GetTimeoutError('ledger reply not completed')
        return ref
    monkeypatch.setattr(ray, 'get', get)
    with pytest.raises(ray.exceptions.GetTimeoutError):
        runtime.discard_pixel_tickets([ticket], .1)
    runtime.discard_pixel_tickets([ticket], .1)
    assert ledger.stats()['reserved'] == 0, {'calls': calls, 'ledger': ledger.stats(), 'ready': ticket.ready}


def test_slot_discard_exception_still_stops_executor():
    submitted = threading.Event()
    def submit(*_):
        submitted.set()
        return {'tickets': []}
    def discard(_):
        raise RuntimeError('failed receipt/refund')
    slot = NextPixelSlot(lambda _: 'ready', submit, discard, .2)
    try:
        slot.arm(2)
        assert submitted.wait(1)
        with pytest.raises(RuntimeError, match='failed receipt'):
            slot.close()
        assert slot._pool._shutdown, 'owned executor remains live after close raised'
    finally:
        # Clean the audit process itself regardless of the observed candidate bug.
        slot.discard = lambda _: None
        slot.close()
