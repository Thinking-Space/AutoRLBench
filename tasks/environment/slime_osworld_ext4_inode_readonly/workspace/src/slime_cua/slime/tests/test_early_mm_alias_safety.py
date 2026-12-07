"""CPU-only check of real manager exception-frame ownership during refund."""
import sys
from types import SimpleNamespace as NS
import pytest
from test_mm_preprocess import sample_shard
from test_early_mm_manager import setup
from slime.ray import mm_preprocess as runtime
from slime.utils.early_mm import pixel_batch


def test_partial_bind_refund_has_no_still_pinned_bound_box_alias(sample_shard, monkeypatch):
    shard, spec = sample_shard
    m, samples, ledger = setup(shard, spec, monkeypatch)
    prepared = m._prepare_pixel_batch(2, pixel_batch(samples))
    m._early_pixels = NS(take=lambda i: prepared)
    original_bind = runtime.bind_pixels
    def fail_second(ticket, data):
        if ticket.key['dp_rank'] == 1:
            raise RuntimeError('second bind failed')
        return original_bind(ticket, data)
    monkeypatch.setattr(runtime, 'bind_pixels', fail_second)
    original_release = ledger.release.remote
    pinned_at_refund = []
    def observe_refund(lease):
        tb = sys.exc_info()[2]
        while tb is not None:
            for box in tb.tb_frame.f_locals.get('rollout_data_refs', []):
                if isinstance(box, runtime.BoundPixelBox) and box.pixel_ref is not None:
                    pinned_at_refund.append({'refund_lease': lease,
                                            'pinned_box_lease': box.lease,
                                            'frame': tb.tb_frame.f_code.co_name})
            tb = tb.tb_next
        return original_release(lease)
    monkeypatch.setattr(ledger.release, 'remote', observe_refund)
    with pytest.raises(RuntimeError, match='second bind failed'):
        m.generate(2)
    assert ledger.value.stats()['reserved'] == 0
    assert not pinned_at_refund, pinned_at_refund
