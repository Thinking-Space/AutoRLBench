import hashlib
import json
import random

import pytest

from polar.rollout.result_transport import BulkTransportError, canonical_json_digest


def expected(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def test_exact_hash_and_byte_bound_with_unicode_large_strings_and_scalars():
    rng = random.Random(734)
    cases = [None, True, False, 0, -0.0, 1e-300, 1e300, '\ud800\U0001f642\n"\\',
             {'z': 'A' * 200000, 'a': list(range(60000)), 'u': '中文\u0000' * 100},
             [{'empty': [], 'null': None, 'bool': False}] * 100]
    for _ in range(200):
        cases.append({'ints': [rng.randrange(-100000, 100000) for _ in range(rng.randrange(100))],
                      'floats': [rng.uniform(-1e30, 1e30) for _ in range(7)],
                      'text': ''.join(rng.choice('a\n\t"\\汉\U0001f642\udfff') for _ in range(100))})
    for value in cases:
        data = expected(value)
        assert canonical_json_digest(value, len(data)) == (len(data), hashlib.sha256(data).hexdigest())
        if len(data) > 1:
            with pytest.raises(BulkTransportError, match='byte limit'):
                canonical_json_digest(value, len(data)-1)


def test_batches_tiny_updates_and_does_not_join_large_image(monkeypatch):
    import polar.rollout.result_transport as transport
    original = hashlib.sha256
    update_sizes = []
    class Digest:
        def __init__(self): self.d = original()
        def update(self, data): update_sizes.append(len(data)); self.d.update(data)
        def hexdigest(self): return self.d.hexdigest()
    monkeypatch.setattr(transport.hashlib, 'sha256', Digest)
    value = {'a': list(range(60000)), 'b': 'B' * 200000, 'c': list(range(60000))}
    data = expected(value)
    assert canonical_json_digest(value, len(data)) == (len(data), original(data).hexdigest())
    assert len(update_sizes) < 30
    assert 200002 in update_sizes  # Escaped quoted string delivered directly.
    assert all(size == 200002 or size < 2 * 65536 for size in update_sizes)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), {1: 'not-string-key'}, (1, 2), {1, 2}])
def test_invalid_json_still_rejected(value):
    with pytest.raises(BulkTransportError):
        canonical_json_digest(value, 100000)


@pytest.mark.parametrize('limit', [0, -1, True, 1.5, None])
def test_invalid_limit_still_rejected(limit):
    with pytest.raises(BulkTransportError):
        canonical_json_digest({}, limit)


def test_cycles_still_rejected_but_shared_children_allowed():
    cyclic = []; cyclic.append(cyclic)
    with pytest.raises(BulkTransportError):
        canonical_json_digest(cyclic, 10000)
    child = {'x': [1, 2, 3]}; value = [child, child]
    data = expected(value)
    assert canonical_json_digest(value, len(data)) == (len(data), hashlib.sha256(data).hexdigest())
