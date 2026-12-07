"""Pure contracts for speculative CPU pixels. No sampling/reward/model state."""
from __future__ import annotations

import array
import contextlib
import contextvars
import copy
import hashlib
import json
import logging
import math
import operator
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

IDENTITY_CHECKS = ("digest", "exact")
# Mode used by pixel_batch() when the caller does not pass one. Scoped to the
# early snapshot call only, so the rollout plugin's one-argument call site keeps
# working and every other caller keeps the default digest contract.
_IDENTITY_CHECK = contextvars.ContextVar("slime_pixel_identity_check", default="digest")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextlib.contextmanager
def identity_check_mode(mode):
    if mode not in IDENTITY_CHECKS:
        raise ValueError(f"unknown pixel identity check: {mode!r}")
    token = _IDENTITY_CHECK.set(mode)
    try:
        yield
    finally:
        _IDENTITY_CHECK.reset(token)


def json_equal(a, b):
    """``digest(a) == digest(b)``, decided without serializing and without hash collisions.

    Mirrors ``json.dumps(sort_keys=True, allow_nan=False)`` for builtin JSON
    types: list/tuple are both arrays, bool/int/float/None stay distinct,
    -0.0 differs from 0.0 and non-finite floats raise. Any other type (or a
    dict with non-str keys) falls back to comparing digests of that subtree, so
    it compares/raises exactly like ``digest``. True therefore implies both
    sides are JSON-serializable with identical canonical JSON.
    """
    ta, tb = type(a), type(b)
    if ta is str:
        if tb is str:
            return a == b  # CPython: identical objects short-circuit, else memcmp
    elif ta is list or ta is tuple:
        if tb is list or tb is tuple:
            return len(a) == len(b) and all(map(json_equal, a, b))
    elif ta is dict:
        if tb is dict and all(type(k) is str for k in a) and all(type(k) is str for k in b):
            return len(a) == len(b) and all(k in b and json_equal(v, b[k]) for k, v in a.items())
    elif ta is int:
        if tb is int:
            return a == b
    elif ta is float:
        if tb is float:
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("Out of range float values are not JSON compliant")
            return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    elif a is None or ta is bool:
        if b is None or tb is bool:
            return a is b
    return digest(a) == digest(b)


def _vector(value):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.ndim != 1:
            raise ValueError("pixel preparation requires CPU token vectors")
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or any(type(v) is not int for v in value):
        raise ValueError("invalid pixel preparation token vector")
    return list(value)


_INT_TENSOR_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _exact_vector(value):
    """``_vector`` with identical accept/reject semantics, but C-speed type checks."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.ndim != 1:
            raise ValueError("pixel preparation requires CPU token vectors")
        if value.dtype in _INT_TENSOR_DTYPES:
            return value.tolist()  # integer dtypes always yield exact Python ints
        return _vector(value)  # float/bool tensors: same rejection as _vector
    if not isinstance(value, (list, tuple)) or not set(map(type, value)) <= {int}:
        raise ValueError("invalid pixel preparation token vector")
    return list(value)


def same_token_vector(value, expected):
    """Exactly ``_vector(value) == expected`` for a validated list of exact ints."""
    if (type(value) is list or type(value) is tuple) and len(value) == len(expected) \
            and all(map(operator.is_, value, expected)):
        return True  # the very int objects validated at snapshot time
    return _exact_vector(value) == expected


def input_digest(shard):
    """Hash full immutable pixel inputs, not just counts or partition offsets."""
    multimodal = shard.get("multimodal_train_inputs", [None] * len(shard["tokens"]))
    if not (len(multimodal) == len(shard["tokens"]) == len(shard["response_lengths"])):
        raise ValueError("pixel input lengths disagree")
    # Hash each payload separately to avoid making a batch-sized JSON image copy.
    return digest({"tokens": [_vector(v) for v in shard["tokens"]],
                   "lengths": shard["response_lengths"],
                   "multimodal": [digest(v) for v in multimodal]})


def _token_bytes(value):
    if isinstance(value, torch.Tensor) and value.dtype in _INT_TENSOR_DTYPES \
            and value.device.type == "cpu" and value.ndim == 1:
        return value.detach().to(torch.int64).numpy().astype("<i8", copy=False).tobytes()
    vector = array.array("q", _exact_vector(value))  # out-of-int64 values raise OverflowError
    if sys.byteorder != "little":
        vector.byteswap()
    return vector.tobytes()


def _producer_bound_payload(value):
    """JSON binding of one multimodal value that names images by the producer's sha256.

    Only used where ``estimate_shard`` verifies ``image_hashes`` against the
    actual image bytes (it raises otherwise): a lazy payload whose producer
    estimate is a dict. Everything else, including legacy payloads without
    estimates, is bound in full exactly as ``input_digest`` does.
    """
    from slime.utils.mm_preprocess import ESTIMATE_KEY, LAZY_KEY
    if type(value) is dict and LAZY_KEY in value:
        payload = value[LAZY_KEY]
        if type(payload) is dict and type(payload.get(ESTIMATE_KEY)) is dict and type(payload.get("images")) is list:
            return {**value, LAZY_KEY: {**payload, "images": {"verified_image_hash_count": len(payload["images"])}}}
    return value


def input_fingerprint(shard):
    """Cheap exact binding of CPU-worker inputs for ``--mm-preprocess-identity-check exact``.

    sha256 over int64 token bytes, response lengths and every multimodal field,
    with base64 images represented by the producer's per-image sha256 (inside
    the hashed estimate). The worker's ``estimate_shard`` re-verifies those
    hashes against the images it received, so worker input == submitted input
    with the same collision bound as ``input_digest``, without re-hashing ~10 GB
    of base64 per step.
    """
    multimodal = shard.get("multimodal_train_inputs", [None] * len(shard["tokens"]))
    if not (len(multimodal) == len(shard["tokens"]) == len(shard["response_lengths"])):
        raise ValueError("pixel input lengths disagree")
    h = hashlib.sha256(b"slime-pixel-input-fingerprint-v1\0")
    h.update(json.dumps({"lengths": shard["response_lengths"],
                         "multimodal": [digest(_producer_bound_payload(v)) for v in multimodal]},
                        sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    for tokens in shard["tokens"]:
        raw = _token_bytes(tokens)
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def exact_shard_matches(snapshot, shard, start=0, end=None):
    """Exact per-shard commit check: ``input_digest`` equality, without hashing.

    ``snapshot`` is the private shard submitted for CPU preparation (validated
    token lists, int lengths, deep-copied payloads); ``shard`` is the committed
    (tensorized) rank shard and ``[start, end)`` the slice this ticket covers.
    """
    end = len(shard["tokens"]) if end is None else end
    tokens = shard["tokens"][start:end]
    lengths = shard["response_lengths"][start:end]
    # Same defaulting as input_digest: only an absent field means "all text-only".
    if "multimodal_train_inputs" in shard:
        multimodal = shard["multimodal_train_inputs"][start:end]
    else:
        multimodal = [None] * len(tokens)
    if not (len(multimodal) == len(tokens) == len(lengths)):
        raise ValueError("pixel input lengths disagree")
    expected = snapshot["tokens"]
    return (len(tokens) == len(expected)
            and json_equal(lengths, snapshot["response_lengths"])
            and all(map(same_token_vector, tokens, expected))
            and json_equal(multimodal, snapshot["multimodal_train_inputs"]))


@dataclass(frozen=True)
class PixelBatch:
    # Private deep copies: never point at mutable accepted Sample metadata.
    data: dict
    manifest: str
    # exact mode only: ordered identities retained for the commit-time equality check.
    identities: list | None = None
    identity_check: str = "digest"


def _identity(sample):
    md = sample.metadata or {}
    polar = md.get("polar", {})
    frontier = md.get("frontier_sampling", {})
    return [sample.group_index, sample.index, sample.rollout_id,
            frontier.get("task_id"), polar.get("session_id"), polar.get("trace_index")]


def _exact_pixel_batch(samples):
    """Same private copies as the digest snapshot, retained for exact comparison instead of hashed."""
    identities = []
    data = {k: [] for k in ("tokens", "response_lengths", "rollout_ids", "multimodal_train_inputs")}
    for sample in samples:
        identities.append(_identity(sample))
        data["tokens"].append(_exact_vector(sample.tokens))
        data["response_lengths"].append(int(sample.response_length))
        data["rollout_ids"].append(sample.rollout_id)
        data["multimodal_train_inputs"].append(copy.deepcopy(sample.multimodal_train_inputs))
    if not samples:
        raise ValueError("cannot prepare an empty pixel batch")
    # Descriptive only; equality is proved by verify_pixel_batch, never by this string.
    manifest = "exact:" + digest({"ordered_identities": identities, "lengths": data["response_lengths"],
                                  "token_counts": [len(v) for v in data["tokens"]]})
    return PixelBatch(data, manifest, identities, "exact")


def verify_pixel_batch(samples, batch):
    """Commit check for exact mode: True iff ``pixel_batch(samples)`` would reproduce the
    snapshot's digest manifest (same ordered identities, response lengths, token vectors
    and multimodal inputs), decided by strict structural equality instead of sha256."""
    if batch.identity_check != "exact" or batch.identities is None:
        raise ValueError("exact pixel identity check requires a retained snapshot")
    if not samples:
        raise ValueError("cannot prepare an empty pixel batch")
    data = batch.data
    if len(samples) != len(batch.identities):
        return False
    for i, sample in enumerate(samples):
        if (not json_equal(_identity(sample), batch.identities[i])
                or int(sample.response_length) != data["response_lengths"][i]
                or not same_token_vector(sample.tokens, data["tokens"][i])
                or not json_equal(sample.multimodal_train_inputs, data["multimodal_train_inputs"][i])):
            return False
    return True


def pixel_batch(samples, identity_check=None):
    if (identity_check or _IDENTITY_CHECK.get()) == "exact":
        return _exact_pixel_batch(samples)
    identities = []
    data = {k: [] for k in ("tokens", "response_lengths", "rollout_ids", "multimodal_train_inputs")}
    for sample in samples:
        md = sample.metadata or {}
        polar = md.get("polar", {})
        frontier = md.get("frontier_sampling", {})
        identities.append([sample.group_index, sample.index, sample.rollout_id,
                           frontier.get("task_id"), polar.get("session_id"), polar.get("trace_index")])
        data["tokens"].append(_vector(sample.tokens))
        data["response_lengths"].append(int(sample.response_length))
        data["rollout_ids"].append(sample.rollout_id)
        data["multimodal_train_inputs"].append(copy.deepcopy(sample.multimodal_train_inputs))
    if not samples:
        raise ValueError("cannot prepare an empty pixel batch")
    return PixelBatch(data, digest({"ordered_identities": identities, "inputs": input_digest(data)}))


class NextPixelSlot:
    """One cancellable opportunity, never a second consumer of rollout queues.

    snapshot and submit run on one owned thread. submit only dispatches CPU
    work and returns tickets; it must NOT wait for pixels or use mutable Samples.
    take joins this short dispatch path before ordinary generate consumes data.

    ``window`` bounds only how long the thread keeps polling for a ready
    snapshot after arm (None: ``timeout``, the original behaviour; inf: until
    the next take()/close() cancels). Joins in take()/close() always use ``timeout``.
    """
    def __init__(self, snapshot, submit, discard, timeout, emit=lambda *a, **k: None, window=None):
        self.snapshot, self.submit, self.discard = snapshot, submit, discard
        self.timeout, self._emit = timeout, emit
        self.window = window
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="next-cpu-pixels")
        self._lock = threading.Lock()
        self._slot = None
        self._closed = False

    def emit(self, event, rollout_id):
        try:
            self._emit(event, rollout_id)
        except Exception:
            logging.getLogger(__name__).exception("Pixel preparation telemetry failed")

    def arm(self, rollout_id):
        with self._lock:
            if self._closed:
                raise RuntimeError("pixel preparer is closed")
            if self._slot is not None:
                if self._slot[0] == rollout_id:
                    return
                raise RuntimeError("only one future pixel batch is allowed")
            cancel = threading.Event()
            self._slot = (rollout_id, cancel, self._pool.submit(self._prepare, rollout_id, cancel))
        self.emit("armed", rollout_id)

    def _prepare(self, rollout_id, cancel):
        deadline = time.monotonic() + (self.timeout if self.window is None else self.window)
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                batch = self.snapshot(rollout_id)
                if batch is not None:
                    if cancel.is_set():
                        return None
                    self.emit("snapshot_ready", rollout_id)
                    result = self.submit(rollout_id, batch)
                    self.emit("submitted", rollout_id)
                    return result
                cancel.wait(0.1)  # bounded local wait; never blocks a Ray RPC/control method
            return None
        except Exception as exc:
            # Do not fail the *current* update on speculative input errors.
            return exc

    def take(self, rollout_id):
        with self._lock:
            slot = self._slot
            if slot is None:
                return None
            if slot[0] != rollout_id:
                raise ValueError("out-of-order pixel preparation consumption")
            slot[1].set()
        # No receipt wait here: only finish snapshot/dispatch, so Samples cannot
        # race with generate's annotations. Retain slot on timeout for cleanup.
        result = slot[2].result(timeout=self.timeout)
        with self._lock:
            self._slot = None
        self.emit("taken" if result is not None else "miss", rollout_id)
        return result

    def close(self):
        with self._lock:
            self._closed = True
            slot = self._slot
            if slot is not None:
                slot[1].set()
        try:
            if slot is not None:
                result = slot[2].result(timeout=self.timeout)
                if result is not None and not isinstance(result, Exception):
                    self.discard(result)
                with self._lock:
                    self._slot = None
        except BaseException:
            # Retain the slot/credits for retry or fail-stop cleanup. Never
            # claim a timed-out producer was cancelled/terminated.
            self._pool.shutdown(wait=False, cancel_futures=True)
            raise
        self._pool.shutdown(wait=True)
