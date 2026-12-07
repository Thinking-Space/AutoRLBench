"""--mm-preprocess-identity-check exact: strict retained-snapshot equality instead of full hashing.

CPU-only; Ray is mocked like tests/test_early_mm_manager.py and never started.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import OrderedDict
from types import SimpleNamespace as NS

import pytest
import torch

from mm_speedup_helpers import (  # noqa: F401  (fixtures)
    assert_bitwise_equal, make_manager, make_samples, make_worker, mm_env, prohibit_ray_start, CountingLedger,
)
from slime.ray import mm_preprocess as runtime
from slime.utils import early_mm
from slime.utils.early_mm import (
    digest, identity_check_mode, input_digest, input_fingerprint, json_equal, pixel_batch, verify_pixel_batch,
)
from slime.utils.mm_preprocess import ESTIMATE_KEY, LAZY_KEY, shard_key, validate_options


@pytest.fixture(autouse=True)
def _no_ray(prohibit_ray_start):
    yield


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class _Str(str):
    pass


class _Int(int):
    pass


JSON_CASES = [
    (1, 1), (1, 1.0), (1, True), (True, True), (False, 0), (None, None), (None, False), (0.0, -0.0), (0.5, 0.5),
    ("a", "a"), ("a", "b"), ("1", 1), ([1, 2], (1, 2)), ([1, [2]], [1, (2,)]), ([1], [1, 2]), ({}, []),
    ({"a": 1}, {"a": 1}), ({"a": 1}, {"a": 1.0}), ({"a": 1, "b": 2}, {"b": 2, "a": 1}), ({"a": 1}, {"b": 1}),
    ({"a": [1, {"b": "x"}]}, {"a": (1, {"b": "x"})}), ({1: "a"}, {"1": "a"}), ({"1": "a"}, {"1": "a"}),
    (_Str("s"), "s"), (_Int(3), 3), (OrderedDict(a=1), {"a": 1}), (10**30, 10**30), (1e16, 10**16),
    ([None, True, 1, 1.5, "x"], [None, True, 1, 1.5, "x"]), ([None, True], [None, 1]),
]


@pytest.mark.parametrize("a,b", JSON_CASES)
def test_json_equal_is_exactly_canonical_json_equality(a, b):
    assert json_equal(a, b) == (_json(a) == _json(b))
    assert json_equal(b, a) == (_json(a) == _json(b))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_json_equal_rejects_non_finite_like_digest(bad):
    with pytest.raises(ValueError):
        digest([bad])
    with pytest.raises(ValueError):
        json_equal([bad], [bad])


def test_json_equal_raises_like_digest_for_unserializable():
    marker = object()
    with pytest.raises(TypeError):
        digest({"a": marker})
    with pytest.raises(TypeError):
        json_equal({"a": marker}, {"a": marker})  # identical object: still not JSON, so not "equal"


def _batch(samples, mode):
    with identity_check_mode(mode):
        return pixel_batch(samples)


def test_default_pixel_batch_is_the_legacy_digest(mm_env):
    samples = make_samples(3)
    batch = pixel_batch(samples)
    identities = [[s.group_index, s.index, s.rollout_id, s.metadata["frontier_sampling"]["task_id"],
                   s.metadata["polar"]["session_id"], s.metadata["polar"]["trace_index"]] for s in samples]
    assert batch.manifest == digest({"ordered_identities": identities, "inputs": input_digest(batch.data)})
    assert batch.identity_check == "digest" and batch.identities is None
    assert pixel_batch(samples, identity_check="digest").manifest == batch.manifest


def test_exact_snapshot_has_same_private_copies_without_hashing(mm_env, monkeypatch):
    samples = make_samples(3)
    legacy = pixel_batch(samples)
    monkeypatch.setattr(early_mm, "input_digest", lambda *_: pytest.fail("exact snapshot must not hash inputs"))
    exact = _batch(samples, "exact")
    assert exact.identity_check == "exact" and exact.manifest.startswith("exact:")
    assert_bitwise_equal(exact.data, legacy.data)
    samples[0].tokens[0] = 999
    samples[0].multimodal_train_inputs[LAZY_KEY]["images"].append("new")
    assert exact.data["tokens"][0][0] == 101 and len(exact.data["multimodal_train_inputs"][0][LAZY_KEY]["images"]) == 1
    assert verify_pixel_batch(make_samples(3), exact)


MUTATIONS = {
    "image": lambda ss: ss[0].multimodal_train_inputs[LAZY_KEY]["images"].__setitem__(0, "other"),
    "image_count": lambda ss: ss[1].multimodal_train_inputs[LAZY_KEY]["images"].append("extra"),
    "prompt": lambda ss: ss[0].multimodal_train_inputs[LAZY_KEY].__setitem__("prompt_text", "changed"),
    "estimate": lambda ss: ss[0].multimodal_train_inputs[LAZY_KEY][ESTIMATE_KEY].__setitem__("output_bytes", 1),
    "tokens": lambda ss: ss[0].tokens.__setitem__(0, 42),
    "token_float": lambda ss: ss[0].tokens.__setitem__(2, float(ss[0].tokens[2])),
    "token_len": lambda ss: ss[0].tokens.append(7),
    "length": lambda ss: setattr(ss[0], "response_length", 1),
    "session": lambda ss: ss[0].metadata["polar"].__setitem__("session_id", "other"),
    "trace": lambda ss: ss[0].metadata["polar"].__setitem__("trace_index", 9),
    "task": lambda ss: ss[0].metadata["frontier_sampling"].__setitem__("task_id", "other"),
    "group_float": lambda ss: setattr(ss[0], "group_index", float(ss[0].group_index)),
    "rollout_id": lambda ss: setattr(ss[0], "rollout_id", 77),
    "order": lambda ss: ss.reverse(),
    "dropped": lambda ss: ss.pop(),
    "mm_removed": lambda ss: setattr(ss[0], "multimodal_train_inputs", None),
    # Ignored by both checks (not part of the identity/input contract):
    "annotation": lambda ss: ss[0].metadata["polar"].__setitem__("policy_staleness", 4),
    "reward": lambda ss: setattr(ss[0], "reward", 5.0),
    "tokens_rebuilt": lambda ss: setattr(ss[0], "tokens", [int(str(t)) for t in ss[0].tokens]),
    "tokens_tuple": lambda ss: setattr(ss[0], "tokens", tuple(ss[0].tokens)),
    "tokens_tensor": lambda ss: setattr(ss[0], "tokens", torch.tensor(ss[0].tokens)),
    "length_float": lambda ss: setattr(ss[0], "response_length", 2.0),  # int()-coerced in both modes
    "images_tuple": lambda ss: ss[0].multimodal_train_inputs[LAZY_KEY].__setitem__(
        "images", tuple(ss[0].multimodal_train_inputs[LAZY_KEY]["images"])),
}


@pytest.mark.parametrize("change", sorted(MUTATIONS))
def test_exact_commit_check_agrees_with_digest_manifest(mm_env, change):
    """Exact mode accepts exactly the batches the digest manifest accepts (minus hash collisions)."""
    snapshot = make_samples(4)
    digest_manifest, exact = pixel_batch(snapshot).manifest, _batch(snapshot, "exact")
    accepted = copy.deepcopy(snapshot)
    MUTATIONS[change](accepted)
    try:
        digest_ok = pixel_batch(accepted).manifest == digest_manifest
    except ValueError:
        digest_ok = None  # digest mode fails closed (e.g. invalid token vector)
    if digest_ok is None:
        with pytest.raises(ValueError):
            verify_pixel_batch(accepted, exact)
    else:
        assert verify_pixel_batch(accepted, exact) == digest_ok
    expected_equal = change in {"annotation", "reward", "tokens_rebuilt", "tokens_tuple", "tokens_tensor",
                                "length_float", "images_tuple"}
    assert bool(digest_ok) == expected_equal


def test_verify_requires_retained_exact_snapshot(mm_env):
    with pytest.raises(ValueError, match="retained snapshot"):
        verify_pixel_batch(make_samples(1), pixel_batch(make_samples(1)))
    with pytest.raises(ValueError, match="empty"):
        verify_pixel_batch([], _batch(make_samples(1), "exact"))


def _shard(samples, contract_mode="exact"):
    data = _batch(samples, "exact").data
    shard = {"partition": list(range(len(samples)))}
    for key in ("tokens", "response_lengths", "multimodal_train_inputs"):
        shard[key] = data[key]
    shard["_pixel_contract"] = {"nonce": "n", "manifest": "m", "plan": "p", "identity_check": contract_mode}
    return shard


def test_fingerprint_binds_every_input_and_uses_producer_image_hashes(mm_env, monkeypatch):
    shard = _shard(make_samples(3))
    base = input_fingerprint(shard)
    assert base == input_fingerprint(copy.deepcopy(shard))
    tensor_tokens = dict(shard, tokens=[torch.tensor(t) for t in shard["tokens"]])
    assert input_fingerprint(tensor_tokens) == base  # same int64 token binding as lists (like input_digest)
    for mutate in [
        lambda s: s["tokens"][0].__setitem__(0, 7),
        lambda s: s["tokens"][1].append(1),
        lambda s: s["response_lengths"].__setitem__(0, 1),
        lambda s: s["multimodal_train_inputs"][0][LAZY_KEY].__setitem__("prompt_text", "x"),
        lambda s: s["multimodal_train_inputs"][0][LAZY_KEY][ESTIMATE_KEY]["image_hashes"].__setitem__(0, "0" * 64),
        lambda s: s["multimodal_train_inputs"][2][LAZY_KEY]["images"].append("more"),
        lambda s: s["multimodal_train_inputs"].reverse(),
    ]:
        changed = copy.deepcopy(shard)
        mutate(changed)
        assert input_fingerprint(changed) != base
    with pytest.raises(ValueError):
        input_fingerprint(dict(shard, tokens=[[1.0, 2]] + shard["tokens"][1:]))
    # Images are named by the producer hash (verified by estimate_shard), never hashed or JSON-encoded here.
    big = copy.deepcopy(shard)
    big["multimodal_train_inputs"][0][LAZY_KEY]["images"][0] = "y" * 200_000
    real = early_mm.hashlib.sha256
    monkeypatch.setattr(early_mm.hashlib, "sha256", lambda data=b"": _SmallOnly(real, data))
    assert input_fingerprint(big) == base


class _SmallOnly:
    def __init__(self, real, data):
        self.h = real()
        self.update(data)

    def update(self, data):
        assert len(data) < 50_000, "fingerprint must not hash base64 images"
        self.h.update(data)

    def hexdigest(self):
        return self.h.hexdigest()


@pytest.mark.parametrize("bad", [True, 1.0])
def test_token_type_drift_fails_closed_in_both_modes(mm_env, bad):
    snapshot = make_samples(2)
    snapshot[0].tokens[2] = 1
    digest_manifest, exact = pixel_batch(snapshot).manifest, _batch(snapshot, "exact")
    accepted = copy.deepcopy(snapshot)
    accepted[0].tokens[2] = bad  # == 1 in Python, but not an exact int token
    with pytest.raises(ValueError):
        pixel_batch(accepted)
    with pytest.raises(ValueError):
        verify_pixel_batch(accepted, exact)
    assert digest_manifest


def test_fingerprint_hashes_legacy_payloads_in_full(mm_env):
    shard = _shard(make_samples(2))
    for value in shard["multimodal_train_inputs"]:
        del value[LAZY_KEY][ESTIMATE_KEY]
    base = input_fingerprint(shard)
    shard["multimodal_train_inputs"][0][LAZY_KEY]["images"][0] += "changed"
    assert input_fingerprint(shard) != base  # no producer hash to rely on: images are bound directly


def test_worker_rejects_changed_images_through_producer_hashes(mm_env, monkeypatch):
    spec = mm_env
    ledger = CountingLedger(10**9)
    w = make_worker(monkeypatch, spec, ledger)
    shard = _shard(make_samples(2))
    key = shard_key("run", 2, 0, shard)
    assert "pixel_input_fingerprint" in key and "pixel_input_digest" not in key
    tampered = copy.deepcopy(shard)
    tampered["multimodal_train_inputs"][0][LAZY_KEY]["images"][0] = "other-bytes"
    assert shard_key("run", 2, 0, tampered) == key  # fingerprint names images by producer hash...
    with pytest.raises(ValueError, match="image content does not match"):
        w.prepare(tampered, key, "lease")  # ...which the worker re-verifies against the bytes it got
    other = copy.deepcopy(shard)
    other["tokens"][0][-1] = 1
    with pytest.raises(ValueError, match="identity mismatch"):
        w.prepare(other, key, "lease")
    assert ledger.value.stats()["reserved"] == 0
    result, receipt = w.prepare(copy.deepcopy(shard), key, "lease")
    assert receipt["status"] == "prepared" and result["_pixel_key"] == key


def test_digest_contract_key_is_unchanged(mm_env):
    shard = _shard(make_samples(2), contract_mode=None)
    shard["_pixel_contract"] = {"nonce": "n", "manifest": "m", "plan": "p"}
    key = shard_key("run", 2, 0, shard)
    assert list(key) == ["run_id", "rollout_id", "dp_rank", "partition_digest", "sample_count",
                         "pixel_contract", "pixel_input_digest"]
    assert key["pixel_input_digest"] == input_digest(shard)


def _prepared(monkeypatch, spec, samples, mode="exact"):
    manager, ledger = make_manager(monkeypatch, spec, samples, identity_check=mode)
    prepared = manager._prepare_pixel_batch(2, _batch(samples, mode))
    manager._early_pixels = NS(take=lambda i: prepared)
    return manager, ledger, prepared


def test_exact_generate_is_bitwise_equal_to_digest_and_miss_paths(mm_env, monkeypatch):
    from slime.utils.data import process_rollout_data
    spec, samples = mm_env, make_samples(6)
    miss, miss_ledger = make_manager(monkeypatch, spec, samples)
    miss_refs = miss.generate(2)
    miss_data = [process_rollout_data(miss_refs, r, 2) for r in range(2)]
    runtime.release_prepared_shards(miss_refs, 1)
    outputs = {}
    for mode in ("digest", "exact"):
        manager, ledger, prepared = _prepared(monkeypatch, spec, samples, mode)
        assert ("batch" in prepared) == (mode == "exact")
        refs = manager.generate(2)
        runtime.wait_prepared_shards(refs, 2, 1, "run")
        outputs[mode] = [process_rollout_data(refs, r, 2) for r in range(2)]
        runtime.release_prepared_shards(refs, 1)
        assert ledger.value.stats()["reserved"] == 0
        assert all(t.snapshot is None for t in prepared["tickets"]) and "batch" not in prepared
    assert_bitwise_equal(outputs["exact"], outputs["digest"])
    assert_bitwise_equal(outputs["exact"], miss_data, key_order=False)


def test_exact_mode_never_hashes_full_inputs(mm_env, monkeypatch):
    """Snapshot, submit key, worker key check, commit and bind: no input_digest/digest manifest pass."""
    from slime.utils.data import process_rollout_data
    spec, samples = mm_env, make_samples(4)
    monkeypatch.setattr(early_mm, "input_digest", lambda *_: pytest.fail("full input digest in exact mode"))
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    assert all("pixel_input_fingerprint" in t.key for t in prepared["tickets"])
    monkeypatch.setattr(early_mm, "pixel_batch", lambda *_: pytest.fail("digest manifest in exact mode"))
    refs = manager.generate(2)
    runtime.wait_prepared_shards(refs, 2, 1, "run")
    assert all(process_rollout_data(refs, r, 2)["multimodal_train_inputs"] for r in range(2))
    runtime.release_prepared_shards(refs, 1)


@pytest.mark.parametrize("change", ["image", "tokens", "length", "session", "order", "prompt"])
def test_exact_commit_mismatch_fails_closed_and_drains(mm_env, monkeypatch, change):
    spec, samples = mm_env, make_samples(4)
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    accepted = copy.deepcopy(samples)
    {"image": MUTATIONS["image"], "tokens": MUTATIONS["tokens"], "length": MUTATIONS["length"],
     "session": MUTATIONS["session"], "order": MUTATIONS["order"], "prompt": MUTATIONS["prompt"]}[change](accepted)
    manager.samples = accepted
    with pytest.raises(ValueError, match="do not match accepted batch manifest"):
        manager.generate(2)
    assert ledger.value.stats()["reserved"] == 0
    assert all(t.released and t.snapshot is None for t in prepared["tickets"])
    assert sorted(ledger.successful_releases()) == sorted(t.lease for t in prepared["tickets"])


def test_exact_commit_without_retained_snapshot_fails_closed(mm_env, monkeypatch):
    spec, samples = mm_env, make_samples(4)
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    del prepared["batch"]
    with pytest.raises(ValueError, match="do not match accepted batch manifest"):
        manager.generate(2)
    assert ledger.value.stats()["reserved"] == 0


@pytest.mark.parametrize("change", ["image", "tokens", "partition", "response_length", "prompt", "snapshot_gone"])
def test_exact_bind_mismatch_fails_closed(mm_env, monkeypatch, change):
    spec, samples = mm_env, make_samples(2)
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    ticket = prepared["tickets"][0]
    shard = {k: copy.deepcopy(v) for k, v in ticket.snapshot.items()}
    shard["tokens"] = [torch.tensor(t) for t in shard["tokens"]]  # committed shards are tensorized
    assert early_mm.exact_shard_matches(ticket.snapshot, shard)
    if change == "image":
        shard["multimodal_train_inputs"][0][LAZY_KEY]["images"][0] += "x"
    if change == "tokens":
        shard["tokens"][0][0] = 42
    if change == "partition":
        shard["partition"] = [p + 1 for p in shard["partition"]]
    if change == "response_length":
        shard["response_lengths"] = [3] * len(shard["response_lengths"])
    if change == "prompt":
        shard["multimodal_train_inputs"][0][LAZY_KEY]["prompt_text"] = "p"
    if change == "snapshot_gone":
        ticket.snapshot = None
    with pytest.raises(ValueError, match="does not match committed inputs"):
        runtime.bind_pixels(ticket, shard)
    runtime.discard_pixel_tickets(prepared["tickets"], 1)
    assert ledger.value.stats()["reserved"] == 0 and all(t.snapshot is None for t in prepared["tickets"])


def test_exact_bind_matches_tensorized_committed_shard_and_releases_snapshot(mm_env, monkeypatch):
    spec, samples = mm_env, make_samples(2)
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    ticket = prepared["tickets"][0]
    shard = dict(ticket.snapshot, tokens=[torch.tensor(t) for t in ticket.snapshot["tokens"]],
                 rewards=[0.0] * len(ticket.snapshot["tokens"]))
    box = runtime.bind_pixels(ticket, shard)
    assert isinstance(box, runtime.BoundPixelBox) and ticket.bound and ticket.snapshot is None
    runtime.discard_pixel_tickets(prepared["tickets"], 1)
    assert ledger.value.stats()["reserved"] == 0


def test_exact_text_only_batch_binds_like_digest(mm_env, monkeypatch):
    from slime.utils.data import process_rollout_data
    spec, samples = mm_env, make_samples(4, text=True)
    manager, ledger, prepared = _prepared(monkeypatch, spec, samples)
    refs = manager.generate(2)
    runtime.wait_prepared_shards(refs, 2, 1, "run")
    assert all("multimodal_train_inputs" not in process_rollout_data(refs, r, 2) for r in range(2))
    runtime.release_prepared_shards(refs, 1)
    assert ledger.value.stats()["reserved"] == 0


def test_exact_retained_snapshot_released_on_slot_close(mm_env, monkeypatch):
    spec, samples = mm_env, make_samples(4)
    manager, ledger = make_manager(monkeypatch, spec, samples, identity_check="exact")
    prepared = manager._prepare_pixel_batch(2, _batch(samples, "exact"))
    assert all(t.snapshot is not None for t in prepared["tickets"])
    manager._discard_pixel_batch(prepared)
    assert "batch" not in prepared and all(t.snapshot is None and t.released for t in prepared["tickets"])
    assert ledger.value.stats()["reserved"] == 0


def test_exact_snapshot_lambda_scopes_mode_to_the_hook(mm_env, monkeypatch):
    spec, samples = mm_env, make_samples(2)
    manager, _ = make_manager(monkeypatch, spec, samples, identity_check="exact")
    manager.data_source = object()
    seen = []
    def hook(args, rollout_id, data_source):
        batch = pixel_batch(samples)  # the plugin's one-argument call site
        seen.append(batch.identity_check)
        return batch
    assert manager._snapshot_pixel_batch(hook, 3, "exact").identity_check == "exact"
    assert manager._snapshot_pixel_batch(hook, 3, "digest").identity_check == "digest"
    assert pixel_batch(samples).identity_check == "digest"  # nothing leaks outside the hook
    assert seen == ["exact", "digest"] and manager._early_snapshot_ms[0] == 3


def test_identity_check_flag_defaults_to_digest(monkeypatch):
    from test_megatron_argument_validation import load_slime_arguments_module
    parser = argparse.ArgumentParser()
    load_slime_arguments_module(monkeypatch).get_slime_extra_args_provider()(parser)
    assert parser.parse_args(["--rollout-batch-size", "1"]).mm_preprocess_identity_check == "digest"
    assert parser.parse_args(["--rollout-batch-size", "1", "--mm-preprocess-identity-check", "exact"]
                             ).mm_preprocess_identity_check == "exact"
    with pytest.raises(SystemExit):
        parser.parse_args(["--rollout-batch-size", "1", "--mm-preprocess-identity-check", "fast"])
    base = dict(mm_preprocess_mode="node-prefetch", mm_preprocess_max_bytes_per_node=1)
    for ok in ("digest", "exact"):
        validate_options(NS(**base, mm_preprocess_identity_check=ok))
    with pytest.raises(ValueError, match="identity check"):
        validate_options(NS(**base, mm_preprocess_identity_check="fast"))
