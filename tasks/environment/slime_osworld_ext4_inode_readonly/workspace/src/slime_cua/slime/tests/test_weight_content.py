import pytest
import torch
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

from slime.utils.tensor_backper import TensorBackuper
from slime.utils.weight_fingerprint import tensor_fingerprint, verify_manifests


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_manifest_is_byte_exact_and_checks_shape(dtype):
    x = torch.arange(6).to(dtype).reshape(2, 3)
    good = [tensor_fingerprint("weight", x)]
    assert verify_manifests(good, good)
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifests(good, [tensor_fingerprint("weight", x + 1)])
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifests(good, [tensor_fingerprint("weight", x.reshape(3, 2))])


def test_manifest_rejects_missing_and_duplicate_names():
    good = [tensor_fingerprint("weight", torch.tensor(1.0))]
    with pytest.raises(ValueError):
        verify_manifests(good, [])
    with pytest.raises(ValueError, match="Duplicate"):
        verify_manifests(good, good * 2)


def test_live_actor_content_guard_rejects_ref_even_if_tag_says_actor():
    x = torch.tensor([199.0])
    backup = TensorBackuper(lambda: [("weight", x)])
    # Avoid pinned CUDA allocation in this CPU-only test.
    backup._backups["actor"] = {"weight": x.clone()}
    report = backup.assert_matches("actor")
    assert report["status"] == "PASS" and report["bytes_compared"] == 4
    x.fill_(15000)
    with pytest.raises(RuntimeError, match="differs from actor"):
        backup.assert_matches("actor")


def test_live_guard_detects_missing_buffer():
    x = torch.tensor(199.0)
    backup = TensorBackuper(lambda: [("weight", x)])
    backup._backups["actor"] = {"weight": x.clone(), "missing": x.clone()}
    with pytest.raises(RuntimeError, match="Incomplete"):
        backup.assert_matches("actor")


def publication_guard(peer_failed=False):
    path = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/actor.py"
    cls = next(x for x in ast.parse(path.read_text()).body if isinstance(x, ast.ClassDef) and x.name == "MegatronTrainRayActor")
    method = copy.deepcopy(next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "_prepare_actor_weight_publication"))
    def gather(output, value, group):
        output[:] = [value, {"status": "FAILED"} if peer_failed else value]
    ns = {"dist": SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda group: 2, all_gather_object=gather),
          "get_gloo_group": lambda: "cpu"}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), "exec"), ns)
    return ns[method.name]


def test_publication_guard_restores_actor_and_checks_only_once(monkeypatch, tmp_path):
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(tmp_path / "events.jsonl"))
    calls = []
    actor = SimpleNamespace(args=SimpleNamespace(verify_initial_weight_content=True, start_rollout_id=200),
                            _active_model_tag="ref", _initial_actor_content_verified=False)
    actor._switch_model = lambda tag: (calls.append(tag), setattr(actor, "_active_model_tag", tag))
    actor.weights_backuper = SimpleNamespace(assert_matches=lambda tag: (calls.append("bytes"), {"tag": tag, "status": "PASS"})[1])
    guard = publication_guard()
    guard(actor)
    guard(actor)
    assert calls == ["actor", "bytes"]
    assert actor._initial_actor_content_verified


def test_publication_guard_fails_all_ranks_on_peer_mismatch(monkeypatch, tmp_path):
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(tmp_path / "events.jsonl"))
    actor = SimpleNamespace(args=SimpleNamespace(verify_initial_weight_content=True, start_rollout_id=200),
                            _active_model_tag="actor", _initial_actor_content_verified=False,
                            weights_backuper=SimpleNamespace(assert_matches=lambda tag: {"status": "PASS"}))
    with pytest.raises(RuntimeError, match="source content verification failed"):
        publication_guard(peer_failed=True)(actor)
    assert not actor._initial_actor_content_verified
