import hashlib
from types import SimpleNamespace

import pytest
import torch

from slime_cua.polar.ov2_weight_fingerprint import fingerprint_ov2_weights


def mapped(name):
    if name.startswith("model.visual."):
        name = name[len("model."):]
    if name.startswith("visual."):
        return name.replace(".self_attn.qkv.", ".attn.qkv_proj.")
    return name.replace("model.language_model.", "model.")


class ToyModel:
    def __init__(self):
        self.config = SimpleNamespace(text_config=SimpleNamespace(
            num_attention_heads=2, num_key_value_heads=1, head_dim=2, hidden_size=4))
        self.params = {
            "model.layers.0.self_attn.qkv_proj.weight": torch.arange(32).reshape(8, 4).bfloat16(),
            "model.layers.0.mlp.gate_up_proj.weight": torch.arange(48).reshape(12, 4).bfloat16(),
            "visual.encoder.layers.0.attn.qkv_proj.weight": torch.arange(24).reshape(6, 4).bfloat16(),
            "model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        }

    def named_parameters(self, remove_duplicate=False):
        return iter(self.params.items())


def expected(name, tensor):
    return {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def test_loaded_fused_weights_hash_in_original_hf_naming():
    model = ToyModel()
    qkv, gu, visual, norm = model.params.values()
    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": qkv[:4],
        "model.language_model.layers.0.self_attn.k_proj.weight": qkv[4:6],
        "model.language_model.layers.0.self_attn.v_proj.weight": qkv[6:],
        "model.language_model.layers.0.mlp.gate_proj.weight": gu[:6],
        "model.language_model.layers.0.mlp.up_proj.weight": gu[6:],
        "model.visual.encoder.layers.0.self_attn.qkv.weight": visual,
        "model.language_model.norm.weight": norm,
    }
    actual = fingerprint_ov2_weights(model, list(tensors), tp_size=1, map_name=mapped)
    assert actual == [expected(n, t) for n, t in tensors.items()]


def test_fingerprint_reads_live_contents_not_a_loader_receipt():
    model = ToyModel()
    name = "model.language_model.layers.0.self_attn.v_proj.weight"
    before = fingerprint_ov2_weights(model, [name], tp_size=1, map_name=mapped)
    model.params["model.layers.0.self_attn.qkv_proj.weight"][6, 2] += 1
    after = fingerprint_ov2_weights(model, [name], tp_size=1, map_name=mapped)
    assert before[0]["sha256"] != after[0]["sha256"]


@pytest.mark.parametrize("names,tp", [([], 1), (["model.norm.weight"] * 2, 1), (["model.norm.weight"], 2)])
def test_invalid_or_unsupported_request_fails_closed(names, tp):
    with pytest.raises(ValueError):
        fingerprint_ov2_weights(ToyModel(), names, tp_size=tp, map_name=mapped)
