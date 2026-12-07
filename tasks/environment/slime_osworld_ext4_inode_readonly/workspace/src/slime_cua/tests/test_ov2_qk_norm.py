from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from slime_cua.polar.ov2_qk_norm import FP32QKRMSNorm, configure_ov2_qk_rmsnorm


class FusedRMSNorm(nn.Module):
    # CPU stand-in for construction-contract tests; GPU tests use real Apex.
    __module__ = "aiak_training_llm.models.custom.common.local_norm"

    def __init__(self, size=128, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=dtype, device=device))
        self.weight.sequence_parallel = True
        self.weight.custom_preserved_flag = "keep"
        self.sequence_parallel = True
        self.normalized_shape = (size,)
        self.eps = 1e-6
        self.elementwise_affine = True
        self.config = SimpleNamespace(normalization="RMSNorm")

    def forward(self, x):
        z = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.weight


def make_model(n=2):
    model = nn.Module()
    model.add_decoder = True
    model.language_model = nn.Module()
    model.language_model.decoder = nn.Module()
    model.language_model.decoder.layers = nn.ModuleList()
    for _ in range(n):
        layer = nn.Module()
        layer.self_attention = nn.Module()
        layer.self_attention.q_layernorm = FusedRMSNorm()
        layer.self_attention.k_layernorm = FusedRMSNorm()
        layer.self_attention.linear_qkv = nn.Linear(128, 128)
        layer.mlp = nn.Linear(128, 128)
        model.language_model.decoder.layers.append(layer)
    model.language_model.decoder.final_layernorm = FusedRMSNorm()
    model.vision_model = FusedRMSNorm()
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(4, 128), (3, 1, 8, 128), (0, 128)])
def test_one_round_formula_and_shape(dtype, shape):
    old = FusedRMSNorm(dtype=dtype)
    with torch.no_grad():
        old.weight.copy_(torch.linspace(.3, 2.7, 128).to(dtype))
    new = FP32QKRMSNorm(old)
    x = torch.randn(shape, dtype=dtype)
    y = new(x)
    xf = x.float()
    expected = (xf / torch.sqrt(xf.square().mean(-1, keepdim=True) + old.eps) * old.weight.float()).to(dtype)
    assert y.shape == x.shape and y.dtype == x.dtype
    torch.testing.assert_close(y, expected, rtol=1e-5 if dtype == torch.float32 else .01, atol=1e-6)


def test_not_the_old_double_round_formula():
    torch.manual_seed(7)
    old = FusedRMSNorm(dtype=torch.bfloat16)
    with torch.no_grad():
        old.weight.copy_(torch.rand(128).add(.2))
    x = torch.randn(1024, 128, dtype=torch.bfloat16)
    y = FP32QKRMSNorm(old)(x)
    xf = x.float()
    expected = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + old.eps) * old.weight.float()).to(x.dtype)
    assert torch.equal(y, expected)
    assert (y != old(x)).sum() > x.numel() // 10


@pytest.mark.parametrize("scale", [0., 1e-5, 1., 1e3])
def test_fp32_gradients_against_fp64_analytic_formula(scale):
    torch.manual_seed(12)
    old = FusedRMSNorm(size=16)
    with torch.no_grad():
        old.weight.copy_(torch.rand(16).add(.5))
    model = FP32QKRMSNorm(old)
    x = (torch.randn(3, 2, 16) * scale).requires_grad_()
    upstream = torch.randn_like(x)
    (model(x) * upstream).sum().backward()
    xd, gd, wd = x.detach().double(), upstream.double(), old.weight.detach().double()
    inv = torch.rsqrt(xd.square().mean(-1, keepdim=True) + old.eps)
    a = gd * wd
    dx = a * inv - xd * inv.pow(3) * (a * xd).mean(-1, keepdim=True)
    dw = (gd * xd * inv).sum((0, 1))
    torch.testing.assert_close(x.grad, dx.float(), rtol=5e-5, atol=3e-4 if scale == 0 else 2e-6)
    torch.testing.assert_close(old.weight.grad, dw.float(), rtol=5e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_noncontiguous_backward_and_parameter_identity(dtype):
    old = FusedRMSNorm(size=16, dtype=dtype).eval()
    old.weight.requires_grad_(False)
    new = FP32QKRMSNorm(old)
    assert new.weight is old.weight and new.config is old.config
    assert new.weight.sequence_parallel and new.weight.custom_preserved_flag == "keep"
    assert not new.training and not new.weight.requires_grad
    x = torch.randn(4, 3, 16, dtype=dtype).transpose(0, 1).requires_grad_()
    new(x).float().square().sum().backward()
    assert x.grad.dtype == dtype and torch.isfinite(x.grad).all()


def test_cpu_autocast_does_not_lower_internal_precision():
    old = FusedRMSNorm(dtype=torch.bfloat16)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    new = FP32QKRMSNorm(old)
    expected = new(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(new(x), expected)


def test_state_dict_roundtrip_both_directions():
    old = FusedRMSNorm()
    with torch.no_grad():
        old.weight.uniform_(-1, 2)
    new = FP32QKRMSNorm(FusedRMSNorm())
    new.load_state_dict(old.state_dict(), strict=True)
    another = FusedRMSNorm()
    another.load_state_dict(new.state_dict(), strict=True)
    assert list(new.state_dict()) == ["weight"]
    assert torch.equal(new.weight, old.weight) and torch.equal(another.weight, old.weight)


def test_meta_construction_does_not_allocate_or_initialize():
    old = FusedRMSNorm(device="meta")
    new = FP32QKRMSNorm(old)
    assert new.weight is old.weight and new.weight.is_meta


def test_installer_only_replaces_language_qk_and_is_idempotent():
    model = make_model()
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())
    state = {k: v.clone() for k, v in model.state_dict().items()}
    assert configure_ov2_qk_rmsnorm(model, "fp32") == 4
    assert configure_ov2_qk_rmsnorm(model, "fp32") == 4
    assert model.ov2_qk_rmsnorm_mode == "fp32"
    assert list(model.state_dict()) == list(state)
    for k, p in model.named_parameters():
        assert p is params[k] and torch.equal(p, state[k])
    for k, m in model.named_modules():
        if k.endswith(("self_attention.q_layernorm", "self_attention.k_layernorm")):
            assert type(m) is FP32QKRMSNorm and m is not modules[k]
        else:
            assert m is modules[k]


def test_legacy_preserves_modules():
    model = make_model()
    before = dict(model.named_modules())
    assert configure_ov2_qk_rmsnorm(model, "legacy") == 4
    assert dict(model.named_modules()) == before


def test_invalid_late_layer_is_atomic():
    model = make_model()
    model.language_model.decoder.layers[1].self_attention.k_layernorm = nn.LayerNorm(128)
    before = dict(model.named_modules())
    with pytest.raises(TypeError, match="Unexpected"):
        configure_ov2_qk_rmsnorm(model, "fp32")
    assert dict(model.named_modules()) == before


def test_installed_mode_cannot_change():
    model = make_model()
    configure_ov2_qk_rmsnorm(model, "fp32")
    with pytest.raises(ValueError, match="existing model"):
        configure_ov2_qk_rmsnorm(model, "legacy")


@pytest.mark.parametrize("mode", [None, "FP32", "", "fused"])
def test_invalid_mode(mode):
    with pytest.raises(ValueError, match="Unknown"):
        configure_ov2_qk_rmsnorm(make_model(), mode)


def test_encoder_only_explicitly_has_zero_qk():
    model = SimpleNamespace(language_model=None, add_decoder=False)
    assert configure_ov2_qk_rmsnorm(model, "fp32") == 0
    assert model.ov2_qk_rmsnorm_count == 0


@pytest.mark.parametrize("model", [SimpleNamespace(), SimpleNamespace(language_model=None, add_decoder=True)])
def test_missing_decoder_fails(model):
    with pytest.raises(ValueError):
        configure_ov2_qk_rmsnorm(model, "fp32")


def test_empty_decoder_fails():
    with pytest.raises(ValueError, match="no layers"):
        configure_ov2_qk_rmsnorm(make_model(0), "fp32")


@pytest.mark.parametrize("eps", [0., -1., float("nan"), float("inf")])
def test_invalid_epsilon(eps):
    old = FusedRMSNorm()
    old.eps = eps
    with pytest.raises(ValueError, match="epsilon"):
        FP32QKRMSNorm(old)


def test_extra_state_is_not_dropped():
    old = FusedRMSNorm()
    old.register_buffer("extra", torch.ones(1))
    with pytest.raises(ValueError, match="state"):
        FP32QKRMSNorm(old)


def test_input_contract():
    norm = FP32QKRMSNorm(FusedRMSNorm())
    with pytest.raises(ValueError, match="head dimension"):
        norm(torch.ones(2, 64))
    with pytest.raises(TypeError, match="activations"):
        norm(torch.ones(2, 128, dtype=torch.int64))


@pytest.mark.parametrize("mode", [None, "fp32", "legacy"])
def test_actual_provider_installs_default_or_selected_mode(monkeypatch, mode):
    from slime_cua.polar.ov2_slime import ov2_model_provider
    model = make_model()
    provider = ModuleType("aiak_training_llm.models.llava_onevision2.llava_onevision2_provider")
    provider.llavaov_2_model_provider = lambda **kw: model
    args = SimpleNamespace() if mode is None else SimpleNamespace(ov2_qk_rmsnorm=mode)
    provider.get_args = lambda: args
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    assert ov2_model_provider() is model
    assert model.ov2_qk_rmsnorm_mode == (mode or "fp32")
    assert isinstance(model.language_model.decoder.layers[0].self_attention.q_layernorm, FP32QKRMSNorm) == (mode != "legacy")
