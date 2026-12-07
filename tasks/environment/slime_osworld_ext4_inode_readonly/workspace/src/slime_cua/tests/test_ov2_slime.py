from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from slime_cua.polar.ov2_slime import (
    _cast_ov2_images_to_projection_dtype,
    _external_engine_gpu_count,
    _get_ov2_train_function,
    _install_missing_aiak_accelerator_stub,
    add_ov2_slime_arguments,
    _reshape_ov2_patch_embedding_for_hf,
    apply_ov2_runtime_arguments,
    convert_ov2_megatron_param_to_hf,
    ov2_model_provider,
)


ARGS = SimpleNamespace(
    hidden_size=8,
    num_attention_heads=4,
    num_query_groups=2,
    kv_channels=2,
)


def test_ov2_images_match_vision_projection_dtype() -> None:
    model = SimpleNamespace(
        vision_model=SimpleNamespace(
            patch_embed=SimpleNamespace(
                proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
            )
        )
    )
    images = torch.ones((2, 3), dtype=torch.float32)

    converted = _cast_ov2_images_to_projection_dtype(model, images)

    assert converted.dtype == torch.bfloat16
    assert torch.equal(converted.float(), images)


def test_ov2_nonfloating_images_are_not_cast() -> None:
    model = SimpleNamespace(
        vision_model=SimpleNamespace(
            patch_embed=SimpleNamespace(
                proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
            )
        )
    )
    images = torch.ones((2, 3), dtype=torch.int64)

    assert _cast_ov2_images_to_projection_dtype(model, images) is images


def _install_fake_ov2_provider(monkeypatch, model) -> None:
    import sys
    from types import ModuleType

    provider = ModuleType(
        "aiak_training_llm.models.llava_onevision2.llava_onevision2_provider"
    )
    provider.llavaov_2_model_provider = lambda **_kwargs: model
    provider.get_args = lambda: SimpleNamespace(ov2_qk_rmsnorm="legacy")
    # These tests exercise the forward adapter, not Q/K norm construction.
    model.language_model = None
    model.add_decoder = False
    monkeypatch.setitem(
        sys.modules,
        "aiak_training_llm.models.llava_onevision2.llava_onevision2_provider",
        provider,
    )


def test_ov2_model_provider_supplies_none_grid_for_text_only(monkeypatch) -> None:
    calls = []

    class FakeModel:
        def forward(self, **kwargs):
            calls.append(kwargs)
            return "ok"

    _install_fake_ov2_provider(monkeypatch, FakeModel())
    model = ov2_model_provider()
    input_ids = torch.ones(2)

    assert model.forward(input_ids=input_ids, attn_mask_type="causal") == "ok"
    assert len(calls) == 1
    assert calls[0]["images"] is None
    assert calls[0]["image_grid_thw"] is None
    assert calls[0]["input_ids"] is input_ids
    assert calls[0]["attn_mask_type"] == "causal"


def test_ov2_model_provider_rejects_image_without_grid(monkeypatch) -> None:
    class FakeModel:
        vision_model = SimpleNamespace(
            patch_embed=SimpleNamespace(
                proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32))
            )
        )

        def forward(self, **kwargs):
            return kwargs

    _install_fake_ov2_provider(monkeypatch, FakeModel())
    model = ov2_model_provider()

    with pytest.raises(ValueError, match="requires image_grid_thw"):
        model.forward(images=torch.ones(2), attn_mask_type="causal")


@pytest.mark.parametrize(
    ("mcore", "hf"),
    [
        (
            "module.module.language_model.embedding.word_embeddings.weight",
            "model.embed_tokens.weight",
        ),
        ("module.language_model.output_layer.weight", "lm_head.weight"),
        (
            "language_model.decoder.layers.7.self_attention.linear_proj.weight",
            "model.layers.7.self_attn.o_proj.weight",
        ),
        (
            "vision_model.decoder.layers.4.self_attention.linear_qkv.layer_norm_bias",
            "visual.encoder.layers.4.layer_norm1.bias",
        ),
        (
            "vision_model.decoder.layers.4.mlp.linear_fc1.layer_norm_weight",
            "visual.encoder.layers.4.layer_norm2.weight",
        ),
        ("adapter.linear_fc2.bias", "visual.merger.mlp.2.bias"),
    ],
)
def test_direct_ov2_parameter_names(mcore: str, hf: str) -> None:
    tensor = torch.zeros(1)
    assert convert_ov2_megatron_param_to_hf(ARGS, mcore, tensor) == [(hf, tensor)]


def test_language_qkv_is_split_in_grouped_query_order() -> None:
    tensor = torch.arange(128).reshape(16, 8)
    converted = convert_ov2_megatron_param_to_hf(
        ARGS,
        "language_model.decoder.layers.2.self_attention.linear_qkv.weight",
        tensor,
    )
    assert [name for name, _ in converted] == [
        "model.layers.2.self_attn.q_proj.weight",
        "model.layers.2.self_attn.k_proj.weight",
        "model.layers.2.self_attn.v_proj.weight",
    ]
    assert [tuple(value.shape) for _, value in converted] == [(8, 8), (4, 8), (4, 8)]
    reshaped = tensor.view(2, 4, 2, 8)
    assert torch.equal(converted[0][1], reshaped[:, :2].reshape(8, 8))
    assert torch.equal(converted[1][1], reshaped[:, 2:3].reshape(4, 8))
    assert torch.equal(converted[2][1], reshaped[:, 3:].reshape(4, 8))


@pytest.mark.parametrize(
    ("suffix", "shape"),
    [
        ("weight", (3072, 2)),
        ("bias", (3072,)),
    ],
)
def test_vision_qkv_is_reordered_from_head_major_to_qkv_major(
    suffix: str,
    shape: tuple[int, ...],
) -> None:
    tensor = torch.arange(torch.tensor(shape).prod().item()).reshape(shape)

    converted = convert_ov2_megatron_param_to_hf(
        ARGS,
        f"vision_model.decoder.layers.3.self_attention.linear_qkv.{suffix}",
        tensor,
    )

    assert [name for name, _ in converted] == [
        f"visual.encoder.layers.3.self_attn.qkv.{suffix}"
    ]
    # Build the permutation independently of the converter's reshape +
    # transpose implementation.  MCore rows are indexed [head, qkv, dim],
    # whereas HF rows are indexed [qkv, head, dim].
    expected = torch.empty_like(tensor)
    for qkv in range(3):
        for head in range(16):
            mcore_start = (head * 3 + qkv) * 64
            hf_start = (qkv * 16 + head) * 64
            expected[hf_start : hf_start + 64] = tensor[
                mcore_start : mcore_start + 64
            ]
    assert torch.equal(converted[0][1], expected)
    assert not torch.equal(converted[0][1], tensor)


def test_language_mlp_gate_and_up_are_split() -> None:
    tensor = torch.arange(48).reshape(6, 8)
    converted = convert_ov2_megatron_param_to_hf(
        ARGS,
        "language_model.decoder.layers.0.mlp.linear_fc1.weight",
        tensor,
    )
    assert [name for name, _ in converted] == [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    ]
    assert torch.equal(converted[0][1], tensor[:3])
    assert torch.equal(converted[1][1], tensor[3:])


def test_unknown_parameter_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unknown OV2 Megatron parameter"):
        convert_ov2_megatron_param_to_hf(ARGS, "vision_model.unmapped.weight", torch.zeros(1))


def test_old_sglang_dp_server_info_reports_total_gpu_count() -> None:
    assert _external_engine_gpu_count({"tp_size": 1, "pp_size": 1, "dp_size": 4}, 1) == 4
    assert _external_engine_gpu_count({"num_gpus": 4, "dp_size": 4}, 1) == 4


def test_ov2_train_loop_selects_disjoint_gpu_async_driver(monkeypatch) -> None:
    import sys
    from types import ModuleType

    sync_module = ModuleType("train")
    async_module = ModuleType("train_async")
    sync_train = lambda _args: "sync"
    async_train = lambda _args: "async"
    sync_module.train = sync_train
    async_module.train = async_train
    monkeypatch.setitem(sys.modules, "train", sync_module)
    monkeypatch.setitem(sys.modules, "train_async", async_module)

    assert _get_ov2_train_function(False) is sync_train
    assert _get_ov2_train_function(True) is async_train


def test_ov2_model_name_is_overridden_when_slime_registers_it(monkeypatch) -> None:
    import argparse
    from dataclasses import dataclass
    import sys
    from types import ModuleType

    @dataclass
    class FakeConfig:
        hidden_size: int = 4096

    aiak = ModuleType("aiak_training_llm")
    models = ModuleType("aiak_training_llm.models")
    models.get_model_config = lambda _name: FakeConfig()
    aiak.models = models
    monkeypatch.setitem(sys.modules, "aiak_training_llm", aiak)
    monkeypatch.setitem(sys.modules, "aiak_training_llm.models", models)
    parser = argparse.ArgumentParser()
    add_ov2_slime_arguments(parser)
    parser.add_argument("--model-name", type=str, default=None)

    args = parser.parse_args([])
    assert args.model_name == "llava-onevision2-4b-p16m2"
    assert args.hidden_size == 4096
    assert args.enable_experimental is False
    assert args.separate_layernorm_and_collinear is False
    assert args.ov2_qk_rmsnorm == "fp32"
    assert parser.parse_args(["--ov2-qk-rmsnorm", "legacy"]).ov2_qk_rmsnorm == "legacy"
    with pytest.raises(SystemExit):
        parser.parse_args(["--ov2-qk-rmsnorm", "unknown"])


def test_missing_aiak_accelerator_gets_nvidia_stub(monkeypatch) -> None:
    import importlib.util
    import sys

    monkeypatch.delitem(sys.modules, "aiak_accelerator", raising=False)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None
        if name == "aiak_accelerator"
        else real_find_spec(name, package),
    )

    assert _install_missing_aiak_accelerator_stub() is True
    import aiak_accelerator

    assert aiak_accelerator.get_accelerator().backend == "NvidiaGpu"
    assert aiak_accelerator._slime_cua_nvidia_stub is True
    assert _install_missing_aiak_accelerator_stub() is False


def test_existing_aiak_accelerator_is_not_replaced(monkeypatch) -> None:
    import sys
    from types import ModuleType

    existing = ModuleType("aiak_accelerator")
    monkeypatch.setitem(sys.modules, "aiak_accelerator", existing)
    assert _install_missing_aiak_accelerator_stub() is False
    assert sys.modules["aiak_accelerator"] is existing


@pytest.mark.parametrize("configured", [None, 151936])
def test_ov2_runtime_arguments_pin_exact_checkpoint_vocab(configured) -> None:
    args = SimpleNamespace(
        vocab_size_in_config_file=151936,
        make_vocab_size_divisible_by=128,
        padded_vocab_size=configured,
    )
    assert apply_ov2_runtime_arguments(args) is args
    assert args.padded_vocab_size == 151936


def test_ov2_runtime_arguments_reject_conflicting_vocab() -> None:
    args = SimpleNamespace(
        vocab_size_in_config_file=151936,
        make_vocab_size_divisible_by=128,
        padded_vocab_size=151680,
    )
    with pytest.raises(RuntimeError, match="151680 != 151936"):
        apply_ov2_runtime_arguments(args)


@pytest.mark.parametrize(
    ("configured", "divisor"),
    [(None, 128), (0, 128), ("not-an-int", 128), (151937, 128), (151936, 0)],
)
def test_ov2_runtime_arguments_reject_invalid_authoritative_vocab(
    configured, divisor
) -> None:
    args = SimpleNamespace(
        vocab_size_in_config_file=configured,
        make_vocab_size_divisible_by=divisor,
        padded_vocab_size=None,
    )
    with pytest.raises(RuntimeError):
        apply_ov2_runtime_arguments(args)



def test_ov2_patch_embedding_is_reshaped_to_hf_conv2d_layout() -> None:
    weight = torch.arange(2 * 3 * 4 * 4).reshape(2, 3 * 4 * 4)
    converted = _reshape_ov2_patch_embedding_for_hf(
        SimpleNamespace(num_channels=3), weight
    )
    assert converted.shape == (2, 3, 4, 4)
    assert torch.equal(converted.reshape_as(weight), weight)


def test_ov2_patch_embedding_preserves_existing_conv2d_layout() -> None:
    weight = torch.zeros(2, 3, 4, 4)
    assert _reshape_ov2_patch_embedding_for_hf(
        SimpleNamespace(num_channels=3), weight
    ) is weight


@pytest.mark.parametrize(
    "shape",
    [(2, 47), (2, 3, 16), (2,)],
)
def test_ov2_patch_embedding_rejects_invalid_layout(shape) -> None:
    with pytest.raises(ValueError, match="OV2"):
        _reshape_ov2_patch_embedding_for_hf(
            SimpleNamespace(num_channels=3), torch.zeros(shape)
        )
