"""Slime integration helpers for the MAGE OV2 4B-p16m2 model.

The MAGE checkpoint is an AIAK/Megatron ``LlavaOnevision2`` checkpoint, not a
Qwen3-VL Megatron checkpoint.  Slime can use the AIAK model as a custom model
provider, but its stock live-weight converter does not know the OV2 parameter
layout.  This module provides the narrowly scoped adapter used by the GRPO
launcher:

* construct the AIAK OV2 model through Slime's custom-model-provider hook;
* accept the Hugging Face processor's ``pixel_values`` name in the AIAK
  forward method, and cast floating image patches to the vision projection
  weight dtype before the first matrix multiplication;
* discard Slime's external ``loss_mask`` forward kwarg (the GRPO loss consumes
  it outside the model); and
* convert every OV2 Megatron parameter to the exact custom-HF/SGLang name.

The converter mirrors the checked-in AIAK conversion maps under
``tools/convert_checkpoint/config/llava-onevision2-4b-p16m2``.  Keeping it here
allows Slime to update SGLang after every optimizer step without doing a full
MCore -> HF checkpoint conversion on disk.
"""

from __future__ import annotations

import re
import inspect
import dataclasses
import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any


OV2_MODEL_NAME = "llava-onevision2-4b-p16m2"
OV2_VISION_NUM_HEADS = 16
OV2_VISION_HEAD_DIM = 64


def add_ov2_slime_arguments(parser: Any) -> Any:
    """Register the few AIAK arguments Slime needs and apply OV2 defaults.

    This deliberately does not call AIAK's complete SFT argument provider: it
    replaces Megatron's tokenizer options with the AIAK-only ``HFTokenizer``
    choice, while Slime uses Megatron's ``HuggingFaceTokenizer``.  All model
    structural defaults come from AIAK's authoritative registered config.
    """

    from dataclasses import fields

    from aiak_training_llm.models import get_model_config

    _override_next_argument(
        parser,
        "--model-name",
        type=str,
        choices=None,
        default=OV2_MODEL_NAME,
    )
    _reset_argument(
        parser,
        "--trainable-modules",
        nargs="*",
        default=["language_model", "adapter", "vision_model"],
    )
    _reset_argument(parser, "--context-parallel-ulysses-degree", type=int, default=1)
    parser.add_argument(
        "--ov2-async-train",
        action="store_true",
        help=(
            "Use Slime's train_async loop. This requires disjoint/external "
            "rollout GPUs; upstream Slime rejects async training with --colocate."
        ),
    )
    parser.add_argument(
        "--update-weight-start-version",
        type=int,
        default=0,
        help=(
            "Initial SGLang live-weight version for an exact checkpoint resume. "
            "The first actor synchronization publishes the next version."
        ),
    )
    parser.add_argument(
        "--ov2-qk-rmsnorm",
        choices=("fp32", "legacy"),
        default="fp32",
        help=(
            "OV2 language Q/K RMSNorm arithmetic, shared by actor/reference. "
            "fp32 normalizes and multiplies gamma in FP32 before one output "
            "cast; legacy retains Apex's intermediate rounding. No other "
            "normalization, residual or attention implementation is changed."
        ),
    )

    # Slime v0.3.2 reads this field unconditionally during actor init, while
    # the pinned AIAK parser does not register the newer experimental switch.
    parser.set_defaults(
        enable_experimental=False,
        separate_layernorm_and_collinear=False,
    )

    config = get_model_config(OV2_MODEL_NAME)
    if config is None:
        raise RuntimeError(f"AIAK has no registered config for {OV2_MODEL_NAME}")
    parser.set_defaults(**{field.name: getattr(config, field.name) for field in fields(config)})
    return parser


def ov2_model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage: int | None = None,
) -> Any:
    """Build AIAK's OV2 model and adapt its forward signature for Slime."""

    if vp_stage is not None:
        raise ValueError("OV2 GRPO does not support virtual pipeline stages")

    from aiak_training_llm.models.llava_onevision2.llava_onevision2_provider import (
        get_args,
        llavaov_2_model_provider,
    )
    from slime_cua.polar.ov2_qk_norm import configure_ov2_qk_rmsnorm

    model = llavaov_2_model_provider(
        pre_process=pre_process,
        post_process=post_process,
    )
    configure_ov2_qk_rmsnorm(model, getattr(get_args(), "ov2_qk_rmsnorm", "fp32"))
    # Teacher-forced responses can contain image_pad vocabulary IDs as text.
    # Only real prompt image slots may receive visual embeddings.
    model.config.slime_image_token_mask = True
    import logging
    logging.getLogger(__name__).info(
        "OV2 explicit prompt image slots enabled: image_token_id=%s rank=%s",
        model.config.image_token_id, getattr(get_args(), "rank", None),
    )
    original_forward = model.forward

    def slime_forward(
        self: Any,
        *args: Any,
        pixel_values: Any = None,
        images: Any = None,
        loss_mask: Any = None,
        **kwargs: Any,
    ) -> Any:
        del loss_mask
        if images is not None and pixel_values is not None:
            raise ValueError("received both images and pixel_values")
        if images is None:
            images = pixel_values
        images = _cast_ov2_images_to_projection_dtype(self, images)
        # AIAK declares image_grid_thw as a required argument even though its
        # forward path intentionally supports text-only samples when both
        # image inputs are None. Slime omits multimodal kwargs for those
        # microbatches, so make the supported text-only state explicit rather
        # than failing at Python signature binding.
        if images is None:
            kwargs.setdefault("image_grid_thw", None)
        elif kwargs.get("image_grid_thw") is None:
            raise ValueError("OV2 image input requires image_grid_thw")
        elif kwargs.get("image_token_mask") is None:
            raise ValueError("OV2 Slime image input requires an explicit prompt image-token mask")
        if kwargs.get("attn_mask_type") is None:
            from megatron.core.transformer.enums import AttnMaskType

            kwargs["attn_mask_type"] = AttnMaskType.causal
        return original_forward(*args, images=images, **kwargs)

    model.forward = MethodType(slime_forward, model)
    return model


def _cast_ov2_images_to_projection_dtype(model: Any, images: Any) -> Any:
    """Match floating processor output to the OV2 vision projection dtype."""

    if images is None or not hasattr(images, "is_floating_point"):
        return images
    if not images.is_floating_point():
        return images
    projection_weight = model.vision_model.patch_embed.proj.weight
    if images.dtype == projection_weight.dtype:
        return images
    return images.to(dtype=projection_weight.dtype)


def install_ov2_slime_weight_converter(args: Any) -> None:
    """Install the OV2 live-weight converter inside each Slime train actor."""

    if getattr(args, "model_name", None) != OV2_MODEL_NAME:
        raise ValueError(
            "OV2 converter requested for unexpected model: "
            f"{getattr(args, 'model_name', None)!r}"
        )

    from slime_cua.polar.ov2_optimizer_clock import install_ov2_optimizer_clock_contract

    install_ov2_optimizer_clock_contract(args)

    from slime.backends.megatron_utils import megatron_to_hf
    from slime.backends.megatron_utils import checkpoint as slime_checkpoint

    if getattr(megatron_to_hf, "_slime_cua_ov2_installed", False):
        return
    original = megatron_to_hf._convert_to_hf_core

    def convert(args: Any, model_name: str, name: str, param: Any) -> list[tuple[str, Any]]:
        normalized = model_name.lower().replace("_", "").replace("-", "")
        if "llavaonevision2" in normalized:
            return convert_ov2_megatron_param_to_hf(args, name, param)
        return original(args, model_name, name, param)

    megatron_to_hf._convert_to_hf_core = convert
    megatron_to_hf._slime_cua_ov2_installed = True

    # The AIAK Megatron revision used to create the requested checkpoint names
    # load_checkpoint's first keyword ``model``.  Slime v0.3.2 calls the newer
    # spelling ``ddp_model``.  Adapt only that keyword boundary; checkpoint
    # parsing and strict state loading remain Megatron's implementation.
    load_checkpoint = slime_checkpoint._load_checkpoint_megatron
    if (
        "ddp_model" not in inspect.signature(load_checkpoint).parameters
        and not getattr(slime_checkpoint, "_slime_cua_aiak_load_installed", False)
    ):
        original_load_checkpoint = load_checkpoint

        def load_aiak_checkpoint(
            *,
            ddp_model: Any,
            optimizer: Any,
            opt_param_scheduler: Any,
            checkpointing_context: Any,
            skip_load_to_model_and_opt: bool = False,
        ) -> Any:
            return original_load_checkpoint(
                model=ddp_model,
                optimizer=optimizer,
                opt_param_scheduler=opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=skip_load_to_model_and_opt,
            )

        slime_checkpoint._load_checkpoint_megatron = load_aiak_checkpoint
        slime_checkpoint._slime_cua_aiak_load_installed = True


def convert_ov2_megatron_param_to_hf(
    args: Any,
    name: str,
    param: Any,
) -> list[tuple[str, Any]]:
    """Convert one gathered OV2 MCore tensor to custom-HF parameter tensors."""

    name = _strip_module_prefix(name)

    direct = {
        "language_model.embedding.word_embeddings.weight": "model.embed_tokens.weight",
        "language_model.output_layer.weight": "lm_head.weight",
        "language_model.decoder.final_layernorm.weight": "model.norm.weight",
        "vision_model.patch_embed.proj.weight": "visual.embeddings.patch_embedding.weight",
        "vision_model.pre_layernorm.weight": "visual.layernorm_pre.weight",
        "vision_model.pre_layernorm.bias": "visual.layernorm_pre.bias",
        "adapter.layernorm.weight": "visual.merger.ln_q.weight",
        "adapter.layernorm.bias": "visual.merger.ln_q.bias",
        "adapter.linear_fc1.weight": "visual.merger.mlp.0.weight",
        "adapter.linear_fc1.bias": "visual.merger.mlp.0.bias",
        "adapter.linear_fc2.weight": "visual.merger.mlp.2.weight",
        "adapter.linear_fc2.bias": "visual.merger.mlp.2.bias",
    }
    if name in direct:
        if name == "vision_model.patch_embed.proj.weight":
            param = _reshape_ov2_patch_embedding_for_hf(args, param)
        return [(direct[name], param)]

    match = re.fullmatch(r"language_model\.decoder\.layers\.(\d+)\.(.+)", name)
    if match:
        layer, rest = match.groups()
        base = f"model.layers.{layer}"
        language_direct = {
            "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
            "self_attention.linear_qkv.layer_norm_weight": "input_layernorm.weight",
            "self_attention.q_layernorm.weight": "self_attn.q_norm.weight",
            "self_attention.k_layernorm.weight": "self_attn.k_norm.weight",
            "mlp.linear_fc1.layer_norm_weight": "post_attention_layernorm.weight",
            "mlp.linear_fc2.weight": "mlp.down_proj.weight",
        }
        if rest in language_direct:
            return [(f"{base}.{language_direct[rest]}", param)]
        if rest == "mlp.linear_fc1.weight":
            gate, up = param.chunk(2, dim=0)
            return [
                (f"{base}.mlp.gate_proj.weight", gate),
                (f"{base}.mlp.up_proj.weight", up),
            ]
        if rest == "self_attention.linear_qkv.weight":
            head_dim = int(getattr(args, "kv_channels", 0) or args.hidden_size // args.num_attention_heads)
            query_groups = int(args.num_query_groups)
            heads_per_group = int(args.num_attention_heads) // query_groups
            reshaped = param.view(query_groups, -1, head_dim, int(args.hidden_size))
            q, k, v = reshaped.split([heads_per_group, 1, 1], dim=1)
            return [
                (f"{base}.self_attn.q_proj.weight", q.reshape(-1, int(args.hidden_size))),
                (f"{base}.self_attn.k_proj.weight", k.reshape(-1, int(args.hidden_size))),
                (f"{base}.self_attn.v_proj.weight", v.reshape(-1, int(args.hidden_size))),
            ]

    match = re.fullmatch(r"vision_model\.decoder\.layers\.(\d+)\.(.+)", name)
    if match:
        layer, rest = match.groups()
        base = f"visual.encoder.layers.{layer}"
        if rest in {
            "self_attention.linear_qkv.weight",
            "self_attention.linear_qkv.bias",
        }:
            # The AIAK/MCore vision projection is interleaved by attention
            # head: [head, Q/K/V, head_dim, ...].  The custom HF checkpoint
            # and SGLang VisionAttention fused projection both split a single
            # tensor contiguously as [Q-all, K-all, V-all].  This is the
            # transpose_query_key_value=true transform from AIAK's canonical
            # llava-onevision2-4b-p16m2 offline converter.
            param = _reorder_ov2_vision_qkv_for_hf(param)
            return [(f"{base}.self_attn.qkv.{rest.rsplit('.', 1)[-1]}", param)]
        vision_direct = {
            "self_attention.linear_proj.weight": "self_attn.proj.weight",
            "self_attention.linear_proj.bias": "self_attn.proj.bias",
            "self_attention.linear_qkv.layer_norm_weight": "layer_norm1.weight",
            "self_attention.linear_qkv.layer_norm_bias": "layer_norm1.bias",
            "mlp.linear_fc1.weight": "mlp.fc1.weight",
            "mlp.linear_fc1.bias": "mlp.fc1.bias",
            "mlp.linear_fc1.layer_norm_weight": "layer_norm2.weight",
            "mlp.linear_fc1.layer_norm_bias": "layer_norm2.bias",
            "mlp.linear_fc2.weight": "mlp.fc2.weight",
            "mlp.linear_fc2.bias": "mlp.fc2.bias",
        }
        if rest in vision_direct:
            return [(f"{base}.{vision_direct[rest]}", param)]

    raise ValueError(f"Unknown OV2 Megatron parameter name: {name}")


def _reorder_ov2_vision_qkv_for_hf(param: Any) -> Any:
    """Convert OV2 vision QKV from MCore head-major to HF QKV-major rows."""

    if int(param.dim()) not in (1, 2):
        raise ValueError(
            "OV2 vision QKV must be a weight or bias tensor; "
            f"received shape {tuple(param.shape)}"
        )
    expected_rows = 3 * OV2_VISION_NUM_HEADS * OV2_VISION_HEAD_DIM
    if int(param.shape[0]) != expected_rows:
        raise ValueError(
            "OV2 vision QKV row count does not match the pinned p16m2 model: "
            f"received {param.shape[0]}, expected {expected_rows}"
        )
    tail = tuple(param.shape[1:])
    return (
        param.reshape(
            OV2_VISION_NUM_HEADS,
            3,
            OV2_VISION_HEAD_DIM,
            *tail,
        )
        .transpose(0, 1)
        .contiguous()
        .reshape_as(param)
    )


def _reshape_ov2_patch_embedding_for_hf(args: Any, weight: Any) -> Any:
    """Convert AIAK's flattened patch projection to HF Conv2d layout."""

    ndim = int(weight.dim())
    if ndim == 4:
        return weight
    if ndim != 2:
        raise ValueError(
            "OV2 patch embedding must be a 2-D linear or 4-D Conv2d tensor; "
            f"received shape {tuple(weight.shape)}"
        )

    in_channels = int(getattr(args, "num_channels", 3))
    if in_channels <= 0:
        raise ValueError(f"OV2 num_channels must be positive; received {in_channels}")

    output_dim, flat_input_dim = map(int, weight.shape)
    if flat_input_dim % in_channels:
        raise ValueError(
            "OV2 flattened patch input is not divisible by num_channels: "
            f"{flat_input_dim} % {in_channels} != 0"
        )
    spatial_area = flat_input_dim // in_channels
    patch_size = int(spatial_area**0.5)
    if patch_size * patch_size != spatial_area:
        raise ValueError(
            "OV2 flattened patch input does not describe a square patch: "
            f"{flat_input_dim} / {in_channels} = {spatial_area}"
        )
    return weight.reshape(output_dim, in_channels, patch_size, patch_size)


def _strip_module_prefix(name: str) -> str:
    while name.startswith("module."):
        name = name.removeprefix("module.")
    return name


def _reset_argument(parser: Any, option: str, **kwargs: Any) -> None:
    for action in parser._actions:
        if option in action.option_strings:
            for key, value in kwargs.items():
                setattr(action, key, value)
            action.required = False
            return
    parser.add_argument(option, **kwargs)


def _override_next_argument(parser: Any, option: str, **overrides: Any) -> None:
    """Override an argument that a later provider will register.

    Slime invokes custom argument providers before it registers rollout
    arguments.  AIAK therefore has no ``--model-name`` action yet, while
    Slime adds that action immediately afterward.  Registering it here would
    make argparse reject Slime's later definition as a duplicate.  Intercept
    exactly that future registration, apply the OV2 defaults, and immediately
    restore the parser's original method so unrelated arguments are untouched.
    """

    for action in parser._actions:
        if option in action.option_strings:
            for key, value in overrides.items():
                setattr(action, key, value)
            action.required = False
            return

    original_add_argument = parser.add_argument

    def add_argument(*name_or_flags: Any, **kwargs: Any) -> Any:
        if option in name_or_flags:
            parser.add_argument = original_add_argument
            kwargs.update(overrides)
            kwargs["required"] = False
        return original_add_argument(*name_or_flags, **kwargs)

    parser.add_argument = add_argument


def apply_ov2_runtime_arguments(args: Any) -> Any:
    """Pin the model vocabulary to the exact AIAK checkpoint shape.

    Slime registers --padded-vocab-size after the custom argument provider
    and resets its default to None. Megatron's tokenizer would then derive
    151680 rows from the HF tokenizer, while the authoritative OV2 config and
    exact MCore checkpoint both contain 151936 rows. Apply the model-specific
    value after parsing but before any Ray actor builds its tokenizer or model.
    """

    raw_expected = getattr(args, "vocab_size_in_config_file", None)
    try:
        expected = int(raw_expected)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "OV2 requires a positive integer vocab_size_in_config_file; "
            f"received {raw_expected!r}"
        ) from exc
    if expected <= 0:
        raise RuntimeError(
            "OV2 requires a positive vocab_size_in_config_file; "
            f"received {expected}"
        )

    raw_divisor = getattr(args, "make_vocab_size_divisible_by", 1)
    if raw_divisor is None:
        raw_divisor = 1
    try:
        divisor = int(raw_divisor)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "OV2 requires a positive integer make_vocab_size_divisible_by; "
            f"received {raw_divisor!r}"
        ) from exc
    if divisor <= 0 or expected % divisor:
        raise RuntimeError(
            "OV2 configured vocabulary is not a valid padded vocabulary: "
            f"{expected} is not divisible by {divisor}"
        )

    requested = getattr(args, "padded_vocab_size", None)
    if requested not in (None, expected):
        raise RuntimeError(
            "OV2 padded vocabulary conflicts with the authoritative AIAK "
            f"checkpoint shape: {requested} != {expected}"
        )

    args.padded_vocab_size = expected
    return args


def _get_ov2_train_function(async_train: bool):
    """Resolve the synchronous or disjoint-GPU asynchronous Slime loop."""

    if async_train:
        from train_async import train
    else:
        from train import train
    return train


def main() -> None:
    """Run Slime with the OV2-specific argument provider."""

    _install_aiak_megatron_import_shims()

    from slime.observability.logging_utils import configure_logger
    from slime.utils.arguments import parse_args
    configure_logger()
    args = parse_args(add_custom_arguments=add_ov2_slime_arguments)
    # Direct OV2/Polar entrypoints must not bypass the paired GUI deployment
    # gate. This does not affect non-Polar OV2 datasets or execute any GUI probe.
    if (getattr(args, "polar_task_template", None) is not None
            or "slime_bridge" in str(getattr(args, "rollout_function_path", ""))):
        from slime_bridge.launch_gui_guard import validate_runtime_args
        validate_runtime_args(args)
    train = _get_ov2_train_function(bool(args.ov2_async_train))
    train(apply_ov2_runtime_arguments(args))


def _install_missing_aiak_accelerator_stub() -> bool:
    """Provide the NVIDIA-only API when optional aiak-accelerator is absent.

    The pinned AIAK dispatch layer probes ``aiak_accelerator`` lazily.  Some
    instrumented Python processes can recurse through import finders while
    resolving that absent optional package.  Installing the one API used by
    the NVIDIA path before importing AIAK avoids that ambiguous lookup without
    masking a real installation.
    """

    if "aiak_accelerator" in sys.modules:
        return False
    try:
        spec = importlib.util.find_spec("aiak_accelerator")
    except (ImportError, AttributeError, ValueError):
        spec = None
    if spec is not None:
        return False

    module = ModuleType("aiak_accelerator")
    module.__spec__ = ModuleSpec("aiak_accelerator", loader=None)
    accelerator = SimpleNamespace(backend="NvidiaGpu")
    module.get_accelerator = lambda: accelerator
    module._slime_cua_nvidia_stub = True
    sys.modules["aiak_accelerator"] = module
    return True


def _install_aiak_megatron_import_shims() -> None:
    """Supply optional newer Megatron symbols before Slime imports actors.

    AIAK's pinned Megatron has every distributed/model API used by this run but
    predates the opt-in experimental feature switch imported by Slime v0.3.2.
    The run never enables that feature.  A guard that fails if somebody does is
    safer than carrying a source-tree patch in the isolated environment.
    """

    _install_missing_aiak_accelerator_stub()

    import megatron.core.config as megatron_config
    from megatron.core import tensor_parallel as megatron_tensor_parallel
    import megatron.core.utils as megatron_core_utils

    seed_fn = megatron_tensor_parallel.model_parallel_cuda_manual_seed
    if (
        len(inspect.signature(seed_fn).parameters) < 4
        and not getattr(seed_fn, "_slime_cua_cudagraph_rng_compat", False)
    ):

        def model_parallel_cuda_manual_seed_compat(
            seed: int,
            te_rng_tracker: bool = False,
            inference_rng_tracker: bool = False,
            use_cudagraphable_rng: bool = False,
        ) -> Any:
            if use_cudagraphable_rng:
                raise RuntimeError(
                    "cudagraphable RNG is unsupported by the pinned AIAK Megatron"
                )
            return seed_fn(seed, te_rng_tracker, inference_rng_tracker)

        model_parallel_cuda_manual_seed_compat._slime_cua_cudagraph_rng_compat = True
        megatron_tensor_parallel.model_parallel_cuda_manual_seed = (
            model_parallel_cuda_manual_seed_compat
        )

    if not hasattr(megatron_config, "set_experimental_flag"):

        def set_experimental_flag(enabled: bool) -> None:
            if enabled:
                raise RuntimeError(
                    "--enable-experimental is unsupported by the pinned AIAK Megatron"
                )

        megatron_config.set_experimental_flag = set_experimental_flag

    # Slime accepts two newer locations for unwrap_model.  This AIAK revision
    # keeps the same helper under megatron.training.utils.
    if not hasattr(megatron_core_utils, "unwrap_model"):
        from megatron.training.utils import unwrap_model

        megatron_core_utils.unwrap_model = unwrap_model

    # SGLang 0.5.2's /get_server_info reports tp_size, pp_size and dp_size but
    # no aggregate num_gpus.  Slime v0.3.2's external-engine discovery falls
    # back to tp*pp and therefore counts a DP=4 OV2 endpoint as one GPU.  The
    # wrong count leaves three schedulers outside the weight-update group.  Fix
    # discovery in every driver/worker while leaving newer explicit num_gpus
    # reports untouched.
    try:
        from slime.backends.sglang_utils import external as slime_external
    except ImportError:
        return
    if getattr(slime_external, "_slime_cua_dp_discovery_installed", False):
        return
    discover_external_engines = slime_external.discover_external_engines

    def discover_with_dp_size(*args: Any, **kwargs: Any) -> list[Any]:
        infos = discover_external_engines(*args, **kwargs)
        corrected = []
        for info in infos:
            num_gpus = _external_engine_gpu_count(info.server_info, info.num_gpus)
            corrected.append(
                dataclasses.replace(info, num_gpus=num_gpus)
                if num_gpus != info.num_gpus
                else info
            )
        return corrected

    slime_external.discover_external_engines = discover_with_dp_size
    slime_external._slime_cua_dp_discovery_installed = True


def _external_engine_gpu_count(server_info: dict[str, Any], fallback: int) -> int:
    """Return total GPUs for old SGLang server-info payloads with DP."""

    explicit = server_info.get("num_gpus") or server_info.get("num_gpus_per_engine")
    if explicit is not None:
        return int(explicit)
    dp_size = int(server_info.get("dp_size") or 1)
    return int(fallback) * dp_size


if __name__ == "__main__":
    main()
