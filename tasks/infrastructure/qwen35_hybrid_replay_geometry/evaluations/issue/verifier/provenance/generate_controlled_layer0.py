import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        "/model",
    )
)
PROMPT_TOKENS = 4096
RESPONSE_TOKENS = 32


def summary(a: torch.Tensor, b: torch.Tensor) -> dict:
    diff = (a.float() - b.float()).abs()
    per_position = diff.flatten(2).amax(dim=-1).squeeze(0)
    changed = torch.nonzero(per_position, as_tuple=False).flatten()
    return {
        "max_abs_gap": diff.max().item(),
        "first_changed_response_index": changed[0].item() if changed.numel() else None,
        "changed_response_positions": changed.numel(),
    }


def target_rows(x: torch.Tensor) -> torch.Tensor:
    return x[:, PROMPT_TOKENS - 1 : PROMPT_TOKENS - 1 + RESPONSE_TOKENS]


def recurrent_conv(layer, projected: torch.Tensor) -> torch.Tensor:
    prompt = projected[:, :, :PROMPT_TOKENS]
    state = F.pad(prompt, (layer.conv_kernel_size - prompt.shape[-1], 0))
    prefix = F.silu(layer.conv1d(prompt)[:, :, :PROMPT_TOKENS])
    rows = [prefix]
    for index in range(PROMPT_TOKENS, projected.shape[-1]):
        row = layer.causal_conv1d_update(
            projected[:, :, index : index + 1],
            state,
            layer.conv1d.weight.squeeze(1),
            layer.conv1d.bias,
            layer.activation,
        )
        rows.append(row)
    return torch.cat(rows, dim=-1)


def delta_inputs(layer, mixed_qkv: torch.Tensor, hidden: torch.Tensor):
    batch_size, seq_len, _ = hidden.shape
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
    )
    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)
    beta = layer.in_proj_b(hidden).sigmoid()
    a = layer.in_proj_a(hidden)
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
    if layer.num_v_heads // layer.num_k_heads > 1:
        repeat = layer.num_v_heads // layer.num_k_heads
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)
    return query, key, value, g, beta


def segmented_delta(layer, inputs):
    query, key, value, g, beta = inputs
    prefix = tuple(x[:, :PROMPT_TOKENS] for x in inputs)
    prefix_out, state = layer.chunk_gated_delta_rule(
        prefix[0],
        prefix[1],
        prefix[2],
        g=prefix[3],
        beta=prefix[4],
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    rows = [prefix_out]
    for index in range(PROMPT_TOKENS, query.shape[1]):
        out, state = layer.recurrent_gated_delta_rule(
            query[:, index : index + 1],
            key[:, index : index + 1],
            value[:, index : index + 1],
            g=g[:, index : index + 1],
            beta=beta[:, index : index + 1],
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        rows.append(out)
    return torch.cat(rows, dim=1)


def main() -> None:
    torch.manual_seed(20261201)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    block = tokenizer(
        "Analyze a software rollout incident. Separate symptoms, evidence, and root causes; "
        "consider cache state, precision, routing, data boundaries, and optimizer admission. ",
        add_special_tokens=False,
    ).input_ids
    prompt_ids = (block * ((PROMPT_TOKENS // len(block)) + 1))[:PROMPT_TOKENS]
    prompt = torch.tensor([prompt_ids], device=model.device)

    with torch.inference_mode():
        generated = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=RESPONSE_TOKENS,
            do_sample=False,
        )
        hidden = model.model.embed_tokens(generated)
        layer = model.model.layers[0].linear_attn
        normalized = model.model.layers[0].input_layernorm(hidden)
        projected = layer.in_proj_qkv(normalized).transpose(1, 2)

        full_conv = F.silu(layer.conv1d(projected)[:, :, : generated.shape[1]])
        cached_conv = recurrent_conv(layer, projected)

        full_inputs = delta_inputs(layer, full_conv, normalized)
        cached_conv_inputs = delta_inputs(layer, cached_conv, normalized)
        full_delta, _ = layer.chunk_gated_delta_rule(
            *full_inputs[:3],
            g=full_inputs[3],
            beta=full_inputs[4],
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        segmented_same_conv = segmented_delta(layer, full_inputs)
        segmented_cached_conv = segmented_delta(layer, cached_conv_inputs)

    payload = {
        "environment": {
            "image": "ghcr.io/yhyayi/autorlbench:vllm0.11-torch2.8-cu128@sha256:6f7c302c0161a6c32d978faade165c86c153575baf028e729d7eebe44c06f683",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name().split(" ", 1)[-1],
        },
        "prompt_tokens": PROMPT_TOKENS,
        "response_tokens": RESPONSE_TOKENS,
        "conv_full_vs_cached_geometry": summary(
            target_rows(full_conv.transpose(1, 2)),
            target_rows(cached_conv.transpose(1, 2)),
        ),
        "delta_chunk_vs_segmented_same_conv": summary(
            target_rows(full_delta), target_rows(segmented_same_conv)
        ),
        "delta_chunk_vs_segmented_with_cached_conv": summary(
            target_rows(full_delta), target_rows(segmented_cached_conv)
        ),
    }
    Path("qwen_layer0_paths_result.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
