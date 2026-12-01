"""Probe the FP8 block scales and the next-token distribution of a Qwen3.5 vLLM engine after verl's FP8 weight sync without name mapping.

Usage: python3 fp8_scale_probe.py <model_dir>   (verl on PYTHONPATH, one GPU)

Arguments:
    model_dir: a Hugging Face Qwen3.5 checkpoint directory.

Behavior: starts one in-process vLLM engine the way verl's hybrid rollout does (dummy load, sleep mode, the FP8 block config with the official bf16 module list) and prints PROBE lines for these stages: the dummy load; then three rounds of sleep(level=2), wake_up(weights), a weight sync and wake_up(kv_cache), where rounds 1 and 2 use verl's sync as shipped and round 3 maps names through hf_to_vllm_mapper before the FP8 module lookup. For every stage it prints statistics of the scales and weights of all FP8 linear layers. After each sync it generates for one GSM8K chat prompt and prints the sampled tokens with their log-probabilities, the mean absolute input and output of the FP8 layers in decoder layers 0 and 3, the residual stream before the final norm compared with the embedding of the last prompt token, and what the tied embedding alone predicts (embedding, final norm, lm_head).
"""

import glob
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ["VERL_VLLM_FP8_QUANT_ENABLED"] = "1"

import torch
import torch.nn.functional as F
from safetensors import safe_open
from vllm import LLM, SamplingParams

from verl.utils.vllm import vllm_quant_utils as vqu
from verl.utils.vllm.vllm_quant_utils import apply_vllm_quant_patches, fp8_state, load_quanted_weights, prepare_quanted_weights_for_loading, process_quanted_weights_after_loading

QUESTION = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips to her friends in May. How many clips did Natalia sell altogether in April and May?"
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'
PROBED = {}
HOOKS = []


def emit(kind, payload):
    print(f"PROBE {kind} {json.dumps(payload, default=str)}", flush=True)


def hf_weights(model_dir):
    """Yield the checkpoint tensors the FSDP actor would send: every weight except the MTP head."""
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt", device="cuda") as f:
            for name in f.keys():
                if not name.startswith("mtp."):
                    yield name, f.get_tensor(name)


def ignored_layers(model_dir, num_layers):
    """The FP8 ignore list of the task's prerequisite fix: the MoE router gates plus the modules the official Qwen3.5 FP8 checkpoints keep in bf16."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        names = json.load(f)["weight_map"]
    keep = (".linear_attn.in_proj_a.", ".linear_attn.in_proj_b.", ".linear_attn.conv1d.")
    modules = {n.rsplit(".", 1)[0] for n in names if not n.startswith("mtp.") and (n.startswith("model.visual.") or any(k in n for k in keep))}
    return [f"model.layers.{i}.mlp.gate" for i in range(num_layers)] + sorted(modules) + ["model.language_model.embed_tokens", "lm_head"]


def fp8_layers(model):
    from vllm.model_executor.layers.linear import LinearBase

    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if isinstance(module, LinearBase) and isinstance(weight, torch.Tensor) and weight.dtype == torch.float8_e4m3fn:
            scale = module.weight_scale_inv if hasattr(module, "weight_scale_inv") else getattr(module, "weight_scale", None)
            yield name, module, weight, scale


def stats(worker, stage):
    """Summarize the scales and weights of every FP8 linear layer."""
    model = worker.model_runner.model
    scales, layers, w_numel, w_nan, w_zero, w_abs = [], 0, 0, 0, 0, 0.0
    sample = None
    for name, _, weight, scale in fp8_layers(model):
        layers += 1
        s = scale.detach().float().flatten()
        scales.append(s)
        w = weight.detach().float()
        w_numel += w.numel()
        w_nan += int(torch.isnan(w).sum())
        w_zero += int((w == 0).sum())
        w_abs += float(w.abs().nan_to_num(0).sum())
        if sample is None:
            sample = {"name": name, "scale_shape": list(scale.shape), "scale_dtype": str(scale.dtype), "scale_ptr": scale.data_ptr(), "scale_head": s[:4].tolist(), "weight_head": w.flatten()[:4].tolist()}
    s = torch.cat(scales)
    finite = s[torch.isfinite(s)]
    emit("stats", {
        "stage": stage,
        "fp8_layers": layers,
        "scale_numel": s.numel(),
        "scale_nan": int(torch.isnan(s).sum()),
        "scale_inf": int(torch.isinf(s).sum()),
        "scale_zero": int((s == 0).sum()),
        "scale_negative": int((s < 0).sum()),
        "scale_min": float(finite.min()) if finite.numel() else None,
        "scale_max": float(finite.max()) if finite.numel() else None,
        "scale_abs_median": float(finite.abs().median()) if finite.numel() else None,
        "weight_nan": w_nan,
        "weight_zero_frac": w_zero / w_numel,
        "weight_abs_mean": w_abs / w_numel,
        "sample": sample,
    })


def sync(worker, model_dir, map_names):
    """Run verl's FP8 weight sync inside the vLLM worker; optionally map names before the FP8 module lookup."""
    runner = worker.model_runner
    model = runner.model
    original = vqu.get_module_from_param_name
    if map_names:
        mapper = model.hf_to_vllm_mapper

        def lookup(m, name):
            return original(m, mapper._map_name(name) or name)

        vqu.get_module_from_param_name = lookup
    try:
        state = prepare_quanted_weights_for_loading(model)
        loaded = load_quanted_weights(hf_weights(model_dir), runner)
        process_quanted_weights_after_loading(model, state)
    finally:
        vqu.get_module_from_param_name = original
    torch.cuda.synchronize()
    return {"fp8_marked": len(fp8_state.fp8_param_names), "seen": len(fp8_state.seen_params), "loaded": len(loaded), "staged_layers": len(state.get("fp8_layers") or [])}


def install_hooks(worker):
    """Record the first forward pass: mean |input| and |output| of the FP8 layers in decoder layers 0 and 3, and the residual stream entering the final norm."""
    model = worker.model_runner.model
    PROBED.clear()
    for name, module, _, _ in fp8_layers(model):
        if ".layers.0." not in name and ".layers.3." not in name:
            continue

        def hook(mod, args, output, name=name):
            if name in PROBED:
                return
            y = output[0] if isinstance(output, tuple) else output
            PROBED[name] = [float(args[0].float().abs().mean()), float(y.float().abs().mean())]

        HOOKS.append(module.register_forward_hook(hook))
    norm = dict(model.named_modules())["language_model.model.norm"]

    def pre(mod, args, kwargs):
        if "final_stream" in PROBED:
            return
        x = args[0] if args else kwargs["x"]
        residual = args[1] if len(args) > 1 else kwargs.get("residual")
        stream = x if residual is None else x + residual
        PROBED["final_stream"] = stream[-1].detach().float().clone()

    HOOKS.append(norm.register_forward_pre_hook(pre, with_kwargs=True))


def remove_hooks(worker):
    while HOOKS:
        HOOKS.pop().remove()


@torch.no_grad()
def analyze(worker, prompt_ids):
    """Compare the residual stream with the input embedding, and report what the tied embedding alone predicts."""
    model = worker.model_runner.model
    modules = dict(model.named_modules())
    embed = modules["language_model.model.embed_tokens"]
    norm = modules["language_model.model.norm"]

    def top(logits, k=3):
        lp = torch.log_softmax(logits.float(), -1)
        v, i = lp.topk(k)
        lf = logits.float().topk(2).values
        return {"top": [[int(a), round(float(b), 6)] for a, b in zip(i, v)], "logit_gap_1_2": round(float(lf[0] - lf[1]), 3)}

    out = {"fp8_layer_io_abs_mean": {k: v for k, v in PROBED.items() if k != "final_stream"}}
    last = torch.tensor([prompt_ids[-1]], device="cuda")
    e = embed(last)[0].float()
    stream = PROBED.get("final_stream")
    if stream is not None:
        out["stream_vs_last_embed_cos"] = round(float(F.cosine_similarity(stream, e, dim=0)), 6)
        out["stream_norm"] = round(float(stream.norm()), 4)
        out["last_embed_norm"] = round(float(e.norm()), 4)
        out["stream_prediction"] = top(model.compute_logits(norm.forward_native(stream.to(embed.weight.dtype)[None]))[0])
    tail = torch.tensor(prompt_ids[-6:], device="cuda")
    preds = model.compute_logits(norm.forward_native(embed(tail)))
    out["embed_only_prediction"] = [{"input": int(t), **top(p)} for t, p in zip(tail, preds)]
    gen = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, embed.weight.shape[0], (2000,), device="cuda", generator=gen)
    hits = 0
    for chunk in ids.split(250):
        hits += int((model.compute_logits(norm.forward_native(embed(chunk))).argmax(-1) == chunk).sum())
    out["embed_only_self_top1_rate_2000_random_tokens"] = hits / ids.numel()
    return out


def probe_generation(llm, stage, prompt_ids):
    llm.collective_rpc(install_hooks)
    sampled = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=8, logprobs=5, seed=0)
    try:
        out = llm.generate([{"prompt_token_ids": prompt_ids}], sampled, use_tqdm=False)[0].outputs[0]
        try:
            analysis = llm.collective_rpc(analyze, args=(prompt_ids,))[0]
        except Exception as e:
            analysis = {"error": repr(e)}
    finally:
        llm.collective_rpc(remove_hooks)
    steps = []
    for tid, lps in zip(out.token_ids, out.logprobs):
        ranked = sorted(lps.items(), key=lambda kv: kv[1].rank)[:3]
        steps.append({"token": tid, "logprob": lps[tid].logprob, "top3": [[t, lp.logprob, lp.decoded_token] for t, lp in ranked]})
    emit("sampled", {"stage": stage, "text": out.text, "steps": steps})
    emit("analysis", {"stage": stage, **analysis})
    greedy = llm.generate([{"prompt_token_ids": prompt_ids}], SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)[0].outputs[0]
    emit("greedy", {"stage": stage, "text": greedy.text, "token_ids": list(greedy.token_ids)})


def main():
    model_dir = sys.argv[1]
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    num_layers = config.get("num_hidden_layers") or config["text_config"]["num_hidden_layers"]
    quant = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128], "ignored_layers": ignored_layers(model_dir, num_layers)}
    apply_vllm_quant_patches()
    llm = LLM(
        model=model_dir,
        quantization="fp8",
        hf_overrides={"quantization_config": quant},
        load_format="dummy",
        enable_sleep_mode=True,
        enforce_eager=True,
        compilation_config=0,
        enable_prefix_caching=False,
        logprobs_mode="processed_logprobs",
        gdn_prefill_backend="triton",
        gpu_memory_utilization=0.6,
        max_model_len=2048,
        seed=0,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tokenizer = llm.get_tokenizer()
    text = tokenizer.apply_chat_template([{"role": "user", "content": QUESTION + " " + INSTRUCTION}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)
    emit("prompt_tail", {"ids": prompt_ids[-6:], "tokens": [tokenizer.decode([i]) for i in prompt_ids[-6:]]})
    llm.collective_rpc(stats, args=("dummy_load",))
    for stage, map_names in (("round1_unmapped", False), ("round2_unmapped", False), ("round3_mapped", True)):
        llm.sleep(level=2)
        llm.wake_up(tags=["weights"])
        llm.collective_rpc(stats, args=(f"{stage}:after_wake",))
        emit("sync", {"stage": stage, **llm.collective_rpc(sync, args=(model_dir, map_names))[0]})
        llm.collective_rpc(stats, args=(f"{stage}:after_sync",))
        llm.wake_up(tags=["kv_cache"])
        probe_generation(llm, stage, prompt_ids)


if __name__ == "__main__":
    main()
