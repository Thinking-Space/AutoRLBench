#!/usr/bin/env python3
"""Fresh-process, deterministic forward comparison of two local HF models."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = (
    "What is 17 plus 25? Explain briefly.",
    "A box contains 8 bags with 6 apples each. How many apples are there?",
    "Solve 3*x + 7 = 22.",
    "A runner covers 12 kilometers in 2 hours. What is the average speed?",
)


def evaluate(directory, tokenizer):
    model, loading = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", output_loading_info=True,
    )
    errors = {k: loading.get(k, []) for k in
              ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
    if any(errors.values()):
        raise ValueError("Fresh model load is incomplete: " + str(errors))
    model.eval()
    outputs = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for prompt in PROMPTS:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
            logits = model(**inputs).logits[:, -1].float().cpu()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Nonfinite fresh-load logits")
            outputs.append(logits)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.reference, local_files_only=True, trust_remote_code=False)
    reference = evaluate(args.reference, tokenizer)
    saved = evaluate(args.saved, tokenizer)
    pairs = [{"max_abs_diff": float((a - b).abs().max()),
              "equal": bool(torch.allclose(a, b, atol=args.atol, rtol=args.rtol))}
             for a, b in zip(reference, saved)]
    equal = all(p["equal"] for p in pairs)
    payload = {"status": "PASS" if equal else "FAIL", "tensors_equal": equal,
               "prompts": len(pairs), "max_abs_logits_diff": max(p["max_abs_diff"] for p in pairs),
               "all_finite": True, "loading_errors": [], "pairs": pairs,
               "scope": "Identical local saved and pre-offload trained parameters; deterministic forward only, no accuracy claim",
               "attention": "math_sdpa", "torch": torch.__version__,
               "atol": args.atol, "rtol": args.rtol}
    with args.out.open("x") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
