#!/usr/bin/env python3
"""Offline functional check of a locally produced HF export, not a learning grader."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(1234)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, loading = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", output_loading_info=True,
    )
    model.eval()
    assert not loading.get("missing_keys"), loading
    assert not loading.get("unexpected_keys"), loading
    assert not loading.get("mismatched_keys"), loading
    assert not loading.get("error_msgs"), loading
    finite_parameters = all(torch.isfinite(p).all().item() for p in model.parameters())
    assert finite_parameters, "Export contains nonfinite parameters"
    rows = pq.read_table(args.test_data).slice(0, 4).to_pylist()
    outputs = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["question"]}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
            logits = model(**inputs).logits[:, -1].float()
            assert torch.isfinite(logits).all().item(), "Nonfinite output logits"
            generated = model.generate(
                **inputs, max_new_tokens=512, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_ids = generated[0, inputs["input_ids"].shape[1]:].tolist()
            result = {
                "test_row": index, "question": row["question"],
                "reference_answer": row["answer"], "generated_token_ids": new_ids,
                "generated_text": tokenizer.decode(new_ids, skip_special_tokens=True),
                "finite_logits": True, "logits_std": logits.std().item(),
                "hit_token_limit": len(new_ids) == 512,
            }
            outputs.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    record = {
        "status": "COMPLETED_LOAD_AND_GENERATION_PROBE",
        "scope": "Four natural GSM8K test prompts; finite outputs alone do not imply healthy inference or learning",
        "degenerate_logits_observed": any(output["logits_std"] == 0.0 for output in outputs),
        "model": str(args.model.resolve()),
        "loading_info": {key: sorted(value) if isinstance(value, set) else value for key, value in loading.items()},
        "parameters_finite": finite_parameters, "seed": 1234,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda": torch.version.cuda, "attention": "sdpa", "dtype": "bfloat16",
        "test_data": str(args.test_data.resolve()),
        "test_data_sha256": hashlib.sha256(args.test_data.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hf_index_sha256": hashlib.sha256((args.model / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "generation": {"do_sample": False, "enable_thinking": False, "max_new_tokens": 512},
        "outputs": outputs,
    }
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
