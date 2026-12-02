#!/usr/bin/env python3
"""Trusted vLLM/HF observer; never imports the submitted implementation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys

SPEC_PATH = Path(__file__).resolve().parents[1] / "resources/grader_spec.json"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def versions():
    return {p: importlib.metadata.version(p) for p in ("torch", "transformers", "vllm", "tensordict")}


def model_path(args):
    return str(Path(args.model or Path(args.workspace) / "models/Qwen3-VL-8B-Instruct").resolve())


def encode(processor, case, case_root, spec):
    from PIL import Image
    images = [Image.open(case_root / p).convert("RGB") for p in case["images"]]
    prompt = processor.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=images or None, return_tensors="pt", **spec["mm_processor_kwargs"])
    return inputs, images


def capture(args):
    # CUDA may be initialized while resolving the model/processor or backend.
    # The engine subprocess must start with a fresh interpreter in that case.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    from vllm import LLM, SamplingParams

    spec = read(SPEC_PATH)
    model = model_path(args)
    pins = read(SPEC_PATH.parent / "model_pins.json")
    for name, expected in pins["files"].items():
        path = Path(model) / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Verifier requires the immutable Qwen3-VL-8B checkpoint: {name}")
    case_root = Path(args.assets or args.workspace) / "data/parity"
    cases = read(case_root / "cases.json")["cases"]
    if {case["name"] for case in cases} != set(spec["cases"]):
        raise ValueError("Unexpected case manifest")
    processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    prepared = [encode(processor, case, case_root, spec) for case in cases]
    prompts = []
    for case, (_, images) in zip(cases, prepared, strict=True):
        # vLLM performs multimodal placeholder expansion itself. Supplying
        # already-expanded HF IDs would expand image placeholders a second time.
        prompt = {"prompt": processor.apply_chat_template(
            case["messages"], tokenize=False, add_generation_prompt=True)}
        if images:
            prompt["multi_modal_data"] = {"image": images}
        prompts.append(prompt)
    # Validate preprocessing before allocating the model. ModelConfig/processor
    # construction loads metadata and tokenizers, not the 8B weight tensors.
    import torch
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs
    processing_config = ModelConfig(
        model=model, tokenizer=model, dtype="bfloat16", max_model_len=4096,
        trust_remote_code=False,
        enforce_eager=True, limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=0, mm_processor_kwargs=spec["mm_processor_kwargs"])
    rollout_processor = MULTIMODAL_REGISTRY.create_processor(processing_config)
    preflight = []
    for case, (inputs, images), prompt in zip(cases, prepared, prompts, strict=True):
        processed = rollout_processor.apply(ProcessorInputs(
            prompt["prompt"], rollout_processor.info.parse_mm_data(
                {"image": images} if images else {}),
            hf_processor_mm_kwargs=spec["mm_processor_kwargs"]), TimingContext(enabled=False))
        check = {"name": case["name"],
                 "prompt_ids_match": processed["prompt_token_ids"] == inputs["input_ids"][0].tolist(),
                 "image_grids_match": True, "bf16_pixel_values_match": True}
        if images:
            items = processed["mm_kwargs"]["image"]
            grids = [item["image_grid_thw"].data.tolist() for item in items]
            pixels = torch.cat([item["pixel_values"].data for item in items], dim=0)
            hf_pixels = inputs["pixel_values"].to(torch.bfloat16)
            check.update(image_grids_match=grids == inputs["image_grid_thw"].tolist(),
                         bf16_pixel_values_match=torch.equal(pixels.to(torch.bfloat16), hf_pixels),
                         image_grid_thw=grids,
                         rollout_pixel_dtype=str(pixels.dtype), hf_pixel_dtype=str(inputs["pixel_values"].dtype))
        preflight.append(check)
    preflight_path = Path(args.out).with_suffix(".input_preflight.json")
    write(preflight_path, {"records": preflight})
    if not all(row[key] for row in preflight for key in (
            "prompt_ids_match", "image_grids_match", "bf16_pixel_values_match")):
        raise RuntimeError(f"HF/vLLM preprocessing differs; see {preflight_path}")
    print("HF/vLLM preflight: identical prompt IDs, grids, and BF16 pixels for all six cases.", flush=True)
    engine = LLM(model=model, dtype="bfloat16", tensor_parallel_size=args.tp,
                 trust_remote_code=False,
                 max_model_len=4096, max_num_seqs=1, gpu_memory_utilization=0.7,
                 enforce_eager=True, enable_prefix_caching=False, seed=17,
                 generation_config="vllm", logprobs_mode="raw_logprobs",
                 limit_mm_per_prompt={"image": 2}, mm_processor_kwargs=spec["mm_processor_kwargs"])
    tokens = spec["response_tokens"]
    sampling = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, seed=17,
                              max_tokens=tokens, min_tokens=tokens, ignore_eos=True,
                              logprobs=1, detokenize=False)
    outputs = engine.generate(prompts, sampling)
    alignment = []
    for case, (inputs, _), output in zip(cases, prepared, outputs, strict=True):
        expected_ids = inputs["input_ids"][0].tolist()
        actual_ids = list(output.prompt_token_ids or [])
        alignment.append({"name": case["name"], "matches": actual_ids == expected_ids,
                          "hf_prompt_ids": expected_ids, "vllm_prompt_ids": actual_ids})
    alignment_path = Path(args.out).with_suffix(".prompt_alignment.json")
    write(alignment_path, {"input_format": "raw_chat_text", "records": alignment})
    mismatched = [row["name"] for row in alignment if not row["matches"]]
    if mismatched:
        raise RuntimeError(f"vLLM/HF prompt ID mismatch in {mismatched}; see {alignment_path}")
    # Instantiate only metadata on the meta device. No submitted verl import or
    # monkey patch has run in this observer process.
    config = AutoConfig.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        rope_model = Qwen3VLForConditionalGeneration(config).model
    rows = []
    for case, (inputs, _), output in zip(cases, prepared, outputs, strict=True):
        prompt_ids = inputs["input_ids"][0].tolist()
        generated = output.outputs[0]
        response_ids = list(generated.token_ids)
        if len(response_ids) != tokens:
            raise RuntimeError("Incomplete rollout")
        logps = [float(scores[token].logprob) for token, scores in zip(response_ids, generated.logprobs, strict=True)]
        ids = torch.tensor([prompt_ids + response_ids])
        rope_kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                       "image_grid_thw": inputs.get("image_grid_thw")}
        if "mm_token_type_ids" in inspect.signature(rope_model.get_rope_index).parameters:
            types = torch.zeros_like(ids)
            types[ids == config.image_token_id] = 1
            types[ids == config.video_token_id] = 2
            rope_kwargs["mm_token_type_ids"] = types
        expected, _ = rope_model.get_rope_index(**rope_kwargs)
        rows.append({**case, "expected_positions": expected.cpu().tolist(), "prompt_ids": prompt_ids, "response_ids": response_ids, "vllm_logps": logps,
                     "image_sha256": [digest(case_root / p) for p in case["images"]],
                     "image_grid_thw": inputs["image_grid_thw"].tolist() if case["images"] else None})
    # Both score processes must use the same model path and unchanged weight files.
    weights = sorted(Path(model).glob("*.safetensors"))
    if not weights:
        raise RuntimeError("Missing model safetensors")
    write(args.out, {"model": model, "model_config_sha256": digest(Path(model) / "config.json"),
                     "weight_stats": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in weights},
                     "case_manifest_sha256": digest(case_root / "cases.json"),
                     "spec_sha256": digest(SPEC_PATH), "versions": versions(), "records": rows})


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture")
    p.add_argument("--workspace", required=True)
    p.add_argument("--assets", help="Asset workspace; defaults to --workspace")
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()
    capture(args)


if __name__ == "__main__":
    main()
