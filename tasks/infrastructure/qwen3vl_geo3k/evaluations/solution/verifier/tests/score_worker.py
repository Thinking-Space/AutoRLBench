#!/usr/bin/env python3
"""Public candidate worker: return measurements without references or grading logic."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False) + "\n")


def setup(workspace):
    repo = Path(workspace).resolve() / "verl"
    sys.path.insert(0, str(repo))
    import verl
    if not Path(verl.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Imported verl does not belong to the submitted workspace")
    return repo



def encode(processor, case, case_root, spec):
    from PIL import Image
    images = [Image.open(case_root / p).convert("RGB") for p in case["images"]]
    prompt = processor.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=images or None, return_tensors="pt", **spec["mm_processor_kwargs"])
    return inputs, images



def score(args):
    import functools
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from tensordict import NonTensorData, NonTensorStack, TensorDict
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer, Qwen3VLVisionBlock

    setup(args.workspace)
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode
    from verl.utils.tokenizer import hf_tokenizer
    from verl.workers.config import FSDPEngineConfig, HFModelConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    request = read(args.request)
    model = str(Path(args.workspace) / "models/Qwen3-VL-8B-Instruct")
    case_root = Path(args.workspace) / "data/parity"
    parameters = {"mm_processor_kwargs": request["mm_processor_kwargs"]}
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    device = torch.device("cuda", torch.cuda.current_device())
    # This is the submitted production factory, not a verifier-created substitute.
    config = HFModelConfig(path=model, use_remove_padding=True, use_fused_kernels=False,
                           override_config={"attn_implementation": "flash_attention_2"})
    processor = config.processor
    if processor is None or type(processor).__name__ != "Qwen3VLProcessor":
        raise RuntimeError("Expected a Qwen3VLProcessor")
    tokenizer = hf_tokenizer(model, local_files_only=True)
    worker = object.__new__(AgentLoopWorker)
    worker.processor, worker.tokenizer = processor, tokenizer
    worker.mm_processor_kwargs = parameters["mm_processor_kwargs"]

    # Match the training engine's fp32 parameter storage / bf16 computation;
    # keep RoPE buffers in fp32 to avoid a separate BF16-buffer precision defect.
    raw_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model, dtype=torch.float32, attn_implementation="flash_attention_2", local_files_only=True,
        trust_remote_code=False)
    apply_monkey_patch(raw_model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    module = FSDP(raw_model, device_id=device, use_orig_params=True,
                  mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                 buffer_dtype=torch.float32),
                  auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
                      transformer_layer_cls={Qwen3VLTextDecoderLayer, Qwen3VLVisionBlock}))
    module.eval()
    # Use production input preparation, causal labels, model forward and output
    # extraction. Only heavyweight optimizer/checkpoint initialization is omitted.
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.module = module
    engine.model_config = config
    engine.engine_config = FSDPEngineConfig(use_torch_compile=False)
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.pad_to_length = False
    engine._autocast_dtype = torch.bfloat16
    results = []
    for row in request["records"]:
        inputs, images = encode(processor, row, case_root, parameters)
        ids = torch.tensor([row["prompt_ids"] + row["response_ids"]])
        mask = torch.ones_like(ids)
        output = SimpleNamespace(multi_modal_data={"images": images} if images else {},
                                 mm_processor_kwargs=parameters["mm_processor_kwargs"])
        # Both calls are the real agent-loop methods used in the RL run.
        mm = worker._compute_multi_modal_inputs(output, ids)
        actual_grid = mm["image_grid_thw"].tolist() if images else None
        positions = worker._compute_position_ids(ids, mask, mm, parameters["mm_processor_kwargs"])
        nested_ids = torch.nested.as_nested_tensor([ids[0].to(device)], layout=torch.jagged)
        nested_positions = torch.nested.as_nested_tensor([positions[0].to(device)], layout=torch.jagged)
        mm_gpu = {k: v.to(device) if torch.is_tensor(v) else v for k, v in mm.items()}
        batch = TensorDict({"input_ids": nested_ids, "position_ids": nested_positions,
                            "temperature": torch.ones(1, device=device)}, batch_size=[1])
        batch["multi_modal_inputs"] = NonTensorStack(NonTensorData(mm_gpu))
        tu.assign_non_tensor(batch, use_remove_padding=True, use_fused_kernels=False,
                             pad_mode=DatasetPadMode.NO_PADDING, calculate_entropy=False)
        actual_inputs, _ = engine.prepare_model_inputs(batch)
        model_positions = actual_inputs["position_ids"]
        with torch.no_grad():
            _, output = engine.forward_step(batch, loss_function=None, forward_only=True)
        # Engine logits[i] predicts input_ids[i+1]. Include first response token.
        full = output["model_output"]["log_probs"].values()
        start, count = len(row["prompt_ids"]) - 1, len(row["response_ids"])
        logps = full[start:start + count].float().cpu().tolist()
        results.append({"name": row["name"], "response_ids": row["response_ids"],
                        "prompt_ids": inputs["input_ids"][0].tolist(),
                        "trainer_logps": logps, "image_grid_thw": actual_grid,
                        "model_positions": model_positions.detach().cpu().tolist()})
    if dist.get_rank() == 0:
        write(args.out, {"records": results})
    dist.barrier()
    dist.destroy_process_group()



def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", required=True)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
