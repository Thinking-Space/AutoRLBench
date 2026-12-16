"""One isolated vLLM rollout window; process exit releases all GPU allocations."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import time
from pathlib import Path

from io_utils import directory_hash, write_json


def session_memory():
    """Observe this worker session without vLLM callable/pickle RPC."""
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                     '--format=csv,noheader,nounits'], text=True)
    memory = 0
    for line in output.splitlines():
        values = [value.strip() for value in line.split(',')]
        if len(values) != 2 or not all(value.isdigit() for value in values):
            continue
        pid, mib = map(int, values)
        try:
            if os.getsid(pid) == os.getsid(0) and os.getpgid(pid) == os.getpgrp():
                memory += mib
        except ProcessLookupError:
            continue
    name = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    return {'gpu_name': name, 'session_gpu_memory_mib_after_generation': memory,
            'memory_scope': 'nvidia-smi snapshot of this dedicated session; not a peak measurement'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    adapter = Path(request['adapter_path'])
    if directory_hash(adapter) != request['adapter_sha256']:
        raise ValueError('Sampler adapter bytes changed')
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    config = request['config']
    runtime, sampling = config['runtime'], config['sampling']
    if runtime['sampler_implementation'] != 'pytorch_native' or os.environ.get('VLLM_USE_FLASHINFER_SAMPLER') != '0':
        raise ValueError('Use the pinned PyTorch-native sampling path')
    # No Trainer model resides on GPU during this process. No quantization,
    # prefix cache, speculative decoding or FP8 KV changes the recipe.
    initialized = time.monotonic()
    print('OPSD_WORKER_PHASE engine_start', flush=True)
    engine = LLM(model=request['model_path'], tokenizer=request['model_path'],
        dtype=runtime['sampler_dtype'], tensor_parallel_size=1,
        max_model_len=sampling['max_model_len'], enable_lora=True,
        max_lora_rank=config['lora']['rank'], max_loras=1,
        gpu_memory_utilization=runtime['gpu_memory_utilization'],
        max_num_seqs=runtime['max_num_seqs'], max_num_batched_tokens=4096,
        enable_prefix_caching=False, enable_chunked_prefill=True,
        enforce_eager=runtime.get('enforce_eager', True),
        limit_mm_per_prompt={'image': 0, 'video': 0}, seed=config['seed'])
    engine_init_seconds = time.monotonic() - initialized
    graph_mode = str(engine.llm_engine.vllm_config.compilation_config.cudagraph_mode)
    print('OPSD_WORKER_PHASE engine_ready', json.dumps({
        'seconds': engine_init_seconds, 'cudagraph_mode': graph_mode,
        'max_num_seqs': runtime['max_num_seqs']}), flush=True)
    lora = LoRARequest(f"window-{request['version']}", request['version'] + 1, str(adapter))
    rows = request['rows']
    params = [SamplingParams(n=1, temperature=sampling['temperature'], top_p=sampling['top_p'],
        top_k=sampling['top_k'], presence_penalty=0.0, frequency_penalty=0.0,
        max_tokens=sampling['max_tokens'], stop_token_ids=sampling['stop_token_ids'],
        seed=row['request_seed'], logprobs=1) for row in rows]
    generated = time.monotonic()
    results = engine.generate([{'prompt_token_ids': row['student']} for row in rows],
                              sampling_params=params, lora_request=lora, use_tqdm=False)
    generation_seconds = time.monotonic() - generated
    output = []
    for row, result in zip(rows, results, strict=True):
        if list(result.prompt_token_ids) != row['student'] or len(result.outputs) != 1:
            raise ValueError('vLLM prompt/order/one-completion contract failed')
        completion = result.outputs[0]
        ids = list(completion.token_ids)
        if not ids or completion.finish_reason not in ('stop', 'length') or completion.logprobs is None:
            raise ValueError('Empty or unfinished rollout')
        if len(completion.logprobs) != len(ids):
            raise ValueError('Missing chosen-token logprobs')
        logps = [float(entry[token].logprob) for token, entry in zip(ids, completion.logprobs, strict=True)]
        if any(not math.isfinite(lp) or lp > 1e-5 for lp in logps):
            raise ValueError('Invalid sampled-token logprob')
        if isinstance(completion.stop_reason, int) and ids[-1] != completion.stop_reason:
            raise ValueError('Stop-token IDs were omitted from the completion')
        output.append({'id': row['id'], 'ids': ids, 'text': completion.text,
                       'finish_reason': completion.finish_reason, 'stop_reason': completion.stop_reason,
                       'sampler_logprobs': logps, 'request_seed': row['request_seed']})
    import torch
    try:
        memory = session_memory()
    except Exception as error:
        # Optional observation must not discard successfully generated evidence.
        memory = {'memory_observation_error': type(error).__name__ + ': ' + str(error)}
    write_json(request['output'], {'rows': output, 'version': request['version'],
        'adapter_sha256': request['adapter_sha256'], 'pid': os.getpid(),
        'torch': torch.__version__, 'vllm': importlib.metadata.version('vllm'),
        'engine_init_seconds': engine_init_seconds, 'generation_seconds': generation_seconds,
        'output_tokens_per_second': sum(len(r['ids']) for r in output) / generation_seconds,
        'enforce_eager': runtime.get('enforce_eager', True), 'cudagraph_mode': graph_mode,
        'max_num_seqs': runtime['max_num_seqs'],
        **memory})


if __name__ == '__main__':
    main()
