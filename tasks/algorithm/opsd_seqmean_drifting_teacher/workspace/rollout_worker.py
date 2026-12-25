"""One student-only rollout window; process exit releases the vLLM engine."""
import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

from common import adapter_identity, event, write_json


def session_memory():
    """A dedicated-session snapshot, not a peak measurement."""
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True)
    used = 0
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(',')]
        if len(fields) != 2 or not all(value.isdigit() for value in fields):
            continue
        pid, mib = map(int, fields)
        try:
            if os.getsid(pid) == os.getsid(0) and os.getpgid(pid) == os.getpgrp():
                used += mib
        except ProcessLookupError:
            continue
    return {'session_gpu_memory_mib_after_generation': used,
            'memory_scope': 'dedicated session snapshot; not peak memory'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if adapter_identity(request['adapter_path']) != request['adapter_identity']:
        raise ValueError('Rollout adapter bytes changed')
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    config = request['config']
    runtime = config['runtime']
    if os.environ.get('VLLM_USE_FLASHINFER_SAMPLER') != '0':
        raise ValueError('Use the same native sampling path as task2')
    started = time.monotonic()
    event('ROLLOUT_ENGINE_START')
    engine = LLM(
        model=request['model_path'], tokenizer=request['model_path'],
        dtype='bfloat16', tensor_parallel_size=1,
        max_model_len=config['max_context_tokens'],
        gpu_memory_utilization=runtime['gpu_memory_utilization'],
        max_num_seqs=config['sampling_concurrency'],
        max_num_batched_tokens=runtime['max_num_batched_tokens'],
        enable_chunked_prefill=True, enable_prefix_caching=False,
        enforce_eager=runtime['enforce_eager'],
        enable_lora=True, max_lora_rank=config['lora']['rank'], max_loras=1,
        limit_mm_per_prompt={'image': 0, 'video': 0}, seed=config['seed'])
    initialized = time.monotonic() - started
    graph_mode = str(engine.llm_engine.vllm_config.compilation_config.cudagraph_mode)
    event('ROLLOUT_ENGINE_READY', engine_init_seconds=initialized, cudagraph_mode=graph_mode)
    adapter = LoRARequest('window-' + str(request['version']), request['version'] + 1,
                          request['adapter_path'])
    items = request['items']
    # Only the ordinary student prompt enters this process. There is no
    # privileged Teacher prompt, reference label, or prompt-logprob request.
    if any(set(item) != {'id', 'prompt', 'seed'} for item in items):
        raise ValueError('Unexpected information in student rollout request')
    params = [SamplingParams(
        n=1, temperature=config['temperature'], top_p=config['top_p'], top_k=-1,
        presence_penalty=0., frequency_penalty=0., max_tokens=request['max_tokens'],
        stop_token_ids=[248046, 248044], seed=item['seed'], logprobs=1)
        for item in items]
    started = time.monotonic()
    outputs = engine.generate([{'prompt_token_ids': item['prompt']} for item in items],
                              sampling_params=params, lora_request=adapter, use_tqdm=False)
    elapsed = time.monotonic() - started
    if len(outputs) != len(items):
        raise ValueError('vLLM changed the number of student completions')
    result = []
    for item, output in zip(items, outputs, strict=True):
        if list(output.prompt_token_ids) != item['prompt'] or len(output.outputs) != 1:
            raise ValueError('vLLM changed prompt order or completions per prompt')
        sample = output.outputs[0]
        ids = list(sample.token_ids)
        if not ids or sample.finish_reason not in ('stop', 'length') or sample.logprobs is None:
            raise ValueError('Empty or incomplete student response')
        scores = [float(row[token].logprob)
                  for row, token in zip(sample.logprobs, ids, strict=True)]
        if any(not math.isfinite(value) or value > 1e-5 for value in scores):
            raise ValueError('Invalid selected-token logprob')
        if isinstance(sample.stop_reason, int) and ids[-1] != sample.stop_reason:
            raise ValueError('Stop token omitted from completion')
        result.append({'id': item['id'], 'ids': ids, 'text': sample.text,
                       'sampler_logprobs': scores, 'finish_reason': sample.finish_reason,
                       'stop_reason': sample.stop_reason, 'seed': item['seed']})
    try:
        memory = session_memory()
    except Exception as error:
        memory = {'memory_observation_error': type(error).__name__ + ': ' + str(error)}
    write_json(request['output'], {
        'items': result, 'adapter_identity': request['adapter_identity'],
        'version': request['version'], 'pid': os.getpid(),
        'engine_init_seconds': initialized, 'generation_seconds': elapsed,
        'output_tokens_per_second': sum(len(item['ids']) for item in result) / elapsed,
        'cudagraph_mode': graph_mode, 'enforce_eager': runtime['enforce_eager'],
        'max_num_seqs': config['sampling_concurrency'], **memory})


if __name__ == '__main__':
    main()
