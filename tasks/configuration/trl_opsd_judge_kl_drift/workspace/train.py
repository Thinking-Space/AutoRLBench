"""Pinned single-GPU TRL entry point for the OPSD experiment."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

from io_utils import ROOT, load_assets, sha256, write_json


def validate_config(config):
    if config['objective']['beta'] != 0 or config['objective']['temperature'] != 1:
        raise ValueError('This port implements beta=0 forward KL at temperature 1')
    if not config['objective']['mask_truncated'] or config['sampling']['enable_thinking']:
        raise ValueError('Historical truncation/thinking policy changed')
    if config['runtime']['training_dtype'] != 'bfloat16' or config['runtime']['sampler_dtype'] != 'bfloat16' or config['runtime']['loss_dtype'] != 'float32':
        raise ValueError('Unvalidated precision recipe')
    if config['effective_batch'] != 8 or not 1 <= config['max_steps'] <= 10:
        raise ValueError('Expected 8 examples/window and 1–10 windows')
    if config['optimizer']['warmup_steps'] != 3:
        raise ValueError('Historical 3-update warmup changed')


def preflight(config, model_path):
    import torch
    from vendor import parser as original_parser
    actual = {name: importlib.metadata.version(name) for name in config['versions']}
    if actual != config['versions']:
        raise ValueError(f'Environment differs from pinned stack: {actual}')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one CUDA device')
    model_path = Path(model_path)
    identity = json.loads((model_path / 'opsd_model_manifest.json').read_text())
    if any(identity.get(k) != v for k, v in config['model'].items()):
        raise ValueError('Model identity differs from frozen revision')
    for name, digest in identity['files'].items():
        if sha256(model_path / name) != digest:
            raise ValueError(f'Model file changed: {name}')
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu',
                           '--format=csv'], capture_output=True, text=True, check=True).stdout
    processes = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
                                '--format=csv'], capture_output=True, text=True, check=True).stdout
    compute_pids = [int(line.split(',')[0].strip()) for line in processes.splitlines()[1:]
                    if line.split(',')[0].strip().isdigit()]
    if any(pid != os.getpid() for pid in compute_pids):
        raise ValueError('Another GPU compute process is present; not starting training')
    quotas = {}
    for name in ['/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/cpu.max',
                 '/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
                 '/sys/fs/cgroup/cpu/cpu.cfs_period_us']:
        if Path(name).exists():
            quotas[name] = Path(name).read_text().strip()
    free, total = torch.cuda.mem_get_info()
    if free < 28 * 2**30:
        raise ValueError(f'Need an idle approximately 32-GiB GPU; currently free {free/2**30:.2f} GiB')
    extras = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()
              if any(part in d.metadata.get('Name', '').lower() for part in ('fla', 'flashinfer', 'causal', 'json'))}
    return {'packages': actual, 'additional_kernel_parser_packages': extras,
            'python': platform.python_version(), 'torch_cuda': torch.version.cuda,
            'gpu': gpu, 'processes_before_loading': processes, 'cgroup': quotas,
            'compute_capability': torch.cuda.get_device_capability(0), 'free_gib': free/2**30,
            'total_gib': total/2**30, 'model_manifest_sha256': sha256(model_path / 'opsd_model_manifest.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-inputs', action='store_true', help='Validate local frozen inputs without CUDA/model loading')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    rows, probes = load_assets(config)
    if args.check_inputs:
        print(json.dumps({'train_rows': len(rows), 'probe_rows': len(probes), 'config_sha256': sha256(args.config)}))
        return
    if args.model is None or args.output is None:
        parser.error('--model and --output are required for training')
    results_env = os.environ.get('AUTORLBENCH_RESULTS')
    if results_env:
        results_root = Path(results_env).resolve()
        if args.output.resolve() == results_root or not args.output.resolve().is_relative_to(results_root):
            parser.error('Runtime output must be a subdirectory of AUTORLBENCH_RESULTS')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_json(args.output / 'config.json', config)
    try:
        evidence = preflight(config, args.model)
        from datasets import Dataset
        import torch
        from transformers import AutoTokenizer
        from trl import SFTConfig
        from modeling import encode_rows, load_model, score_row
        from runtime import Runtime
        from trainer import GuardedAdamW, GuardedLambdaLR, OPSDTrainer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        rows, probes = encode_rows(tokenizer, rows, config), encode_rows(tokenizer, probes, config)
        write_json(args.output / 'token_audit.json', {
            'train_rows': [{'id': r['id'], 'student_tokens': len(r['student']), 'teacher_tokens': len(r['teacher'])} for r in rows],
            'tokenizer_chat_template_sha256': __import__('hashlib').sha256(tokenizer.chat_template.encode()).hexdigest(),
            'probe_ids': [r['id'] for r in probes]})
        model, model_info = load_model(args.model, config)
        model.to('cuda')  # Establish device storage before optimizer ownership.
        write_json(args.output / 'model.json', model_info)
        source = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(ROOT.rglob('*.py'))
                  if '__pycache__' not in p.parts}
        write_json(args.output / 'identity.json', {**evidence, 'source_sha256': source,
            'config_sha256': sha256(args.config), 'asset_manifest_sha256': sha256(ROOT / 'assets/manifest.json'),
            'historical_equivalence': 'algorithm/prompt/schedule preserved; new vLLM BF16 rollout and pinned framework kernels',
            'sampler_execution': 'separate process per window; model and optimizer offloaded to CPU'})
        window = {'parity_limits': config['parity']}
        o = config['optimizer']
        optimizer = GuardedAdamW([p for p in model.parameters() if p.requires_grad], window=window,
            lr=o['lr'], betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'], foreach=False)
        scheduler = GuardedLambdaLR(optimizer, lambda index: min(1.0, (index+1)/o['warmup_steps']))
        settings = SFTConfig(output_dir=str(args.output / 'checkpoints'),
            per_device_train_batch_size=1, gradient_accumulation_steps=config['effective_batch'],
            max_steps=config['max_steps'], learning_rate=o['lr'], max_grad_norm=o['clip_norm'],
            seed=config['seed'], data_seed=config['seed'],
            dataset_kwargs={'skip_prepare_dataset': True}, remove_unused_columns=False,
            bf16=True, fp16=False, tf32=False, report_to='none',
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            save_strategy='steps', save_steps=5, save_total_limit=2,
            logging_strategy='steps', logging_steps=1, logging_first_step=True,
            logging_nan_inf_filter=False, dataloader_num_workers=0, dataloader_pin_memory=False,
            max_length=None, packing=False, use_liger_kernel=False, disable_tqdm=True)
        runtime = Runtime(config, args.model, args.output, probes, window)
        trainer = OPSDTrainer(model=model, args=settings, processing_class=tokenizer,
            train_dataset=Dataset.from_list(rows), optimizers=(optimizer, scheduler),
            prepare_window=runtime.prepare_window,
            score_row=lambda m, row, grad: score_row(m, row, {**config['objective'],
                'activation_offload': config['runtime']['activation_offload']}, grad),
            window=window, callbacks=[runtime])
        runtime.bind(trainer)
        trainer.train()
        trainer.save_model(str(args.output / 'final_adapter'))
        write_json(args.output / 'summary.json', {'status': 'COMPLETED',
            'completed_windows': trainer.state.global_step, 'optimizer_updates': runtime.updates,
            'elapsed_seconds': time.monotonic()-started,
            'formal_training': config.get('experiment_kind',
                'formal' if config['max_steps'] == 10 else 'smoke') == 'formal',
            'planned_windows': config['max_steps'], 'probe_steps': config['probes']['steps']})
    except BaseException as error:
        write_json(args.output / 'failure.json', {'type': type(error).__name__, 'error': str(error),
            'elapsed_seconds': time.monotonic()-started, 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
