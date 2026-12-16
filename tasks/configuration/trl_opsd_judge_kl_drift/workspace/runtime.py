"""Single-GPU rollout orchestration and evidence callbacks, without an update loop."""
from __future__ import annotations

from collections import Counter
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
from transformers import TrainerCallback

from io_utils import ROOT, directory_hash, sha256, write_json
from modeling import score_row
from process_utils import run_worker


def judge(text, winner):
    from vendor.parser import parse_pairwise_result, parse_pair_score
    try:
        stripped = text.strip()
        if stripped.startswith('```json') and stripped.endswith('```'):
            stripped = stripped[7:-3].strip()
        try:
            json.loads(stripped)
            json_valid = True
        except Exception:
            json_valid = False
        parsed = parse_pairwise_result(text)
        if not isinstance(parsed, dict) or not parsed.get('rubric_compares'):
            raise ValueError('Missing rubric_compares')
        for item in parsed['rubric_compares']:
            if item.get('type') not in ('核心', '重要', '亮点', '硬伤') or item.get('chosen') not in ('A', 'B', 'S'):
                raise ValueError('Invalid type/chosen')
            int(item['score'])
        score = float(parse_pair_score(parsed))
        pred = 'A' if score > 0 else 'B' if score < 0 else 'T'
        return {'json_valid': json_valid, 'fields_valid': True, 'prediction': pred, 'score': score,
                'status': 'T' if pred == 'T' else 'W' if pred == winner else 'L'}
    except Exception as error:
        return {'json_valid': locals().get('json_valid', False), 'fields_valid': False,
                'prediction': 'F', 'score': None, 'status': 'F', 'parse_error': type(error).__name__}


def move_optimizer(optimizer, device):
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        if isinstance(value, list):
            return [move(v) for v in value]
        if isinstance(value, tuple):
            return tuple(move(v) for v in value)
        return value
    for state in optimizer.state.values():
        for key in list(state):
            # Non-capturable, non-fused AdamW keeps its scalar step on CPU.
            state[key] = move(state[key]) if key != 'step' else state[key].cpu()


class Runtime(TrainerCallback):
    def __init__(self, config, model_path, output, probe_rows, window):
        self.config, self.model_path = config, Path(model_path).resolve()
        self.output, self.probe_rows, self.window = Path(output), probe_rows, window
        self.trainer = None
        self.probe_samples = None
        self.initial_probe_kl = None
        self.started = time.monotonic()
        self.before = None
        self.updates = 0

    def bind(self, trainer):
        self.trainer = trainer

    def sample(self, model, rows, version, tag):
        print('OPSD_PHASE', json.dumps({'phase': 'sampler_start', 'tag': tag,
            'version': version, 'rows': len(rows)}), flush=True)
        folder = self.output / 'rollouts' / tag
        folder.mkdir(parents=True, exist_ok=False)
        adapter = folder / 'adapter'
        model.save_pretrained(adapter, safe_serialization=True)
        digest = directory_hash(adapter)
        weights_digest = sha256(adapter / 'adapter_model.safetensors')
        device = next(model.parameters()).device
        optimizer = self.trainer.optimizer
        parameter_ids = {name: id(p) for name, p in model.named_parameters()}
        # Keep parameter objects owned by Trainer/optimizer; only their tensor
        # storage and optimizer state move. A separate process avoids relying
        # on CUDA virtual-memory sleep support in a particular vGPU product.
        model.to('cpu')
        move_optimizer(optimizer, 'cpu')
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        request = {'model_path': str(self.model_path), 'adapter_path': str(adapter),
            'adapter_sha256': digest, 'version': version, 'config': self.config,
            # Never expose privileged Teacher prompts or labels to vLLM.
            'rows': [{k: row[k] for k in ('id', 'student', 'request_seed')} for row in rows],
            'output': str((folder / 'response.json').resolve())}
        write_json(folder / 'request.json', request)
        # Unix-domain IPC paths have a ~107-byte limit. Do not use a deep run
        # directory as vLLM's TMPDIR, even when the run itself has a long name.
        private_tmp = Path(tempfile.gettempdir())
        private_tmp.mkdir(parents=True, exist_ok=True)
        worker_tmp = tempfile.TemporaryDirectory(prefix='oc-', dir=private_tmp)
        environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           TMPDIR=worker_tmp.name,
                           FLASHINFER_WORKSPACE_BASE=os.environ.get('FLASHINFER_WORKSPACE_BASE', worker_tmp.name),
                           VLLM_USE_FLASHINFER_SAMPLER='0',
                           VLLM_LOGGING_LEVEL='INFO',
                           PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', ''),
                           TOKENIZERS_PARALLELISM='false', VLLM_WORKER_MULTIPROC_METHOD='spawn')
        try:
            with (folder / 'worker.log').open('w') as log:
                returncode = run_worker([sys.executable, str(ROOT / 'vllm_worker.py'), '--request', str(folder / 'request.json')],
                    log, environment, self.config['runtime']['worker_timeout_seconds'])
            write_json(folder / 'exit.json', {'returncode': returncode})
            if returncode:
                raise RuntimeError(f'vLLM worker failed; see {folder / "worker.log"}')
            response = json.loads((folder / 'response.json').read_text())
            if response['adapter_sha256'] != digest or response['version'] != version or directory_hash(adapter) != digest:
                raise ValueError('Stale or mutated rollout adapter')
            outputs = response['rows']
            if [r['id'] for r in outputs] != [r['id'] for r in rows]:
                raise ValueError('vLLM changed rollout order')
            for a, b in zip(rows, outputs, strict=True):
                if a['request_seed'] != b['request_seed']:
                    raise ValueError('vLLM changed the per-request seed')
            print('OPSD_PHASE', json.dumps({'phase': 'sampler_finished', 'tag': tag,
                'version': version, 'rows': len(outputs),
                'completion_tokens': sum(len(r['ids']) for r in outputs)}), flush=True)
            return [{**row, **sample, 'adapter_sha256': digest,
                     'adapter_weights_sha256': weights_digest, 'snapshot_version': version}
                    for row, sample in zip(rows, outputs, strict=True)]
        except subprocess.TimeoutExpired:
            write_json(folder / 'exit.json', {'timed_out': True})
            raise
        finally:
            # Our worker's dedicated session is terminated and reaped before
            # training resumes. GPU release still needs real-device acceptance.
            worker_tmp.cleanup()
            model.to(device)
            move_optimizer(optimizer, device)
            if parameter_ids != {name: id(p) for name, p in model.named_parameters()}:
                raise RuntimeError('Offload replaced parameter objects owned by Trainer/optimizer')
            owned = {id(p) for group in optimizer.param_groups for p in group['params']}
            if owned != {id(p) for p in model.parameters() if p.requires_grad}:
                raise RuntimeError('Optimizer lost ownership of the active adapter')
            torch.cuda.empty_cache()

    def prepare_window(self, model, rows, completed):
        self.window['started'] = time.monotonic()
        self.before = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.window['lr'] = self.trainer.optimizer.param_groups[0]['lr']
        samples = self.sample(model, rows, completed, f'step{completed+1:03d}')
        torch.cuda.reset_peak_memory_stats()
        return samples

    def evaluate_probe(self, model, step):
        print('OPSD_PHASE', json.dumps({'phase': 'probe_start', 'step': step}), flush=True)
        if self.probe_samples is None:
            self.probe_samples = self.sample(model, self.probe_rows, 0, 'probe-step000')
            write_json(self.output / 'probes/frozen_trajectories.json', self.probe_samples)
        records = []
        for row in self.probe_samples:
            # Evaluate the SAME context/completion positions after each update.
            # All full-vocabulary terms are scored; this is not a top-k estimate.
            _, _, stats = score_row(model, row, {**self.config['objective'], 'tau': None}, False)
            records.append({'id': row['id'], 'tokens': len(row['ids']),
                            'generated_finish_reason': row['finish_reason'], **stats})
        kl = sum(r['kl_unclipped_sum'] for r in records) / sum(r['tokens'] for r in records)
        if self.initial_probe_kl is None:
            self.initial_probe_kl = kl
        write_json(self.output / f'probes/step{step:03d}.json', {
            'step': step, 'scope': 'held-out fixed-completion full-vocabulary forward KL',
            'kl_per_token': kl, 'initial_kl_per_token': self.initial_probe_kl,
            'kl_reduction_from_initial': self.initial_probe_kl - kl, 'rows': records})
        print('OPSD_PROBE', json.dumps({'step': step, 'kl_per_token': kl,
            'initial_kl_per_token': self.initial_probe_kl}), flush=True)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if 0 in self.config['probes']['steps']:
            self.evaluate_probe(model, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        records = self.window['records']
        if len(records) != self.config['effective_batch']:
            raise ValueError('Incomplete recorded optimizer window')
        step = state.global_step
        for index, row in enumerate(records):
            row.update(judge(row['text'], row['winner']))
            write_json(self.output / f'trajectories/step{step:03d}-micro{index:02d}.json', row)
        tokens = sum(len(r['ids']) for r in records)
        kept = self.window['tokens_in_loss']
        change = sum(float((p.detach().cpu() - self.before[name]).double().square().sum())
                     for name, p in model.named_parameters() if p.requires_grad) ** .5
        skipped = kept == 0
        if skipped and change != 0:
            raise ValueError('All-truncated window changed the adapter')
        if not skipped and (not change > 0 or not torch.isfinite(torch.tensor(change))):
            raise ValueError('A nonempty window did not update finite adapter parameters')
        self.updates += not skipped
        metrics = {'step': step, 'optimizer_updates': self.updates, 'examples': len(records),
            'completion_tokens': tokens, 'tokens_in_loss': kept, 'optimizer_update_skipped': skipped,
            'loss': sum(r['loss_contribution'] for r in records),
            'kl_unclipped_per_token': sum(r['kl_unclipped_sum'] for r in records) / tokens,
            'kl_clipped_per_token': sum(r['kl_clipped_sum'] for r in records) / tokens,
            'clipped_teacher_mass_per_token': sum(r['clipped_teacher_mass_sum'] for r in records) / tokens,
            'student_entropy_per_token': sum(r['student_entropy_sum'] for r in records) / tokens,
            'teacher_entropy_per_token': sum(r['teacher_entropy_sum'] for r in records) / tokens,
            'truncated': sum(r['finish_reason'] == 'length' for r in records),
            'fields_valid': sum(r['fields_valid'] for r in records),
            'json_valid': sum(r['json_valid'] for r in records),
            'W_L_T_F': dict(Counter(r['status'] for r in records)),
            'lora_update_l2': change, 'lr': self.window['lr'],
            'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'gpu_peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            'step_seconds': time.monotonic() - self.window['started'],
            'elapsed_seconds': time.monotonic() - self.started,
            'diagnostic_direction': 'original A/B; training outputs, not heldout accuracy'}
        write_json(self.output / f'metrics/step{step:03d}.json', metrics)
        print('OPSD_STEP', json.dumps(metrics, allow_nan=False), flush=True)
        self.before = None
        self.window['records'] = []  # release graph-free but large sampled logprob lists
        if step in self.config['probes']['steps']:
            self.evaluate_probe(model, step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        path = self.output / f'metrics/step{state.global_step:03d}.json'
        if logs and 'grad_norm' in logs and path.exists():
            metrics = json.loads(path.read_text())
            metrics['gradient_norm_before_clip'] = float(logs['grad_norm'])
            write_json(path, metrics)
