"""Single-GPU sampled-token OPSD experiment using the TRL optimizer lifecycle."""
import argparse
from collections import Counter
import json
import random
from pathlib import Path
import time
import traceback
import numpy as np
from datasets import Dataset
import torch
from transformers import TrainerCallback
from trl import SFTConfig
from common import adapter_identity, event, gpu_memory, write_json
from modeling import load_model, move_optimizer, release_cuda, selected_logprobs
from output_parser import judgement
from rollout_sampler import WindowSampler
from trainer import OPSDTrainer


def difference(left, right):
    delta = torch.tensor(left, dtype=torch.float32) - torch.tensor(right, dtype=torch.float32)
    return {'mean_abs': delta.abs().mean().item(), 'p99_abs': delta.abs().quantile(.99).item(),
            'max_abs': delta.abs().max().item(), 'signed_mean': delta.mean().item(), 'tokens': delta.numel()}

def save_adapter(model, path):
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    return adapter_identity(path)

class RolloutCoordinator:
    def __init__(self, args, sampler):
        self.args, self.sampler = args, sampler
        self.trainer = None
        self.records = []
        self.step = 0
        self.timings = {}

    def prepare_window(self, model, rows):
        self.step += 1
        self.started = time.monotonic()
        self.records = []
        self.before = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
        parameter_ids = {name: id(p) for name, p in model.named_parameters()}
        model.to('cpu')
        move_optimizer(self.trainer.optimizer, 'cpu')
        release_cuda()
        started = time.monotonic()
        before_spawn = gpu_memory()
        adapter = self.args.output / 'adapters' / f'v{self.step - 1:03d}'
        identity = save_adapter(model, adapter)
        output = self.sampler.generate(adapter, identity, [
            {'id': row['id'], 'prompt': row['student'], 'seed': row['seed']} for row in rows],
            self.args.max_tokens, self.step - 1)
        after_exit = gpu_memory()
        model.to('cuda')
        move_optimizer(self.trainer.optimizer, 'cuda')
        release_cuda()
        if parameter_ids != {name: id(p) for name, p in model.named_parameters()}:
            raise RuntimeError('Offload replaced parameters owned by Trainer')
        owned = {id(p) for group in self.trainer.optimizer.param_groups for p in group['params']}
        if owned != {id(p) for p in model.parameters() if p.requires_grad}:
            raise RuntimeError('Optimizer lost ownership of the current adapter')
        samples = output['items']
        memory = {'strategy': 'process_exit', 'before_spawn': before_spawn,
                  'after_worker_exit': after_exit, 'hf_resident': gpu_memory(),
                  'session_gpu_memory_mib_after_generation': output.get('session_gpu_memory_mib_after_generation'),
                  'memory_scope': output.get('memory_scope', output.get('memory_observation_error')),
                  'worker_exit_returncode': 0}
        self.timings = {'sampling_seconds': time.monotonic() - started}
        self.memory = memory
        torch.cuda.reset_peak_memory_stats()
        prepared = []
        for row, sample in zip(rows, samples, strict=True):
            if row['id'] != sample['id'] or not sample['ids']:
                raise ValueError('Sample identity mismatch or empty sample')
            started = time.monotonic()
            old = selected_logprobs(model, row['student'], sample['ids']).cpu().tolist()
            # Reference policy scores the same completion under privileged context.
            with model.disable_adapter():
                teacher = selected_logprobs(model, row['teacher'], sample['ids']).cpu().tolist()
            sampling_parity = difference(sample['sampler_logprobs'], old)
            item = {**row, **sample, 'old_logps': old, 'teacher_logps': teacher,
                    'adapter_identity': identity, 'sampling_parity': sampling_parity,
                    'scoring_seconds': time.monotonic() - started,
                    **judgement(sample['text'], row['winner'])}
            write_json(self.args.output / 'samples' / f'step{self.step:03d}' / (row['id'] + '.json'), item)
            prepared.append(item)
            event('SCORED_ROW', step=self.step, id=row['id'], tokens=len(sample['ids']),
                  scoring_seconds=item['scoring_seconds'], sampling_parity=sampling_parity)
        return prepared

    def on_micro(self, row, current, old, teacher, loss, mismatch):
        record = {'step': self.step, 'row_id': row['id'], 'request_seed': row['seed'],
                  'completion_tokens': len(row['ids']), 'truncated': row['finish_reason'] == 'length',
                  'fields_valid': row['fields_valid'], 'json_valid': row['json_valid'],
                  'status': row['status'], 'loss_contribution': loss.item(),
                  'sampled_reverse_kl': (old - teacher).mean().item(),
                  'advantage_abs_mean': (teacher - old).abs().mean().item(),
                  'recompute_mean': mismatch.mean().item(), 'recompute_max': mismatch.max().item(),
                  'sampling_parity': row['sampling_parity']}
        self.records.append(record)
        write_json(self.args.output / 'trajectories' / f'step{self.step:03d}-{len(self.records)-1:02d}.json', record)
        event('TRAIN_MICRO', **record)

class EvidenceCallback(TrainerCallback):
    def __init__(self, coordinator):
        self.run = coordinator
        self.results = []

    def evaluate_probe(self, model, step):
        run = self.run
        if run.args.mode != 'train' or step not in (0, 5, 10, 15, 20):
            return
        rows = run.args.probe_rows
        event('HELDOUT_START', step=step, examples=len(rows))
        states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                  torch.cuda.get_rng_state_all())
        parameter_ids = {name: id(p) for name, p in model.named_parameters()}
        identity_before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                           if p.requires_grad}
        model.to('cpu')
        move_optimizer(run.trainer.optimizer, 'cpu')
        release_cuda()
        path = run.args.output / 'adapters' / f'probe{step:03d}'
        identity = save_adapter(model, path)
        try:
            response = run.sampler.generate(path, identity, [
                {'id': row['id'], 'prompt': row['student'], 'seed': row['seed']} for row in rows],
                run.args.max_tokens, step, tag=f'probe{step:03d}')
        finally:
            model.to('cuda')
            move_optimizer(run.trainer.optimizer, 'cuda')
            release_cuda()
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            torch.cuda.set_rng_state_all(states[3])
        if parameter_ids != {name: id(p) for name, p in model.named_parameters()}:
            raise RuntimeError('Probe offload replaced parameter objects')
        if any(not torch.equal(p.detach().cpu(), identity_before[name])
               for name, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError('Heldout probe changed trainable parameters')
        items = response['items']
        result = {'step': step, 'examples': len(items),
                  'completion_tokens': sum(len(row['ids']) for row in items),
                  'truncated': sum(row['finish_reason'] == 'length' for row in items),
                  'adapter_identity': identity, 'training_rng_restored': True,
                  'row_ids': [row['id'] for row in items],
                  'scope': 'heldout student generation only; never used for an update'}
        result['mean_completion_tokens'] = result['completion_tokens'] / result['examples']
        result['truncation_rate'] = result['truncated'] / result['examples']
        write_json(run.args.output / 'probes' / f'step{step:03d}.json', result)
        event('HELDOUT_COMPLETE', **result)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.evaluate_probe(model, 0)

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kwargs):
        parameters = [p for p in model.parameters() if p.requires_grad]
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise ValueError('A frozen base parameter received a gradient')
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError('Missing or non-finite LoRA gradients')
        norm = torch.stack([p.grad.float().norm() for p in parameters]).norm().item()
        self.pre_step = {'gradient_norm_after_clip': norm, 'lr': optimizer.param_groups[0]['lr'],
                         'gradient_dtype': sorted({str(p.grad.dtype) for p in parameters})}

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        run = self.run
        with torch.no_grad():
            update = sum((parameter.detach().cpu() - run.before[name]).double().square().sum().item()
                         for name, parameter in model.named_parameters() if name in run.before) ** .5
        if update <= 0 or not torch.isfinite(torch.tensor(update)):
            raise ValueError('Optimizer did not produce a finite nonzero LoRA update')
        records = run.records
        if len(records) != run.args.batch:
            raise ValueError('Incorrect number of accumulated trajectories')
        result = {'step': state.global_step, 'examples': len(records),
                  'completion_tokens': sum(row['completion_tokens'] for row in records),
                  'truncated': sum(row['truncated'] for row in records),
                  'fields_valid': sum(row['fields_valid'] for row in records),
                  'json_valid': sum(row['json_valid'] for row in records),
                  'W_L_T_F': dict(Counter(row['status'] for row in records)),
                  'loss': sum(row['loss_contribution'] for row in records),
                  'sampled_reverse_kl': sum(row['sampled_reverse_kl'] for row in records) / len(records),
                  'lora_update_l2': update, 'step_seconds': time.monotonic() - run.started,
                  'sampling_seconds': run.timings['sampling_seconds'],
                  'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'gpu_peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                  'memory_switch': run.memory,
                  'row_ids': [row['row_id'] for row in records], **self.pre_step}
        self.results.append(result)
        write_json(run.args.output / 'metrics' / f'step{state.global_step:03d}.json', result)
        event('OPSD_STEP', **result)
        self.evaluate_probe(model, state.global_step)
        if run.args.stop_after and state.global_step >= run.args.stop_after:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.results and logs:
            self.results[-1].setdefault('trainer_log', {}).update(logs)
            write_json(self.run.args.output / 'metrics' / f'step{state.global_step:03d}.json', self.results[-1])

def train(args, sampler, model, tokenizer, rows):
    model.to('cuda')
    coordinator = RolloutCoordinator(args, sampler)
    callback = EvidenceCallback(coordinator)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, betas=(.9, .999), eps=1e-12,
                                 weight_decay=0., foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step + 1) / 3))
    config = SFTConfig(
        output_dir=str(args.output / 'checkpoints'), per_device_train_batch_size=1,
        gradient_accumulation_steps=args.batch, max_steps=args.steps,
        learning_rate=5e-5, max_grad_norm=1., bf16=True, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        dataset_kwargs={'skip_prepare_dataset': True}, remove_unused_columns=False,
        packing=False, max_length=16384, report_to='none',
        save_strategy='steps', save_steps=args.steps, save_only_model=False,
        logging_strategy='steps', logging_steps=1, disable_tqdm=True,
        dataloader_num_workers=0, dataloader_pin_memory=False,
        seed=42, data_seed=42,
    )
    trainer = OPSDTrainer(
        model=model, args=config, processing_class=tokenizer,
        train_dataset=Dataset.from_list(rows[:args.steps * args.batch]),
        optimizers=(optimizer, scheduler), callbacks=[callback],
        prepare_window=coordinator.prepare_window,
        score_current=lambda current_model, row: selected_logprobs(
            current_model, row['student'], row['ids'], with_grad=True),
        on_micro=coordinator.on_micro,
        activation_offload=False,
    )
    coordinator.trainer = trainer
    outcome = trainer.train()
    target = args.stop_after or args.steps
    if trainer.state.global_step != target or len(callback.results) != target:
        raise ValueError('Run did not complete the requested optimizer updates')
    final = save_adapter(model, args.output / 'adapters/final')
    report = {'status': 'STARTUP_COMPLETED' if args.stop_after else 'TRAIN_COMPLETED',
              'steps': trainer.state.global_step, 'planned_steps': args.steps, 'batch': args.batch,
              'max_completion_tokens': args.max_tokens, 'metrics': callback.results,
              'final_adapter_identity': final, 'trainer_metrics': outcome.metrics}
    write_json(args.output / 'summary.json', report)
    event('TRAIN_COMPLETE', status=report['status'], steps=trainer.state.global_step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--heldout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stop-after', type=int, default=0, help='Optional early stop for startup verification')
    args = parser.parse_args()
    args.mode, args.steps, args.batch, args.max_tokens = 'train', 20, 8, 4096
    if not 0 <= args.stop_after <= args.steps:
        raise ValueError('Invalid startup stopping point')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    args.probe_rows = [json.loads(line) for line in args.heldout.open() if line.strip()]
    if len(rows) != 160 or len(args.probe_rows) != 32:
        raise ValueError('Expected160 training rows and32 heldout rows')
    if {r['id'] for r in rows} & {r['id'] for r in args.probe_rows}:
        raise ValueError('Training/probe ID overlap')
    if {tuple(r['student']) for r in rows} & {tuple(r['student']) for r in args.probe_rows}:
        raise ValueError('Training/probe content overlap')
    recipe = json.loads(Path(__file__).with_name('recipe.json').read_text())
    write_json(args.output / 'recipe.json', recipe)
    write_json(args.output / 'launch.json', {k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items() if k != 'probe_rows'})
    sampler = WindowSampler(args.model, args.output, recipe)
    try:
        model, tokenizer = load_model(args.model, args.output)
        train(args, sampler, model, tokenizer, rows)
    except BaseException as error:
        write_json(args.output / 'failure.json', {'type': type(error).__name__,
            'error': str(error), 'traceback': traceback.format_exc()})
        raise
    finally:
        sampler.close()


if __name__ == '__main__':
    main()
