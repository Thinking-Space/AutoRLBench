"""OPSD extension of TRL; upstream owns backward, accumulation, clipping and steps."""
from __future__ import annotations

import math
import json

import torch
from accelerate.utils import DistributedType
from torch.utils.data import SequentialSampler
from trl import SFTTrainer


def collate_rows(rows):
    if len(rows) != 1:
        raise ValueError('Historical microbatch must remain 1')
    return {'source_row': rows[0]}


class GuardedAdamW(torch.optim.AdamW):
    """Skip an all-truncated window without decaying Adam moments or weights."""
    def __init__(self, *args, window, **kwargs):
        self.window = window
        self.last_window_skipped = False
        super().__init__(*args, **kwargs)

    def step(self, closure=None):
        self.last_window_skipped = self.window.get('tokens_in_loss') == 0
        if self.last_window_skipped:
            return None
        return super().step(closure)


class GuardedLambdaLR(torch.optim.lr_scheduler.LambdaLR):
    def step(self, epoch=None):
        if getattr(self.optimizer, 'last_window_skipped', False):
            return None
        return super().step(epoch)


class OPSDTrainer(SFTTrainer):
    def __init__(self, *args, prepare_window, score_row, window, **kwargs):
        self.prepare_opsd_window = prepare_window
        self.score_opsd_row = score_row
        self.opsd_window = window
        kwargs.setdefault('data_collator', collate_rows)
        super().__init__(*args, **kwargs)
        if self.args.per_device_train_batch_size != 1 or self.accelerator.num_processes != 1:
            raise ValueError('This port requires one process and microbatch 1')
        if self.accelerator.distributed_type != DistributedType.NO:
            raise ValueError('DeepSpeed/DDP/FSDP require a separately validated port')
        # The loss already uses the complete window's valid-token denominator.
        self.model_accepts_loss_kwargs = True

    def _get_train_sampler(self, train_dataset=None):
        return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        if not batches:
            return [], None
        if len(batches) != self.args.gradient_accumulation_steps:
            raise ValueError('Incomplete historical accumulation window')
        rows = [batch['source_row'] for batch in batches]
        prepared = self.prepare_opsd_window(self.accelerator.unwrap_model(self.model), rows, self.state.global_step)
        if len(prepared) != len(rows) or [r['id'] for r in prepared] != [r['id'] for r in rows]:
            raise ValueError('Sampling changed the frozen data order')
        versions = {r.get('snapshot_version') for r in prepared}
        digests = {r.get('adapter_sha256') for r in prepared}
        if versions != {None} and versions != {self.state.global_step}:
            raise ValueError('Rollouts use a stale/mixed policy version')
        if len(digests) != 1:
            raise ValueError('Rollout window mixed adapter identities')
        self.opsd_window['adapter_sha256'] = next(iter(digests))
        n = sum(len(r['ids']) for r in prepared if r['finish_reason'] != 'length')
        self.opsd_window['tokens_in_loss'] = n
        self.opsd_window['records'] = []
        return [{'opsd_row': row, 'window_tokens': n} for row in prepared], n

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if num_items_in_batch is None or int(num_items_in_batch) != inputs['window_tokens']:
            raise ValueError('TRL and full-window token denominator disagree')
        row = inputs['opsd_row']
        if row.get('snapshot_version', self.state.global_step) != self.state.global_step:
            raise ValueError('The optimizer advanced inside a rollout window')
        if row.get('adapter_sha256') != self.opsd_window['adapter_sha256']:
            raise ValueError('The rollout adapter changed inside a window')
        masked = row['finish_reason'] == 'length'
        # Truncated rows are diagnostic-only; do not save a Student graph.
        loss_sum, selected, stats = self.score_opsd_row(model, row, not masked)
        if not torch.isfinite(loss_sum) or not torch.isfinite(selected).all():
            raise ValueError('Non-finite full-vocabulary loss or Student score')
        sampled = selected.new_tensor(row['sampler_logprobs'])
        if sampled.shape != selected.shape:
            raise ValueError('Sampler/training token alignment mismatch')
        difference = (selected - sampled).detach().abs().float()
        parity = {'mean_abs_logprob': difference.mean().item(),
                  'p99_abs_logprob': torch.quantile(difference, .99).item()}
        gates = self.opsd_window['parity_limits']
        mode = gates.get('mode', 'strict')
        if mode not in ('strict', 'diagnostic'):
            raise ValueError('Unknown cross-engine parity mode')
        parity['within_historical_hf_reference'] = all(parity[key] <= gates[key]
            for key in ('mean_abs_logprob', 'p99_abs_logprob'))
        parity['mode'] = mode
        if mode == 'strict' and not parity['within_historical_hf_reference']:
            raise ValueError(f'Sampler/Student parity failed: {parity}')
        if masked:
            # Trainer still calls backward; a graph-valued zero creates no
            # update. GuardedAdamW also blocks Adam momentum on N=0 windows.
            parameter = next(p for p in model.parameters() if p.requires_grad)
            contribution = parameter.reshape(-1)[0] * 0
        else:
            contribution = loss_sum / inputs['window_tokens']
        record = {**row, **stats, 'tokens_in_loss': 0 if masked else len(row['ids']),
                  'student_logprobs': selected.detach().cpu().tolist(), 'parity': parity,
                  'loss_contribution': contribution.detach().item()}
        self.opsd_window['records'].append(record)
        # Accelerate 1.12 divides backward by accumulation_steps. Cancel this
        # exactly once; Trainer's extra division is disabled above. CPU checks
        # compare an actual upstream optimizer update to the original dense loss.
        backward_loss = contribution * self.accelerator.gradient_accumulation_steps
        return (backward_loss, {}) if return_outputs else backward_loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        reported = super().training_step(model, inputs, num_items_in_batch)
        row = inputs['opsd_row']
        print('OPSD_MICRO', json.dumps({'step': self.state.global_step + 1,
            'micro': len(self.opsd_window['records']), 'id': row['id'],
            'completion_tokens': len(row['ids']), 'finish_reason': row['finish_reason'],
            'loss_contribution': reported.item() / self.accelerator.gradient_accumulation_steps,
            'backward_completed': True}), flush=True)
        return reported / self.accelerator.gradient_accumulation_steps
