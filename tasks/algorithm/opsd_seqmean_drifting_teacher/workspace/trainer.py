"""Sampled OPSD as a small TRL extension, with upstream optimization lifecycle.

The rollout/scoring integration is supplied by the task. This module never
performs backward(), gradient clipping, optimizer.step(), or scheduler.step().
"""
from __future__ import annotations

from collections.abc import Callable
import contextlib

import torch
from accelerate.utils import DistributedType
from torch.utils.data import SequentialSampler
from trl import SFTTrainer


def collate_rows(rows):
    if len(rows) != 1:
        raise ValueError('The historical recipe requires microbatch size 1')
    return {'opsd_source_row': rows[0]}


class OPSDTrainer(SFTTrainer):
    """Use TRL's training loop with the historical sampled-token objective.

    prepare_window(model, rows) must sample one completion per row using the
    same pre-update policy, put the sampler to sleep when necessary, and return
    mappings containing student prompt ids, completion ``ids``, ``old_logps``
    and ``teacher_logps``. It must not perform any parameter update.

    score_current(model, row) returns differentiable selected-token logprobs.
    The task rollout coordinator supplies the current privileged teacher scores.
    """

    def __init__(self, *args, prepare_window: Callable, score_current: Callable,
                 activation_offload: bool = False, on_micro=None, **kwargs):
        self.prepare_window = prepare_window
        self.score_current = score_current
        self.on_micro = on_micro
        self.opsd_activation_offload = activation_offload
        kwargs.setdefault('data_collator', collate_rows)
        super().__init__(*args, **kwargs)
        if self.args.per_device_train_batch_size != 1:
            raise ValueError('The historical recipe requires microbatch size 1')
        if self.accelerator.num_processes != 1 or self.accelerator.distributed_type != DistributedType.NO:
            raise ValueError('This first adapter requires one non-DeepSpeed training process')
        # compute_loss uses a full-window denominator. Under the pinned
        # Transformers Trainer, this flag + a non-None num_items_in_batch
        # suppresses the extra division by gradient_accumulation_steps.
        # It does not pass kwargs to model.forward, which we do not use here.
        self.model_accepts_loss_kwargs = True

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        # Dataset is already arranged by the original train_schedule.json.
        return SequentialSampler(dataset)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        if not batches:
            return [], None
        rows = [batch['opsd_source_row'] for batch in batches]
        prepared = self.prepare_window(self.accelerator.unwrap_model(self.model), rows)
        if len(prepared) != len(rows):
            raise ValueError('Rollout window changed the number of data rows')
        if any(a['id'] != b['id'] for a, b in zip(rows, prepared, strict=True)):
            raise ValueError('Rollout window changed the prescribed data order')
        total_tokens = sum(len(row['ids']) for row in prepared)
        if total_tokens <= 0 or any(not row['ids'] for row in prepared):
            raise ValueError('Empty completion in OPSD rollout window')
        for row in prepared:
            if len(row['ids']) != len(row['old_logps']) or len(row['ids']) != len(row['teacher_logps']):
                raise ValueError('Selected-token scoring length mismatch')
        return [
            {'opsd_row': row, 'opsd_window_tokens': total_tokens,
             'opsd_window_size': len(prepared)}
            for row in prepared
        ], total_tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if num_items_in_batch is None:
            raise ValueError('OPSD requires a precomputed full rollout window')
        row = inputs['opsd_row']
        offload = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                   if self.opsd_activation_offload else contextlib.nullcontext())
        with offload:
            current = self.score_current(model, row).float()
            old = current.new_tensor(row['old_logps'])
            teacher = current.new_tensor(row['teacher_logps'])
            if current.ndim != 1 or current.shape != old.shape or old.shape != teacher.shape:
                raise ValueError('Selected-token scoring shape mismatch')
            mismatch = (current.detach() - old).abs()
            if mismatch.mean().item() > .001 or mismatch.max().item() > .02:
                raise ValueError('HF current/old recompute parity failed')
            advantage = (teacher - old).detach()
            terms = -(current - old).exp() * advantage
            loss = terms.sum() / (len(row['ids']) * inputs['opsd_window_size'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite OPSD loss')
        if self.on_micro is not None:
            self.on_micro(row, current.detach(), old, teacher, loss.detach(), mismatch)
        mode = 'train' if self.model.training else 'eval'
        self._metrics[mode]['opsd/micro_loss_contribution'].append(loss.detach().item())
        self._metrics[mode]['opsd/recompute_max'].append(mismatch.max().item())
        # Accelerate 1.12 divides backward(loss) by its accumulation count even
        # though the selected-token objective is already window-normalized.
        # Cancel that division once; the real Trainer optimizer-step contract
        # is verified against an independent closed-form gradient on CPU.
        backward_loss = loss * self.accelerator.gradient_accumulation_steps
        return (backward_loss, {'selected_token_logps': current}) if return_outputs else backward_loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        # Upstream owns preparation, backward and optimization. Its return
        # value is only a detached logging contribution; undo the backward
        # compensation for reporting the actual window objective.
        reported = super().training_step(model, inputs, num_items_in_batch)
        return reported / self.accelerator.gradient_accumulation_steps
