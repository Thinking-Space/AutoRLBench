"""Exact full-vocabulary beta=0 OPSD, chunked over positions with backward recomputation.

Clipping happens on each [position, vocabulary] entry BEFORE vocabulary sum,
as in the original OPSDTrainer.generalized_jsd_loss. No top-k approximation.
Teacher hidden states and the shared output projection are frozen constants.
"""
import math

import torch
import torch.nn.functional as F

STATS = ('kl_unclipped_sum', 'kl_clipped_sum', 'clipped_teacher_mass_sum',
         'student_entropy_sum', 'teacher_entropy_sum')


def terms(student, teacher, weight, tau):
    with torch.autocast(device_type=student.device.type, enabled=False):
        # Match the ordinary BF16 model head, then perform log-softmax and KL
        # in FP32, as upstream AMP's FP32 output/loss path does.
        score_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        ls = F.linear(student.to(weight.dtype), weight).to(score_dtype).log_softmax(-1)
        lt = F.linear(teacher.to(weight.dtype), weight).to(score_dtype).log_softmax(-1)
    pt = lt.exp()
    e = torch.where(pt > 0, pt * (lt - ls), torch.zeros_like(pt))
    keep = e <= tau
    return ls, lt, pt, e, keep


class ElementwiseForwardKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher, weight, targets, tau, chunk):
        if teacher.requires_grad or weight.requires_grad:
            raise ValueError('Teacher states and output head must be frozen')
        if student.ndim != 2 or student.shape != teacher.shape or len(student) == 0:
            raise ValueError('Expected aligned nonempty Student/Teacher hidden states')
        if weight.ndim != 2 or student.shape[1] != weight.shape[1] or targets.shape != (len(student),):
            raise ValueError('Invalid head/target alignment')
        if weight.dtype not in (torch.bfloat16, torch.float32, torch.float64) or chunk < 1:
            raise ValueError('Expected BF16/FP32/FP64 output head and positive position chunk')
        if targets.dtype != torch.long or int(targets.min()) < 0 or int(targets.max()) >= len(weight):
            raise ValueError('Target outside vocabulary')
        bound = float('inf') if tau is None else float(tau)
        if tau is not None and (not math.isfinite(bound) or bound <= 0):
            raise ValueError('tau must be positive or null')
        score_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        stats = student.new_zeros(len(STATS), dtype=score_dtype)
        selected = student.new_empty(len(student), dtype=score_dtype)
        for start in range(0, len(student), chunk):
            ls, lt, pt, e, keep = terms(student[start:start+chunk], teacher[start:start+chunk], weight, bound)
            clipped = torch.where(keep, e, torch.full_like(e, bound))
            stats[0] += e.sum()
            stats[1] += clipped.sum()
            stats[2] += (pt * ~keep).sum()
            stats[3] -= (ls.exp() * ls).sum()
            stats[4] -= (pt * lt).sum()
            selected[start:start+chunk] = ls.gather(-1, targets[start:start+chunk, None]).flatten()
        ctx.save_for_backward(student, teacher, weight)
        ctx.bound, ctx.chunk = bound, chunk
        ctx.mark_non_differentiable(selected, stats)
        return stats[1].clone(), selected, stats

    @staticmethod
    def backward(ctx, upstream, _selected, _stats):
        student, teacher, weight = ctx.saved_tensors
        grad = torch.empty_like(student)
        for start in range(0, len(student), ctx.chunk):
            ls, _, pt, _, keep = terms(student[start:start+ctx.chunk], teacher[start:start+ctx.chunk], weight, ctx.bound)
            c = torch.where(keep, pt, torch.zeros_like(pt))
            dz = (ls.exp() * c.sum(-1, keepdim=True) - c) * upstream
            with torch.autocast(device_type=student.device.type, enabled=False):
                grad[start:start+ctx.chunk] = (dz.to(weight.dtype) @ weight).to(student.dtype)
        return grad, None, None, None, None, None


def forward_kl(student, teacher, weight, targets, tau, chunk=32):
    loss, selected, stats = ElementwiseForwardKL.apply(student, teacher, weight, targets, tau, chunk)
    return loss, selected, dict(zip(STATS, stats.detach().cpu().tolist()))
