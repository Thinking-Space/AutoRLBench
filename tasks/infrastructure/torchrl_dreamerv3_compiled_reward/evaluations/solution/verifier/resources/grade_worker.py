"""Private CPU worker: independent natural-output and numerical API checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from numerical_checks import check_decoder, check_utilities, decimal_expectation, stable_expectation
from source_admission import load_admitted_decoder


def read_jsonl(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Missing regular log file: {path.name}')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def grade(results, candidate, spec):
    errors = []
    directory = results / 'experiment'
    records = read_jsonl(directory / 'metrics.jsonl')
    for row in records:
        if any(isinstance(value, (int, float)) and not math.isfinite(value) for value in row.values()):
            raise ValueError('Nonfinite logged training/evaluation metric')
    summaries = [row for row in records if row.get('type') == 'summary']
    if len(summaries) != 1:
        raise ValueError('Expected exactly one completed RL summary')
    summary = summaries[0]
    if any(summary.get(key) != expected for key, expected in spec['summary'].items()):
        raise ValueError('RL summary does not match the fixed experiment and final horizon')
    eval_steps = [row.get('environment_steps') for row in records if row.get('type') == 'evaluation']
    if eval_steps != [2048, 3072, 4096]:
        raise ValueError('Missing independent evaluation at the declared steps')
    observations = read_jsonl(directory / 'diagnostics/observations.jsonl')
    horizon = spec['final_step']
    if [row.get('update') for row in observations] != list(range(1, horizon + 1)):
        raise ValueError('Every real optimizer update must have exactly one observation')
    torch.set_num_threads(1)
    valid = 0
    maxima = {'reward': 0.0, 'value': 0.0}
    failures = []
    decimal_audits = []
    for row in observations:
        update = row['update']
        action = 2048 if update == 1 else 2064 + ((update - 2) // 16) * 16
        if (row.get('action_step') != action or row.get('record_step') != action
                or row.get('phase') != 'real_update' or row.get('schema') != 'training-diagnostics-v1'
                or row.get('sample_scope') != 'first2posterior_states_all15imagined_steps'):
            raise ValueError(f'Observation is not on the fixed real-update schedule: {update}')
        name = f'update_{update:04d}.pt'
        path = directory / 'diagnostics' / name
        if row.get('tensor_file') != name or path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing real output tensor: {update}')
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('Capture exceeds the declared sample budget')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.get('tensor_sha256'):
            raise ValueError(f'Capture and observation receipt disagree: {update}')
        tensors = torch.load(path, map_location='cpu', weights_only=True)
        if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError(f'Nonfinite or invalid captured training tensor: {update}')
        if any(not math.isfinite(value) for value in row.get('scalars', {}).values()):
            raise ValueError(f'Nonfinite actual training loss: {update}')
        support = tensors['support']
        if support.shape != (255,) or support.dtype != torch.float32 or not torch.isfinite(support).all():
            raise ValueError('Invalid natural support')
        support_bytes = bytes(support.contiguous().clone().untyped_storage())
        if hashlib.sha256(support_bytes).hexdigest() != spec['support_sha256']:
            raise ValueError('The fixed support values were changed')
        passed = True
        for kind, logits_key, native_key in [('reward', 'reward_logits', 'native_reward'),
                                            ('value', 'value_logits', 'native_next_value')]:
            logits, native = tensors[logits_key], tensors[native_key]
            if (logits.shape != (2, 15, 255) or native.shape != (2, 15, 1)
                    or logits.dtype != torch.float32 or native.dtype != torch.float32):
                raise ValueError(f'Unexpected natural capture shape: {update}')
            if not torch.isfinite(logits).all() or not torch.isfinite(native).all():
                raise ValueError(f'Nonfinite consumed numerical output: {update}')
            expected = stable_expectation(logits, support)
            tolerance = spec['numerical_atol'] + spec['numerical_rtol'] * expected.abs()
            difference = (native.squeeze(-1).double() - expected).abs()
            scaled = float((difference / tolerance).max())
            maxima[kind] = max(maxima[kind], scaled)
            if scaled > 1:
                passed = False
                if len(failures) < 12:
                    failures.append({'update': update, 'kind': kind, 'max_abs_error': float(difference.max()), 'scaled_error': scaled})
            if update in (3, 1025, horizon):
                decimal = decimal_expectation(logits[:1, :1], support)
                delta = float((expected[:1, :1] - decimal).abs().max())
                decimal_audits.append({'update': update, 'kind': kind, 'abs_error': delta})
                if delta > 2e-8 + 1e-12 * float(decimal.abs().max()):
                    raise ValueError('Independent Decimal audit rejected the numerical reference')
        valid += int(passed)
    if valid != horizon:
        errors.append(f'Only {valid}/{horizon} real updates have numerically correct sampled consumed outputs')
    semantic = check_decoder(load_admitted_decoder(candidate), device='cpu')
    if not semantic['passed']:
        errors.append('The effective production decoder fails general forward/gradient semantics')
    utilities = check_utilities(candidate.get('utility_sources', {}))
    if not utilities['passed']:
        errors.append('An additional production utility changed its mathematical API')
    return {'errors': errors, 'verified_optimizer_updates': valid, 'initial_verified_optimizer_updates': 0,
            'required_updates': horizon, 'actual_environment_actions': summary['total_action_steps'],
            'max_natural_scaled_error': maxima, 'natural_failures': failures,
            'decimal_audits': decimal_audits, 'semantics': semantic, 'utility_semantics': utilities,
            'sample_scope': 'first 2 posterior states, all 15 imagined steps, reward and next value, every real update'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name('grader_spec.json').read_text())
    report = grade(args.results, json.loads(args.candidate.read_text()), spec)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
