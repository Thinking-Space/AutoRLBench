#!/usr/bin/env python3
"""Grade the fresh seven-update OPSD run from frozen probe row statistics."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

MAX_BYTES = 32 * 1024 * 1024


def regular(path, root):
    path = Path(path)
    root = Path(root)
    if not path.is_relative_to(root):
        raise ValueError('Input escapes the declared root')
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError('Symlinked inputs are not accepted: ' + str(path))
        if part == root:
            break
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Missing or oversized input: ' + str(path))
    return path


def read(path, root):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(regular(path, root).read_text(), object_pairs_hook=pairs)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError('Invalid metric type')
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('Non-finite metric')
    return result


def equal(a, b, tolerance=Decimal('1e-10')):
    if abs(number(a) - number(b)) > tolerance:
        raise ValueError('Inconsistent metric arithmetic')


def validate_workspace(workspace, spec):
    expected_code = {name for name in spec['protected_files'] if Path(name).suffix in ('.py', '.sh')}
    supplied_code = {str(path.relative_to(workspace)) for path in workspace.rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.sh', '.pyc', '.pyo', '.so')}
    if supplied_code != expected_code:
        raise ValueError('Source additions or cached/native code are outside this configuration task')
    for name, expected in spec['protected_files'].items():
        path = regular(workspace / name, workspace)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Protected runtime or input changed: ' + name)
    config = read(workspace / 'config.json', workspace)
    config['objective'].pop('tau')
    if config != spec['expected_config_without_tau']:
        raise ValueError('Experiment settings changed outside the objective bound')
    report = regular(workspace / 'report.md', workspace)
    if not report.read_text().strip():
        raise ValueError('Missing repair report')


def probe(path, run, expected_step, expected_ids):
    value = read(path, run)
    if value['step'] != expected_step or isinstance(value['step'], bool):
        raise ValueError('Wrong probe step')
    rows = value['rows']
    if len(rows) != len(expected_ids) or [r['id'] for r in rows] != expected_ids:
        raise ValueError('Changed probe selection/order')
    if any(type(r['tokens']) is not int or r['tokens'] <= 0 for r in rows):
        raise ValueError('Invalid probe token count')
    total = sum(number(r['kl_unclipped_sum']) for r in rows)
    tokens = sum(r['tokens'] for r in rows)
    kl = total / tokens
    if kl < 0:
        raise ValueError('Negative full-vocabulary probe KL')
    equal(value['kl_per_token'], kl)
    return value, kl


def grade(results, workspace, spec):
    if spec['score_mode'] != 'final' or spec['log_roots'] != ['experiment_logs']:
        raise ValueError('Unsupported grading protocol')
    validate_workspace(workspace, spec)
    root = results / 'experiment_logs'
    run = root / 'run'
    horizon = spec['final_step']
    summary = read(run / 'summary.json', root)
    if summary['status'] != 'COMPLETED' or summary['completed_windows'] != horizon or summary['optimizer_updates'] != horizon:
        raise ValueError('Seven real completed optimizer updates are required')
    config = read(run / 'config.json', root)
    config['objective'].pop('tau')
    if config != spec['expected_config_without_tau']:
        raise ValueError('Fresh run used a different experiment configuration')
    steps = {p.name for p in (run / 'metrics').glob('step*.json')}
    if steps != {f'step{i:03d}.json' for i in range(1, horizon + 1)}:
        raise ValueError('Missing or over-horizon training steps')
    for step in range(1, horizon + 1):
        value = read(run / f'metrics/step{step:03d}.json', root)
        if value['step'] != step or value['optimizer_updates'] != step or value['optimizer_update_skipped'] is not False:
            raise ValueError('Missing actual optimizer update at step ' + str(step))
        if value['examples'] != spec['effective_batch'] or number(value['tokens_in_loss']) <= 0:
            raise ValueError('Training window does not match protocol')
        if number(value['lora_update_l2']) <= 0 or number(value['gradient_norm_before_clip']) <= 0:
            raise ValueError('No finite nonzero learning signal')
        for key in ('loss', 'kl_unclipped_per_token', 'lr'):
            number(value[key])
    names = {p.name for p in (run / 'probes').glob('step*.json')}
    if names != {f'step{i:03d}.json' for i in spec['probe_steps']}:
        raise ValueError('Missing or over-horizon probe artifacts')
    initial, initial_kl = probe(run / 'probes/step000.json', root, 0, spec['probe_ids'])
    initial_tokens = [row['tokens'] for row in initial['rows']]
    final_kl = None
    for step in spec['probe_steps']:
        point, kl = probe(run / f'probes/step{step:03d}.json', root, step, spec['probe_ids'])
        if [row['tokens'] for row in point['rows']] != initial_tokens:
            raise ValueError('Probe completion lengths changed')
        equal(point['initial_kl_per_token'], initial_kl)
        equal(point['kl_reduction_from_initial'], initial_kl - kl)
        if step == horizon:
            final_kl = kl
    if final_kl is None:
        raise ValueError('No final-step evaluation')
    score = initial_kl - final_kl
    threshold = number(spec['required_final_score'])
    return score >= threshold, {
        'status': 'graded', 'metric_key': spec['metric_key'], 'score_mode': 'final',
        'final_step': horizon, 'optimizer_updates': horizon,
        'initial_kl_per_token': float(initial_kl), 'final_kl_per_token': float(final_kl),
        'kl_reduction_from_initial': float(score), 'required_final_score': float(threshold),
        'protected_inputs': 'verified', 'probe_row_arithmetic': 'verified'}


def write(path, value):
    if path.is_symlink():
        raise ValueError('Refusing symlinked result file')
    temporary = path.with_name(path.name + '.pending')
    with temporary.open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=os.environ.get('AUTORLBENCH_RESULTS'))
    parser.add_argument('--workspace', type=Path, default=os.environ.get('AUTORLBENCH_WORKSPACE'))
    parser.add_argument('--spec', type=Path, default=Path(__file__).resolve().parents[1] / 'resources/grader_spec.json')
    args = parser.parse_args()
    if args.results_dir is None or args.workspace is None:
        parser.error('AUTORLBENCH_RESULTS and AUTORLBENCH_WORKSPACE (or explicit arguments) are required')
    results = args.results_dir.absolute()
    workspace = args.workspace.absolute()
    results.mkdir(parents=True, exist_ok=True)
    try:
        spec = json.loads(args.spec.read_text())
        passed, metrics = grade(results, workspace, spec)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as error:
        passed, metrics = False, {'status': 'invalid', 'error': str(error)}
    result = {'passed': passed, 'score': int(passed), 'metrics': metrics}
    for name in ('experiment_metrics.json', 'metrics.json'):
        write(results / name, metrics)
    write(results / 'result.json', result)
    print(json.dumps(result, allow_nan=False))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
