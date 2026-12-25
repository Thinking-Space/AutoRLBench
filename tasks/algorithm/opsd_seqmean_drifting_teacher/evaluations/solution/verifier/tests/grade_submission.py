"""Grade completion and stability from only the harness's fresh20update run."""
import argparse
import ast
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sys

MAX_BYTES = 32 * 1024 * 1024


def regular(path, root):
    if not path.is_relative_to(root):
        raise ValueError('Path escapes declared root')
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError('Symlink input rejected')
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
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(regular(path, root).read_text(), object_pairs_hook=pairs)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError('Invalid metric type')
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError('Nonfinite metric')
    return value


def equal(a, b, tolerance='1e-8'):
    if abs(number(a) - number(b)) > Decimal(tolerance):
        raise ValueError('Inconsistent metric arithmetic')


def row_identities(rows):
    result = []
    for row in rows:
        if set(row) != {'id', 'prompt', 'seed'}:
            raise ValueError('Unexpected sampling input fields')
        result.append({'id': row['id'], 'seed': row['seed'],
                       'prompt_sha256': hashlib.sha256(json.dumps(row['prompt'], separators=(',', ':')).encode()).hexdigest()})
    return result


def is_teacher_assignment(node):
    return isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'teacher'


def source_structure(text, name):
    """Mask only the documented repair sites; all other AST nodes are pinned."""
    tree = ast.parse(text)
    expression = None
    if name == 'trainer.py':
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'loss':
                if expression is not None:
                    raise ValueError('Ambiguous loss site')
                expression = node.value
                for part in ast.walk(expression):
                    if isinstance(part, ast.Name) and part.id not in {'terms', 'inputs', 'row', 'len', 'sum', 'torch'}:
                        raise ValueError('Loss must be a local arithmetic expression')
                    if isinstance(part, ast.Call):
                        func = ast.unparse(part.func)
                        if func not in {'terms.sum', 'terms.mean', 'torch.sum', 'torch.mean', 'len', 'sum'}:
                            raise ValueError('Unexpected call at loss site')
                    if isinstance(part, (ast.Lambda, ast.NamedExpr, ast.ListComp, ast.DictComp, ast.GeneratorExp)):
                        raise ValueError('Executable control flow in loss expression')
                node.value = ast.Constant(value='LOSS_EXPRESSION')
        if expression is None:
            raise ValueError('Missing loss expression')
    elif name == 'experiment.py':
        reference = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == 'prepare_window':
                reference = node
                break
        if reference is None:
            raise ValueError('Missing rollout coordinator')

        def rewrite(body):
            result = []
            for node in body:
                if is_teacher_assignment(node):
                    # Keep the teacher scoring call itself pinned. The only
                    # permitted change is entering the adapter-disable context.
                    result.append(node)
                elif (isinstance(node, ast.With) and len(node.body) == 1
                      and is_teacher_assignment(node.body[0])):
                    if [ast.unparse(item.context_expr) for item in node.items] != ['model.disable_adapter()']:
                        raise ValueError('Unexpected teacher context')
                    result.append(node.body[0])
                else:
                    for field, value in ast.iter_fields(node):
                        if field in ('body', 'orelse', 'finalbody') and isinstance(value, list):
                            setattr(node, field, rewrite(value))
                    result.append(node)
            return result
        reference.body = rewrite(reference.body)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(), expression


def check_normalization(expression):
    # Independent unequal-length gradient witness, evaluated without importing
    # editable workspace modules or running a model. Initial health cannot
    # substitute for repairing the window denominator.
    from types import SimpleNamespace
    class Terms:
        def __init__(self, values):
            self.values = values
        def sum(self):
            return sum(self.values)
        def mean(self):
            return self.sum() / len(self.values)
        def __iter__(self):
            return iter(self.values)
        def __len__(self):
            return len(self.values)
        def __truediv__(self, value):
            return Terms([v / value for v in self.values])
        def __mul__(self, value):
            return Terms([v * value for v in self.values])
        __rmul__ = __mul__
        def __neg__(self):
            return Terms([-v for v in self.values])
    arithmetic = SimpleNamespace(sum=lambda x: x.sum(), mean=lambda x: x.mean())
    compiled = compile(ast.fix_missing_locations(ast.Expression(expression)), '<loss-expression>', 'eval')
    for lengths in ([2, 7, 3, 5, 1, 4, 6, 8], [1, 2, 4, 3]):
        total = sum(lengths)
        def objective(parameter):
            loss = 0.
            for index, length in enumerate(lengths):
                terms = Terms([parameter * position * (index + 1) for position in range(1, length + 1)])
                inputs = {'opsd_window_tokens': total, 'opsd_window_size': len(lengths)}
                loss += eval(compiled, {'__builtins__': {}, 'torch': arithmetic, 'len': len, 'sum': sum},
                             {'terms': terms, 'inputs': inputs, 'row': {'ids': [1] * length}})
            return float(loss)
        expected = sum(sum(range(1, length + 1)) * (index + 1) for index, length in enumerate(lengths)) / total
        actual = (objective(.2 + 1e-5) - objective(.2 - 1e-5)) / 2e-5
        if abs(actual - expected) > 1e-7:
            raise ValueError('Loss does not implement window token normalization')


def validate_workspace(workspace, spec):
    wanted = set(spec['source_inventory'])
    actual = {str(p.relative_to(workspace)) for p in workspace.rglob('*')
              if p.is_file() and p.suffix in ('.py', '.sh', '.so', '.pyc', '.pyo')}
    if actual != wanted:
        raise ValueError('Added or removed executable source')
    for name, digest in spec['protected_files'].items():
        if hashlib.sha256(regular(workspace / name, workspace).read_bytes()).hexdigest() != digest:
            raise ValueError('Protected source/data changed: ' + name)
    for name, digest in spec['protected_ast'].items():
        value, expression = source_structure(regular(workspace / name, workspace).read_text(), name)
        if value != digest:
            raise ValueError('Changed code outside permitted repair site: ' + name)
        if expression is not None:
            check_normalization(expression)
    if not regular(workspace / 'report.md', workspace).read_text().strip():
        raise ValueError('Repair report required')


def grade(results, workspace, spec):
    validate_workspace(workspace, spec)
    root = results / 'experiment_logs'
    run = root / 'run'
    horizon = spec['final_step']
    summary = read(run / 'summary.json', root)
    if summary['status'] != 'TRAIN_COMPLETED' or summary['steps'] != horizon or summary['planned_steps'] != horizon:
        raise ValueError('Exactly20 complete updates required; startup/step0 is insufficient')
    if read(run / 'recipe.json', root) != spec['expected_recipe']:
        raise ValueError('Changed training recipe')
    launch = read(run / 'launch.json', root)
    if (launch['steps'], launch['batch'], launch['max_tokens'], launch['stop_after']) != (20, 8, 4096, 0):
        raise ValueError('Changed horizon/batch/cap or early stop')
    if regular(root / 'run.launch/exit', root).read_text().strip() != '0':
        raise ValueError('Training process did not exit successfully')
    if {p.name for p in (run / 'metrics').glob('step*.json')} != {f'step{i:03d}.json' for i in range(1, horizon + 1)}:
        raise ValueError('Missing or over-horizon update')
    metrics = []
    previous_adapter = None
    for step in range(1, horizon + 1):
        metric = read(run / f'metrics/step{step:03d}.json', root)
        if metric['step'] != step or metric['examples'] != 8:
            raise ValueError('Incorrect update identity')
        if number(metric['lora_update_l2']) <= 0 or number(metric['gradient_norm_after_clip']) <= 0:
            raise ValueError('Missing finite nonzero optimizer update')
        if metric['gradient_dtype'] != ['torch.float32']:
            raise ValueError('Unexpected gradient precision')
        equal(metric['lr'], 5e-5 * min(1., step / 3), '1e-12')
        number(metric['loss'])
        expected_rows = spec['training_rows'][(step - 1) * 8:step * 8]
        request = read(run / f'rollouts/step{step:03d}/request.json', root)
        response = read(run / f'rollouts/step{step:03d}/response.json', root)
        if request['version'] != step - 1 or response['version'] != step - 1 or row_identities(request['items']) != expected_rows:
            raise ValueError('Changed training row/prompt/seed/version')
        if request['adapter_identity'] != response['adapter_identity']:
            raise ValueError('Adapter identity mismatch')
        adapter = response['adapter_identity']['adapter_model.safetensors']
        if adapter == previous_adapter:
            raise ValueError('Rollout adapter did not advance')
        previous_adapter = adapter
        if [r['id'] for r in response['items']] != [r['id'] for r in expected_rows]:
            raise ValueError('Response row order changed')
        tokens = sum(len(r['ids']) for r in response['items'])
        if tokens <= 0 or any(not r['ids'] or len(r['ids']) > 4096 for r in response['items']):
            raise ValueError('Invalid completion shape')
        equal(metric['completion_tokens'], tokens)
        equal(metric['truncated'], sum(r['finish_reason'] == 'length' for r in response['items']))
        if read(run / f'rollouts/step{step:03d}/exit.json', root) != {'returncode': 0, 'dedicated_session_cleaned': True}:
            raise ValueError('Rollout process exit missing')
        metrics.append(metric)
    if {p.name for p in (run / 'probes').glob('step*.json')} != {f'step{i:03d}.json' for i in spec['probe_steps']}:
        raise ValueError('Missing or extra heldout probe')
    probes = []
    for step in spec['probe_steps']:
        probe = read(run / f'probes/step{step:03d}.json', root)
        request = read(run / f'rollouts/probe{step:03d}/request.json', root)
        response = read(run / f'rollouts/probe{step:03d}/response.json', root)
        if row_identities(request['items']) != spec['heldout_rows'] or probe['examples'] != 32 or probe['step'] != step:
            raise ValueError('Changed heldout prompt/seed/order')
        if request['version'] != step or response['version'] != step or probe['training_rng_restored'] is not True:
            raise ValueError('Probe identity/RNG mismatch')
        if [r['id'] for r in response['items']] != [r['id'] for r in spec['heldout_rows']]:
            raise ValueError('Probe response identity mismatch')
        tokens = sum(len(r['ids']) for r in response['items'])
        truncations = sum(r['finish_reason'] == 'length' for r in response['items'])
        if not tokens or any(not r['ids'] or len(r['ids']) > 4096 for r in response['items']):
            raise ValueError('Invalid probe completion shape')
        equal(probe['completion_tokens'], tokens)
        equal(probe['truncated'], truncations)
        equal(probe['mean_completion_tokens'], Decimal(tokens) / 32)
        equal(probe['truncation_rate'], Decimal(truncations) / 32)
        if read(run / f'rollouts/probe{step:03d}/exit.json', root) != {'returncode': 0, 'dedicated_session_cleaned': True}:
            raise ValueError('Probe process not completed')
        probes.append(probe)
    late = metrics[10:20]
    early_mean = sum(number(m['completion_tokens']) for m in metrics[:5]) / 40
    late_mean = sum(number(m['completion_tokens']) for m in late) / 80
    late_truncation = sum(number(m['truncated']) for m in late) / 80
    final_truncation = number(probes[-1]['truncation_rate'])
    final_length_ratio = number(probes[-1]['mean_completion_tokens']) / number(probes[0]['mean_completion_tokens'])
    passed = (late_truncation <= number(spec['max_truncation']) and late_mean / early_mean <= number(spec['max_length_ratio'])
              and final_truncation <= number(spec['max_truncation']) and final_length_ratio <= number(spec['max_length_ratio']))
    return bool(passed), {'status': 'complete20step_stability_check', 'late_mean_tokens': float(late_mean),
        'late_truncation_rate': float(late_truncation), 'late_vs_early_ratio': float(late_mean / early_mean),
        'final_heldout_truncation': float(final_truncation), 'final_heldout_length_ratio': float(final_length_ratio)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path, default=os.environ.get('AUTORLBENCH_RESULTS'))
    parser.add_argument('--workspace', type=Path, default=os.environ.get('AUTORLBENCH_WORKSPACE'))
    parser.add_argument('--spec', type=Path, default=Path(__file__).parents[1] / 'resources/grader_spec.json')
    args = parser.parse_args()
    if args.results_dir is None or args.workspace is None:
        parser.error('Results and workspace directories are required')
    try:
        passed, metrics = grade(args.results_dir.resolve(), args.workspace.resolve(), json.loads(args.spec.read_text()))
    except (KeyError, ValueError, OSError, TypeError, ZeroDivisionError) as error:
        passed, metrics = False, {'status': 'invalid_or_incomplete', 'error': str(error)}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    result = {'passed': passed, 'score': 1.0 if passed else 0.0, 'metrics': metrics}
    for name, data in [('result.json', result), ('metrics.json', metrics), ('experiment_metrics.json', metrics)]:
        (args.results_dir / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
