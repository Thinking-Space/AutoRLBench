"""Grade fixed-source RL telemetry and admitted scalar numerical repairs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

RESOURCES = Path(__file__).resolve().parent.parent / 'resources'
sys.path.insert(0, str(RESOURCES))
from source_admission import UnsupportedRepairError, admit_workspace


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(os.environ.get('AUTORLBENCH_RESULTS', '/results')))
    parser.add_argument('--workspace', type=Path, default=Path(os.environ.get('AUTORLBENCH_WORKSPACE', '/workspace')))
    args = parser.parse_args()
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    metrics = {'passed': False, 'score': 0.0, 'errors': [], 'judge_used': False}
    try:
        spec = json.loads((RESOURCES / 'grader_spec.json').read_text())
        manifest = json.loads((RESOURCES / 'source_manifest.json').read_text())
        info = admit_workspace(args.workspace, manifest)
        metrics['admission'] = {key: value for key, value in info.items() if key not in {'extracted_source', 'decode_source'}}
        # Only admitted, restricted numerical definitions reach the worker.
        # Never import a candidate module or consume its Python startup paths.
        with tempfile.TemporaryDirectory(prefix='numerical-grade-') as directory:
            directory = Path(directory)
            write(directory / 'candidate.json', info)
            command = [sys.executable, '-I', '-B', str(RESOURCES / 'grade_worker.py'),
                       '--results', str(results), '--candidate', str(directory / 'candidate.json'),
                       '--output', str(directory / 'worker.json')]
            environment = {key: value for key, value in os.environ.items() if not key.startswith('PYTHON')}
            environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            process = subprocess.run(command, cwd=directory, env=environment, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
            if process.returncode or not (directory / 'worker.json').is_file():
                raise ValueError('Numerical worker failed: ' + process.stderr[-2000:])
            metrics.update(json.loads((directory / 'worker.json').read_text()))
        metrics.update(task_id=spec['task_id'], metric_key=spec['metric_key'], final_step=spec['final_step'],
                       required_final_score=spec['required_final_score'], score_mode='final')
        metrics['passed'] = not metrics['errors'] and metrics['verified_optimizer_updates'] >= spec['required_final_score']
        metrics['score'] = float(metrics['passed'])
    except UnsupportedRepairError as error:
        message = f'Unsupported production rewrite requires task-author review: {error}'
        metrics['errors'].append(message)
        metrics['infrastructure_errors'] = [message]
        metrics['requires_manual_review'] = True
    except (OSError, ValueError, SyntaxError, subprocess.TimeoutExpired) as error:
        metrics['errors'].append(f'{type(error).__name__}: {error}')
    result = {'passed': metrics['passed'], 'score': metrics['score'], 'metrics': metrics}
    write(results / 'metrics.json', metrics)
    write(results / 'result.json', result)
    if metrics['errors']:
        print('; '.join(metrics['errors'][:8]), file=sys.stderr)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
