"""Launch an isolated vLLM process after the Trainer model is CPU-offloaded."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from common import adapter_identity, write_json
from process_utils import run_worker


class WindowSampler:
    def __init__(self, model_path, output, config):
        self.model_path, self.output = Path(model_path).resolve(), Path(output).resolve()
        self.config = config

    def generate(self, adapter, identity, items, max_tokens, version, tag=None):
        folder = self.output / 'rollouts' / (tag or f'step{version + 1:03d}')
        folder.mkdir(parents=True, exist_ok=False)
        request = {'model_path': str(self.model_path), 'adapter_path': str(Path(adapter).resolve()),
                   'adapter_identity': identity, 'version': version, 'config': self.config,
                   'items': items, 'max_tokens': max_tokens,
                   'output': str(folder / 'response.json')}
        write_json(folder / 'request.json', request)
        task_root = Path(os.environ['TMPDIR']).resolve()
        short_tmp = task_root / 'tmp'
        short_tmp.mkdir(parents=True, exist_ok=True)
        # Keep Unix-domain IPC paths short and inside this task's AutoDL root.
        with tempfile.TemporaryDirectory(prefix='or-', dir=short_tmp) as tmp:
            environment = dict(os.environ, TMPDIR=tmp, HF_HUB_OFFLINE='1',
                               TRANSFORMERS_OFFLINE='1', VLLM_USE_FLASHINFER_SAMPLER='0',
                               VLLM_WORKER_MULTIPROC_METHOD='spawn', TOKENIZERS_PARALLELISM='false',
                               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', ''))
            try:
                with (folder / 'worker.log').open('w') as log:
                    code = run_worker([sys.executable, str(Path(__file__).with_name('rollout_worker.py')),
                                       '--request', str(folder / 'request.json')], log, environment,
                                      self.config['runtime']['worker_timeout_seconds'])
            except subprocess.TimeoutExpired:
                write_json(folder / 'exit.json', {'timed_out': True})
                raise
            write_json(folder / 'exit.json', {'returncode': code, 'dedicated_session_cleaned': True})
            if code:
                raise RuntimeError(f'Rollout worker failed; see {folder / "worker.log"}')
        response = json.loads((folder / 'response.json').read_text())
        if (response['adapter_identity'] != identity or response['version'] != version
                or adapter_identity(adapter) != identity):
            raise ValueError('Sampler used a stale or mutated adapter')
        if [(r['id'], r['seed']) for r in response['items']] != [(r['id'], r['seed']) for r in items]:
            raise ValueError('Sampler changed row order or request seeds')
        return response

    def close(self):
        # generate() waits for and cleans its newly created process session,
        # including on timeout/failure, before returning to the caller.
        pass
