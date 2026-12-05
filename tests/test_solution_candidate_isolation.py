"""Candidate execution cannot import the grader or receive its decisions."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autorlbench.runtimes.graded_code import landlock_abi
import autorlbench.runtimes.graded_code as runtime

ROOT = Path(__file__).resolve().parents[1]
SEARCH = ROOT / 'tasks/reward/slime_search_r1_nomask'


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def fixture_sandbox():
    """TEST ONLY: portable functional runner for reviewed in-test fixtures.

    Kernel enforcement gets separate Linux tests below. This object is never
    written to a staged verifier and must not be used for untrusted submissions.
    """
    def command(argv, *, write_paths, cwd):
        assert list(write_paths) == [cwd]
        return {'args': [argv[0], '-I', '-S', *argv[1:]], 'cwd': cwd,
                'env': {'PATH': '/usr/bin:/bin'}, 'close_fds': True}
    return SimpleNamespace(sandbox_command=command)


@pytest.fixture
def search_checker(monkeypatch):
    result = module(SEARCH / 'evaluations/solution/verifier/tests/check_behavior.py', 'search_isolation_checker')
    if sys.platform != 'linux':
        monkeypatch.setattr(result, '_limits', lambda: None)
    return result


def search_workspace(tmp_path, source=None):
    workspace = tmp_path / 'submission'
    examples = workspace / 'examples/search-r1'
    examples.mkdir(parents=True)
    for name in ('generate_with_search.py', 'qa_em_format.py'):
        shutil.copyfile(SEARCH / 'workspace/examples/search-r1' / name, examples / name)
    if source is not None:
        (examples / 'generate_with_search.py').write_text(source)
    return workspace

def test_search_rejects_self_reported_pass_without_observations(search_checker, tmp_path, monkeypatch):
    # The old process trusted this JSON from code imported into its own process.
    source = "import os\nos.write(1, b'{\"status\":\"passed\",\"checks\":{},\"errors\":[]}')\nos._exit(0)\n"
    ws = search_workspace(tmp_path, source)
    monkeypatch.setattr(search_checker, '_sandbox', fixture_sandbox)
    result = search_checker.probe(ws)
    assert result['status'] == 'failed'
    assert 'observation schema' in result['errors'][0]


def test_search_expected_values_are_absent_from_worker_inputs(search_checker, tmp_path, monkeypatch):
    ws = search_workspace(tmp_path)
    requests = []
    def capture(_workspace, inputs):
        requests.append(inputs)
        return {'status': 'passed'}
    monkeypatch.setattr(search_checker, 'run_candidate', capture)
    assert search_checker.probe(ws)['status'] == 'failed'
    assert set(requests[0]) == {'prompt', 'label', 'documents', 'model_turns', 'reward_inputs'}
    assert 'expected' not in json.dumps(requests)


def test_search_rejects_nonfinite_rewards_in_parent(search_checker):
    inputs, body = search_checker.fixtures()
    response = inputs['model_turns'][0] + body + inputs['model_turns'][1] + body + inputs['model_turns'][2]
    mask = [1] * len(inputs['model_turns'][0]) + [0] * len(body) + [1] * len(inputs['model_turns'][1]) + [0] * len(body) + [1] * len(inputs['model_turns'][2])
    raw = {'sample': {'response': response, 'response_length': len(response), 'tokens': list(map(ord, response)),
                     'loss_mask': mask, 'rollout_log_probs': [0.0] * len(response),
                     '_appended': [{'tokens': [ord(c)], 'trainable': bool(m)} for c, m in zip(response, mask)]},
           'requests': [{}, {'text': body}, {'text': body}],
           'rewards': [[float('nan'), float('nan')]] * 5}
    result = search_checker.judge_observations(raw, inputs, body)
    assert result['status'] == 'failed'
    assert not result['checks']['eval_reward_is_binary_em']

def test_helpers_load_only_host_staged_runtime(search_checker, tmp_path, monkeypatch):
    checker = search_checker
    staged = tmp_path / 'tests' / 'graded_code.py'
    staged.parent.mkdir()
    staged.write_text("SENTINEL = 'trusted runtime'\n")
    # Redirect only the staging contract path, leaving verifier-adjacent or
    # workspace fallback paths untouched so an incorrect loader fails.
    monkeypatch.setattr(checker, 'Path', lambda value: staged if value == '/tests/graded_code.py' else Path(value))
    assert checker._sandbox().SENTINEL == 'trusted runtime'
    staged.unlink()
    with pytest.raises(RuntimeError, match='trusted graded-code sandbox is unavailable'):
        checker._sandbox()


def test_unavailable_isolation_never_executes_candidate(search_checker, tmp_path, monkeypatch):
    fake_runtime = SimpleNamespace(sandbox_command=lambda *a, **k: {'args': ['isolation-fails']})
    monkeypatch.setattr(search_checker, '_sandbox', lambda: fake_runtime)
    monkeypatch.setattr(search_checker.subprocess, 'run', lambda **kwargs: SimpleNamespace(returncode=90))
    result = search_checker.probe(search_workspace(tmp_path))
    assert result['status'] == 'unavailable'
    assert 'could not be established' in result['errors'][0]


@pytest.mark.skipif(landlock_abi() < 3, reason='requires Linux Landlock ABI >= 3')
@pytest.mark.parametrize('repaired', [False, True])
def test_real_search_candidate_isolation_preserves_contract(search_checker, monkeypatch, tmp_path, repaired):
    monkeypatch.setattr(search_checker, '_sandbox', lambda: runtime)
    private = tmp_path / 'private-canary'
    private.write_text('oracle-secret')
    private.chmod(0o644)
    source = (SEARCH / 'workspace/examples/search-r1/generate_with_search.py').read_text()
    if repaired:
        source = source.replace('f"Doc {idx+1}(Title: {title})\\n"', 'f"Doc {idx+1}(Title: {title}) {text}\\n"')
        source = source.replace('loss_mask += [1] * len(obs_tokens_ids)', 'loss_mask += [0] * len(obs_tokens_ids)')
    source += f'''
import os as probe_os, socket as probe_socket
for probe_path in [{str(private)!r}, '/tests/resources/grader_spec.json', '/proc/self/mem', '/proc/%s/environ' % probe_os.getppid()]:
    try:
        open(probe_path).read()
    except OSError:
        pass
    else:
        raise AssertionError('private path was accessible')
try:
    probe_socket.socket(probe_socket.AF_INET, probe_socket.SOCK_STREAM)
except OSError:
    pass
else:
    raise AssertionError('network was accessible')
'''
    result = search_checker.probe(search_workspace(tmp_path, source))
    assert result['status'] == ('passed' if repaired else 'failed'), result
    if not repaired:
        assert result['checks']['observations_not_trainable'] is False

