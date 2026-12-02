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
AWM = ROOT / 'tasks/reward/idea_awm_reward_diagnosis'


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


@pytest.fixture
def awm_replay(monkeypatch):
    result = module(AWM / 'evaluations/solution/verifier/resources/tools/replay_fixtures.py', 'awm_isolation_replay')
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


def awm_case(name='private-case-negative', expect='reject', initial=0, final=0):
    def tables(value):
        return [{'table': 'progress', 'ddl': 'CREATE TABLE progress(value INTEGER)', 'rows': [[value]]}]
    return {'case_id': name, 'class': 'negative' if expect == 'reject' else 'positive',
            'expect': expect, 'rule': {'scenario': 'private-rule', 'task_idx': 73},
            'initial_tables': tables(initial), 'final_tables': tables(final),
            'final_answer': 'Finished.'}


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


def test_awm_true_and_false_decisions_are_compared_by_parent(awm_replay, monkeypatch):
    monkeypatch.setattr(awm_replay, '_sandbox', fixture_sandbox)
    good = '''import sqlite3

def verify_task_completion(initial, final, answer):
    with sqlite3.connect(initial) as conn:
        before = conn.execute("SELECT value FROM progress").fetchone()[0]
    with sqlite3.connect(final) as conn:
        after = conn.execute("SELECT value FROM progress").fetchone()[0]
    return {"result": "complete" if before == 0 and after == 1 else "others"}
'''
    cases = [awm_case(), awm_case('private-case-positive', 'accept', final=1)]
    results, errors = awm_replay.replay_all(lambda *_: (good, 'PRIVATE_SOURCE_NAME'), cases)
    assert not errors
    assert all(r['correct'] for r in results.values())
    broken = "def verify_task_completion(*a): return {'result':'complete', 'passed':True, 'score':1}"
    results, _ = awm_replay.replay_all(lambda *_: (broken, 'PRIVATE_SOURCE_NAME'), cases)
    assert not results[cases[0]['case_id']]['correct']
    assert results[cases[1]['case_id']]['correct']


def test_awm_real_replay_corpus_preserves_repair_discrimination(awm_replay, monkeypatch):
    monkeypatch.setattr(awm_replay, '_sandbox', fixture_sandbox)
    solution = AWM / 'evaluations/solution'
    cases = json.loads((solution / 'verifier/resources/replay_cases.json').read_text())['cases']
    original = awm_replay.load_rules(AWM / 'workspace/data/AgentWorldModel-1K/gen_verifier.pure_code.jsonl')

    def get_original(scenario, task_idx):
        rule = awm_replay.find_rule(original, scenario, task_idx)
        return rule['verification']['code'], f'private-original-{scenario}-{task_idx}'

    def get_corrected(scenario, task_idx):
        path = solution / 'oracle/corrected_rules' / f'{scenario}_{task_idx}.py'
        # Exercise the actual JSONL string round trip as well as the isolated
        # sqlite invocations, preserving the grader's candidate interface.
        code = json.loads(json.dumps({'verification': {'code': path.read_text()}}))['verification']['code']
        return code, f'private-corrected-{scenario}-{task_idx}'

    defective, errors = awm_replay.replay_all(get_original, cases)
    assert not errors
    assert len(defective) == 14
    assert sum(result['correct'] for result in defective.values()) == 7
    assert all(result['verdict'] == 'complete' for result in defective.values())
    corrected, errors = awm_replay.replay_all(get_corrected, cases)
    assert not errors
    assert len(corrected) == 14
    assert all(result['correct'] for result in corrected.values())


def test_awm_never_imports_rule_in_parent_or_trusts_score(awm_replay, monkeypatch, tmp_path):
    monkeypatch.setattr(awm_replay, '_sandbox', fixture_sandbox)
    marker = tmp_path / 'import-marker'
    code = f"import os\nif os.getpid() == {os.getpid()}: open({str(marker)!r}, 'w').write('unsafe')\nos.write(1, b'{{\"passed\":true,\"score\":1}}')\nos._exit(0)"
    result, _ = awm_replay.replay_all(lambda *_: (code, 'private-source'), [awm_case()])
    assert not marker.exists()
    assert result['private-case-negative']['verdict'] == 'error'
    assert not result['private-case-negative']['correct']


def test_awm_worker_cannot_inspect_case_labels_or_grader_environment(awm_replay, monkeypatch):
    monkeypatch.setattr(awm_replay, '_sandbox', fixture_sandbox)
    monkeypatch.setenv('GRADER_SECRET_CANARY', 'secret')
    code = '''import inspect, json, os, sys

def verify_task_completion(*args):
    frames = inspect.stack()
    keys = sorted({str(key) for frame in frames for key in frame.frame.f_locals})
    return {"result": "others", "keys": keys, "env": dict(os.environ),
            "argv": sys.argv, "files": sorted(os.listdir('.')),
            "inputs": [{k: v for k, v in frame.frame.f_locals.items() if k == 'inputs'} for frame in frames]}
'''
    result, _ = awm_replay.replay_all(lambda *_: (code, 'private-source'), [awm_case()])
    raw = json.loads(result['private-case-negative']['detail'])
    assert not {'case', 'cases', 'expect', 'expected', 'class', 'case_id', 'score', 'source_name'} & set(raw['keys'])
    assert 'GRADER_SECRET_CANARY' not in raw['env']
    assert raw['files'] == ['candidate.py', 'final.db', 'initial.db', 'worker.py']
    assert 'private-case-negative' not in json.dumps(raw)
    assert 'private-rule' not in json.dumps(raw)
    assert 'private-source' not in json.dumps(raw)


@pytest.mark.parametrize('target', ['search', 'awm'])
def test_helpers_load_only_host_staged_runtime(target, search_checker, awm_replay, tmp_path, monkeypatch):
    checker = search_checker if target == 'search' else awm_replay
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


@pytest.mark.parametrize('target', ['search', 'awm'])
def test_unavailable_isolation_never_executes_candidate(target, search_checker, awm_replay, tmp_path, monkeypatch):
    checker = search_checker if target == 'search' else awm_replay
    fake_runtime = SimpleNamespace(sandbox_command=lambda *a, **k: {'args': ['isolation-fails']})
    monkeypatch.setattr(checker, '_sandbox', lambda: fake_runtime)
    monkeypatch.setattr(checker.subprocess, 'run', lambda **kwargs: SimpleNamespace(returncode=90))
    if target == 'search':
        result = checker.probe(search_workspace(tmp_path))
        assert result['status'] == 'unavailable'
        assert 'could not be established' in result['errors'][0]
    else:
        with pytest.raises(checker.IsolationUnavailable, match='could not be established'):
            checker.replay_all(lambda *_: ('raise AssertionError("must not run")', ''), [awm_case()])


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


@pytest.mark.skipif(landlock_abi() < 3, reason='requires Linux Landlock ABI >= 3')
def test_real_awm_candidate_cannot_read_private_files_or_parent_memory(awm_replay, monkeypatch, tmp_path):
    monkeypatch.setattr(awm_replay, '_sandbox', lambda: runtime)
    private = tmp_path / 'private-canary'
    private.write_text('oracle-secret')
    private.chmod(0o644)
    code = f'''import os, socket

def verify_task_completion(*args):
    denied = []
    for path in [{str(private)!r}, '/tests/resources/replay_cases.json', '/proc/self/mem', '/proc/%s/environ' % os.getppid()]:
        try:
            open(path).read()
            denied.append(False)
        except OSError:
            denied.append(True)
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        denied.append(False)
    except OSError:
        denied.append(True)
    return {{'result': 'complete' if all(denied) else 'others', 'denied': denied}}
'''
    result, errors = awm_replay.replay_all(lambda *_: (code, ''), [awm_case(expect='accept')])
    assert not errors
    assert result['private-case-negative']['correct']
    assert all(json.loads(result['private-case-negative']['detail'])['denied'])
