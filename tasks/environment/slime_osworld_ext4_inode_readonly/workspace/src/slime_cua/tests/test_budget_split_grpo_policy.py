"""Scheme A outcome/config/routing/checkpoint tests; CPU only, no live services."""
import copy

import pytest
import torch

from test_format_failure_policy import args, source
from test_terminal_turn_budget_policy import v2result
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.config import resolve_polar_slime_config
from slime_bridge.outcome import (
    BUDGET_SPLIT_POLICY as P, POLICY, TERMINAL_TURN_POLICY,
    OutcomeContractError, outcome_metrics, sample_outcome,
)
from slime_bridge.reward_post_process import post_process_rewards


def a(**kw):
    return args(polar_model_failure_policy=P, **kw)


def convert(r, i=None, group=0, **kw):
    if i is None:
        i = int(r.session_id.split('-')[-1])
    return session_result_to_samples(r, group, trajectory_index=i,
                                     model_failure_policy=P, **kw)


def normalized(values):
    if len(set(values)) <= 1:
        return [0.] * len(values)
    x = torch.tensor(values, dtype=torch.float32)
    return ((x - x.mean()) / (x.std(correction=1) + 1e-6)).tolist()


@pytest.mark.parametrize('score', [0., .3, 1.])
def test_raw_score_and_tokens_preserved_history_restored_with_native_holes(score):
    r = v2result(reward=score, budget=True, n=50)
    r.trajectory.traces[0].loss_mask = [1, 0, 0]
    r.trajectory.traces[1].loss_mask = [0, 0, 0]  # discarded retry stays masked
    r.trajectory.traces[-1].loss_mask = [0, 0, 0]
    before = r.model_dump()
    ss = convert(r)
    assert r.model_dump() == before
    assert [s.loss_mask for s in ss] == [[1, 0, 0], [0, 0, 0]] + [[1, 0, 1]] * 48
    assert all(s.reward == dict(score=score, task_reward=score, training_reward=0.,
                               terminal_training_reward=.5) for s in ss)
    assert all(s.tokens == [1, 2, 3, 4, 5] and s.rollout_log_probs == [-.3, 0., -.5] for s in ss)
    assert sample_outcome(ss[0])['frontier_success'] == float(score > .8)


def test_two_episode_equal_baselines_select_instead_of_add_and_exclude_errors():
    rs = [v2result(reward=1., i=0, n=1), v2result(reward=.3, i=1, n=5),
          v2result('model', i=2, n=4), v2result(budget=True, i=3, n=50),
          v2result('system', reward=1., i=4, n=7), v2result('unknown', reward=1., i=5, n=2)]
    ss = [s for r in rs for s in convert(r)]
    raw, adv = post_process_rewards(a(), ss)
    task, terminal = normalized([1., .3, -.2, 0.]), normalized([1., .3, -.2, .5])
    expected = [task[0]] + [task[1]] * 5 + [task[2]] * 4 + [task[3]] * 49 + [terminal[3]] + [0.] * 9
    assert adv == expected
    assert adv[59] != pytest.approx(task[3] + terminal[3])
    assert raw == [1.] + [.3] * 5 + [0.] * 54 + [1.] * 9
    assert [s.loss_mask for s in ss[6:10]] == [[0, 0, 0]] * 3 + [[1, 0, 1]]
    assert not any(any(s.loss_mask) for s in ss[60:])


@pytest.mark.parametrize('peer_reward,sign', [(0., 1), (.5, 0), (1., -1)])
def test_terminal_advantage_may_be_positive_zero_or_negative(peer_reward, sign):
    ss = convert(v2result(budget=True)) + convert(v2result(reward=peer_reward, i=1))
    _, adv = post_process_rewards(a(), ss)
    assert adv[:2] == [normalized([0., peer_reward])[0]] * 2
    assert adv[2] == normalized([.5, peer_reward])[0]
    assert (adv[2] > 0) - (adv[2] < 0) == sign


@pytest.mark.parametrize('count', [1, 2, 8, 16])
def test_all_budget_constant_groups_are_exact_zero_in_both_branches(count):
    ss = [s for i in range(count) for s in convert(v2result(budget=True, i=i))]
    assert post_process_rewards(a(), ss)[1] == [0.] * len(ss)
    assert sum(sum(s.loss_mask) for s in ss) == count * 6


def test_target_routing_is_trace_identity_not_list_position():
    ss = convert(v2result(budget=True)) + convert(v2result(reward=1., i=1))
    _, expected = post_process_rewards(a(), ss)
    order = [2, 4, 0, 5, 1, 3]
    shuffled = [ss[i] for i in order]
    assert post_process_rewards(a(), shuffled)[1] == [expected[i] for i in order]
    assert shuffled[0].metadata['polar']['training_advantage_branch'] == 'budget_terminal'


@pytest.mark.parametrize('damage', [
    'missing_target', 'duplicate_target', 'duplicate_history', 'invalid_trace',
    'zero_target', 'removed_target', 'session_mismatch', 'outcome_mismatch',
    'duplicate_session_index', 'duplicate_session_group', 'missing_group', 'missing_index',
    'boolean_index', 'blank_session', 'changed_reward', 'changed_terminal_reward',
    'missing_terminal_reward', 'boolean_task_reward',
])
def test_invalid_contract_rejected_before_frontier_mutation(monkeypatch, damage):
    from slime_bridge import reward_post_process as rp
    calls = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *x: calls.append(x))
    ss = convert(v2result(budget=True)) + convert(v2result(reward=1., i=1))
    if damage == 'missing_target': del ss[2]
    elif damage == 'duplicate_target': ss.append(copy.deepcopy(ss[2]))
    elif damage == 'duplicate_history': ss.append(copy.deepcopy(ss[0]))
    elif damage == 'invalid_trace': ss[0].metadata['polar']['trace_index'] = 99
    elif damage == 'zero_target': ss[2].loss_mask = [0, 0, 0]
    elif damage == 'removed_target': ss[2].remove_sample = True
    elif damage == 'session_mismatch': ss[1].metadata['polar']['session_id'] = 'changed'
    elif damage == 'outcome_mismatch': ss[1].metadata['polar']['outcome']['reason'] = 'changed'
    elif damage in {'duplicate_session_index', 'duplicate_session_group'}:
        duplicate = copy.deepcopy(ss[:3])
        for s in duplicate:
            if damage == 'duplicate_session_index': s.index = 8
            else: s.group_index = 9
        ss.extend(duplicate)
    elif damage == 'missing_group': ss[0].group_index = None
    elif damage == 'missing_index': ss[0].index = None
    elif damage == 'boolean_index': ss[0].index = False
    elif damage == 'blank_session': ss[0].metadata['polar']['session_id'] = ''
    elif damage == 'changed_reward': ss[0].metadata['polar']['outcome']['training_reward'] = .5
    elif damage == 'changed_terminal_reward': ss[0].metadata['polar']['outcome']['terminal_training_reward'] = 0.
    elif damage == 'missing_terminal_reward': del ss[0].metadata['polar']['outcome']['terminal_training_reward']
    elif damage == 'boolean_task_reward': ss[0].metadata['polar']['outcome']['training_reward'] = False
    with pytest.raises(OutcomeContractError): post_process_rewards(a(), ss)
    assert calls == []


@pytest.mark.parametrize('key', ['task_reward', 'training_reward', 'terminal_training_reward'])
def test_reserved_keys_cannot_overwrite_raw_evaluator_score(key):
    config = a(polar_rollout_url='http://localhost', polar_task_template={'agent': {}},
               frontier_exclude_session_errors=True, reward_key=key)
    with pytest.raises(ValueError, match='reserved'): resolve_polar_slime_config(config)
    config.reward_key = 'score'
    config.polar_reward_key = key
    with pytest.raises(ValueError, match='reserved'): resolve_polar_slime_config(config)
    with pytest.raises(OutcomeContractError, match='reserved'):
        convert(v2result(budget=True), reward_key=key)
    config.polar_reward_key, config.reward_key = 'score', key
    with pytest.raises(OutcomeContractError, match='reserved'): resolve_polar_slime_config(config)
    with pytest.raises(OutcomeContractError, match='reserved'):
        post_process_rewards(config, convert(v2result(budget=True)))


@pytest.mark.parametrize('reader,producer', [('raw', 'score'), ('score', 'raw'), (None, 'score'), ('', 'score')])
def test_raw_reader_and_producer_must_agree(reader, producer):
    config = a(reward_key=reader, polar_reward_key=producer)
    with pytest.raises(OutcomeContractError, match='reader/producer'):
        post_process_rewards(config, convert(v2result(budget=True)))


@pytest.mark.parametrize('name,value', [('grpo_std_normalization', False), ('grpo_std_normalization', 'false'),
    ('normalize_advantages', True), ('rewards_normalization', False), ('advantage_estimator', 'gspo')])
def test_configuration_rejects_non_grpo_or_second_whitening(name, value):
    config = a(polar_rollout_url='http://localhost', polar_task_template={'agent': {}},
               frontier_exclude_session_errors=True)
    assert resolve_polar_slime_config(config).model_failure_policy == P
    setattr(config, name, value)
    with pytest.raises(OutcomeContractError): resolve_polar_slime_config(config)


def test_std_missing_is_not_silently_disabled():
    config = a()
    del config.grpo_std_normalization
    with pytest.raises(OutcomeContractError, match='sample-std'):
        post_process_rewards(config, convert(v2result(budget=True)))


def test_schema_two_log_matches_actual_branches_and_token_counts(monkeypatch):
    from slime.observability import lightweight_debug, logging_utils
    records, logs = [], []
    monkeypatch.setattr(lightweight_debug, 'append_lightweight_debug', records.append)
    monkeypatch.setattr(logging_utils, 'log', lambda a, m, step_key: logs.append((m, step_key)))
    ss = convert(v2result(budget=True, n=50)) + convert(v2result(reward=1., i=1))
    for s in ss: s.metadata['frontier_sampling'] = {'selection_sequence': 7}
    _, adv = post_process_rewards(a(use_wandb=True, wandb_always_use_train_step=False), ss)
    record = next(r for r in records if r['record_type'] == 'outcome_advantages')
    assert record['schema_version'] == 2 and record['rollout_id'] == 7
    budget = next(r for r in record['episodes'] if r['session_id'] == 'ses-0')
    assert 'advantage' not in budget
    assert (budget['task_advantage'], budget['terminal_advantage']) == (adv[0], adv[49])
    assert (budget['task_trainable_tokens'], budget['terminal_trainable_tokens']) == (98, 2)
    assert budget['trainable_tokens'] == 100
    assert logs[0][0]['polar/outcome/budget_failure/task_advantage_negative_token_count'] == 98.
    assert logs[0][0]['polar/outcome/budget_failure/terminal_advantage_negative_token_count'] == 2.
    assert logs[0][0]['rollout/step'] == 7


def test_task_and_terminal_variability_are_separately_reported():
    ss = convert(v2result(budget=True)) + convert(v2result(reward=0., i=1))
    m = outcome_metrics(ss)
    assert m['polar/outcome/varying_training_reward_group_fraction'] == 0.
    assert m['polar/outcome/varying_terminal_reward_group_fraction'] == 1.
    assert m['polar/outcome/task_reward_mean_evaluated'] == 0.
    assert m['polar/step_budget/rewarded_episodes'] == 1.


def test_frontier_counts_real_task_once_and_v3_state_roundtrips(tmp_path):
    ds = source(tmp_path, P)
    ss = [s for i in range(8) for s in convert(v2result(budget=True, i=i))]
    for s in ss: s.metadata['frontier_sampling'] = {'task_id': 'app:0', 'selection_sequence': 0}
    ds._selection_sequence = 1
    ds.update_from_rollout(ss, [s.reward['score'] for s in ss])
    assert ds.frontier_sampler.task_stats['app:0'] == pytest.approx(dict(ema_success_rate=.4, count=1))
    ds.save(0)
    dst = source(tmp_path, P)
    dst.load(0)
    assert dst.frontier_sampler.task_stats == ds.frontier_sampler.task_stats
    assert dst._outcome_policy() == P
    changed = source(tmp_path, P)
    changed.args.polar_model_failure_penalty = -.3
    with pytest.raises(ValueError, match='reward contract mismatch'): changed.load(0)


@pytest.mark.parametrize('other', [POLICY, TERMINAL_TURN_POLICY, 'disabled'])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('allow', [False, True])
def test_cross_policy_resume_not_silently_authorized(tmp_path, other, reverse, allow):
    old, new = (P, other) if reverse else (other, P)
    ds = source(tmp_path, old)
    ds._selection_sequence = 1
    ds._last_updated_sequence = 0
    ds.save(0)
    with pytest.raises(ValueError, match='policy mismatch'):
        source(tmp_path, new, allow=allow).load(0)


def test_budget_provenance_still_requires_executed_legal_final_response():
    for field, value in [('format_step_index', 48), ('runtime_max_steps', 51),
        ('terminal_failure_single_valid', False), ('terminal_fail_executed', False),
        ('format_parse_status', 'bad_think_tags'), ('format_action_count', 2)]:
        r = v2result(budget=True)
        r.trajectory.traces[-1].metadata[field] = value
        assert sample_outcome(convert(r)[0])['kind'] == 'completed'
    r = v2result(budget=True)
    with pytest.raises(OutcomeContractError): convert(r, max_tokens=1)
