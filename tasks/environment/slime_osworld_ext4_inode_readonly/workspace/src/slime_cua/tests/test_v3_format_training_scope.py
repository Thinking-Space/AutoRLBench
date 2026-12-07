"""CPU contracts for opt-in v3 whole-trajectory format-failure training.

No model forward, Ray, GPU, VMSS, network collector, or live-training claim.
The actual production Slime loss bodies are reused from the independent CPU
loss audit; only already-computed logprobs and single-process context are fake.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from test_budget_split_grpo_policy import a, convert, normalized, v2result
from test_budget_split_grpo_loss import loss_bodies, run_outer
from test_format_failure_policy import args, source
from test_mage_hybrid_format_retry import new_result
from polar.rollout.models import TaskResult
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.config import resolve_polar_slime_config
from slime_bridge.outcome import (
    BUDGET_SPLIT_POLICY as P, POLICY, TERMINAL_TURN_POLICY,
    OutcomeContractError, outcome_metrics, sample_outcome,
)
from slime_bridge.reward_post_process import post_process_rewards
from slime_bridge.rollout import _convert_episode_to_samples, _convert_task_result_to_samples

FLAG = 'polar_format_failure_train_entire_trajectory'
SCOPE = 'format_failure_training_scope'


def config_args(enabled=False, **kwargs):
    return args(**{'polar_model_failure_policy': P, FLAG: enabled,
                   'polar_rollout_url': 'http://localhost:1234',
                   'polar_task_template': {'agent': {}},
                   'frontier_exclude_session_errors': True, **kwargs})


def format_result(protocol='legacy', *, i=0, reward=0.):
    """Two valid histories, a native-zero trace, a discarded retry, final error."""
    result = v2result('model', i=i, reward=reward, n=5)
    if protocol == 'new':
        result.trajectory.metadata['end_reason'] = 'format_error'
        result.trajectory.traces[-1] = copy.deepcopy(new_result().trajectory.traces[-1])
        result.trajectory.traces[-1].reward = reward
    result.trajectory.traces[0].loss_mask = [1, 0, 0]
    result.trajectory.traces[1].loss_mask = [0, 0, 0]
    # Even a stale, nonzero builder mask cannot authorize a discarded retry.
    result.trajectory.traces[2].metadata[
        'format_error_discarded' if protocol == 'new' else 'empty_action_discarded'
    ] = True
    return result


def samples_for(result, enabled):
    return convert(result, format_failure_train_entire_trajectory=enabled)


def cohort(enabled, *, budget_reward=.3):
    results = [v2result(reward=1., i=0, n=1), v2result(reward=.3, i=1, n=5),
               format_result('new', i=2, reward=1.),
               v2result(reward=budget_reward, i=3, n=50, budget=True),
               v2result('system', reward=1., i=4, n=3)]
    results[3].trajectory.traces[0].loss_mask = [1, 0, 0]
    results[3].trajectory.traces[1].loss_mask = [0, 0, 0]
    results[3].trajectory.traces[-1].loss_mask = [0, 0, 0]
    samples = [s for result in results for s in samples_for(result, enabled)]
    raw, advantages = post_process_rewards(a(**{FLAG: enabled}), samples)
    return results, samples, raw, advantages


def without_scope(samples):
    """Compare all sample state, ignoring only the new protocol annotation."""
    snapshots = []
    for sample in copy.deepcopy(samples):
        sample.metadata['polar']['outcome'].pop(SCOPE, None)
        snapshots.append(vars(sample))
    return snapshots


@pytest.mark.parametrize('protocol', ['legacy', 'new'])
def test_default_and_explicit_false_preserve_terminal_only_exactly(protocol):
    result = format_result(protocol)
    before = result.model_dump()
    default, explicit = convert(result), samples_for(result, False)
    assert without_scope(default) == without_scope(explicit)
    assert [s.loss_mask for s in default] == [[0, 0, 0]] * 4 + [[1, 0, 1]]
    assert all(sample_outcome(s)[SCOPE] == 'terminal_only' for s in default)
    assert result.model_dump() == before
    assert post_process_rewards(a(), default) == post_process_rewards(a(**{FLAG: False}), explicit)


@pytest.mark.parametrize('protocol', ['legacy', 'new'])
def test_enabled_preserves_native_history_holes_and_zeroes_discarded(protocol):
    result = format_result(protocol)
    before = result.model_dump()
    samples = samples_for(result, True)
    assert [s.loss_mask for s in samples] == [
        [1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 1], [1, 0, 1]]
    assert result.model_dump() == before
    for sample in samples:
        assert sample.tokens == [1, 2, 3, 4, 5]
        assert sample.rollout_log_probs == [-.3, 0., -.5]
        assert sample.status.name == 'FAILED'
        outcome = sample_outcome(sample)
        assert outcome[SCOPE] == 'whole_trajectory'
        assert outcome['kind'] == 'model_format_failure'
        assert outcome['training_reward'] == -.2 and outcome['frontier_success'] == 0.
        assert outcome['terminal_training_reward'] is None
        assert sample.reward == dict(score=0., task_reward=0., training_reward=-.2,
                                     terminal_training_reward=None)


@pytest.mark.parametrize('patch', [
    {'format_input_observation_valid': False}, {'format_input_observation_valid': None},
    {'format_parse_status': 'missing_action_line'}, {'format_parse_status': None},
    {'format_broken': True}, {'format_broken': None},
    {'format_broken_reason': 'missing_parser_metadata'},
    {'format_error_discarded': True}, {'empty_action_discarded': True},
])
def test_whole_history_requires_positive_validity_evidence(patch):
    result = format_result('new')
    result.trajectory.traces[0].metadata.update(patch)
    samples = samples_for(result, True)
    assert sample_outcome(samples[0])['kind'] == 'model_format_failure'
    assert samples[0].loss_mask == [0, 0, 0]
    assert samples[3].loss_mask == [1, 0, 1] and samples[-1].loss_mask == [1, 0, 1]


@pytest.mark.parametrize('patch,trainable', [
    ({'format_validation_contract': 1, 'format_accepted_action_count': 1}, True),
    ({'format_validation_contract': 1, 'format_accepted_action_count': 3,
      'format_action_count': 3}, True),
    ({'format_validation_contract': 1, 'format_accepted_action_count': 1,
      'format_action_count': 3}, True),
    ({'format_validation_contract': 1, 'format_accepted_action_count': 3,
      'format_action_count': 1}, False),
    ({'format_validation_contract': True, 'format_accepted_action_count': 1}, False),
    ({'format_validation_contract': None, 'format_accepted_action_count': 1}, False),
    ({'format_validation_contract': 1, 'format_accepted_action_count': 0}, False),
    ({'format_validation_contract': 1, 'format_accepted_action_count': True}, False),
    ({'format_validation_contract': 1, 'format_accepted_action_count': None}, False),
])
def test_new_history_receipt_must_prove_actions_were_accepted(patch, trainable):
    result = format_result('new')
    result.trajectory.traces[0].metadata.update(patch)
    samples = samples_for(result, True)
    assert samples[0].loss_mask == ([1, 0, 0] if trainable else [0, 0, 0])
    assert sample_outcome(samples[0])['kind'] == 'model_format_failure'


@pytest.mark.parametrize('field', ['format_validation_contract', 'format_accepted_action_count',
    'format_error_retry_budget', 'format_error_discarded', 'format_error_exhausted',
    'format_error_resamples', 'format_error_attempt'])
@pytest.mark.parametrize('value', [False, 0, None])
def test_any_partial_new_receipt_cannot_fall_back_to_legacy_history(field, value):
    result = format_result('legacy')
    history = result.trajectory.traces[0]
    history.metadata[field] = value
    # Presence, not truthiness, opts into the new receipt. None/False/0 must
    # not launder an incomplete receipt into accepted legacy-format history.
    samples = samples_for(result, True)
    assert samples[0].loss_mask == [0, 0, 0]
    assert samples[3].loss_mask == [1, 0, 1]
    assert sample_outcome(samples[0])['kind'] == 'model_format_failure'


@pytest.mark.parametrize('patch', [
    {'format_accepted_action_count': 0, 'format_error_retry_budget': 2},
    {'format_accepted_action_count': 1},
    {'format_error_retry_budget': 2},
    {'format_error_resamples': 1},
    {'format_validation_contract': 1},
])
def test_new_history_needs_both_valid_version_and_accepted_action_evidence(patch):
    result = format_result('legacy')
    result.trajectory.traces[0].metadata.update(patch)
    samples = samples_for(result, True)
    assert samples[0].loss_mask == [0, 0, 0]
    assert samples[-1].loss_mask == [1, 0, 1]


@pytest.mark.parametrize('value', ['missing', None, 0, True, False, -1, 1.5, '1'])
def test_legacy_valid_format_history_still_requires_positive_integer_parsed_actions(value):
    result = format_result('legacy')
    history = result.trajectory.traces[0]
    if value == 'missing':
        history.metadata.pop('format_action_count')
    else:
        history.metadata['format_action_count'] = value
    samples = samples_for(result, True)
    assert history.metadata['format_parse_status'] == 'ok'
    assert history.metadata['format_broken'] is False
    assert samples[0].loss_mask == [0, 0, 0]
    assert samples[3].loss_mask == [1, 0, 1]
    assert sample_outcome(samples[0])['kind'] == 'model_format_failure'


@pytest.mark.parametrize('failure', ['unknown', 'observation', 'timeout', 'aborted',
                                     'evaluation_error', 'evaluation_nested', 'missing_evaluation'])
@pytest.mark.parametrize('protocol', ['legacy', 'new'])
def test_flag_never_unmasks_infrastructure_unknown_or_invalid_evaluation(failure, protocol):
    result = format_result(protocol, reward=1.)
    if failure == 'unknown': result.trajectory.metadata['end_reason'] = 'exception'
    elif failure == 'observation': result.trajectory.metadata['end_reason'] = 'observation_error'
    elif failure == 'timeout': result.status = 'TIMEOUT'
    elif failure == 'aborted': result.trajectory.traces[-1].finish_reason = 'abort'
    elif failure == 'evaluation_error': result.trajectory.metadata['evaluation_error'] = 'failure'
    elif failure == 'evaluation_nested': result.trajectory.metadata['evaluation']['error'] = 'failure'
    else: result.trajectory.metadata.pop('evaluation')
    for enabled in [False, True]:
        samples = samples_for(result, enabled)
        assert not any(any(s.loss_mask) for s in samples)
        assert all(not sample_outcome(s)['training_eligible'] for s in samples)
        assert all(sample_outcome(s)['training_reward'] is None for s in samples)
        assert post_process_rewards(a(**{FLAG: enabled}), samples)[1] == [0.] * len(samples)


@pytest.mark.parametrize('parsed', [0, 1, 3])
def test_new_protocol_only_discarded_retries_do_not_invent_history_training(parsed):
    result = new_result(parsed=parsed)
    samples = samples_for(result, True)
    assert [s.loss_mask for s in samples] == [[0, 0, 0], [0, 0, 0], [1, 0, 1]]
    assert sample_outcome(samples[-1])['kind'] == 'model_format_failure'
    assert post_process_rewards(a(**{FLAG: True}), samples)[1] == [0.] * 3


def test_completed_recovered_new_retry_is_unchanged_by_training_scope():
    result = new_result()
    result.status = result.trajectory.status = 'COMPLETED'
    result.error = result.trajectory.error = None
    result.trajectory.metadata['end_reason'] = 'max_steps'
    final = result.trajectory.traces[-1]
    final.loss_mask = [1, 0, 0]
    final.metadata.update(format_parse_status='ok', format_broken=False,
                          format_error_exhausted=False, format_action_count=1,
                          format_accepted_action_count=1, format_error_resamples=2)
    old, new = samples_for(result, False), samples_for(result, True)
    assert without_scope(old) == without_scope(new)
    assert [s.loss_mask for s in new] == [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
    assert outcome_metrics(old) == outcome_metrics(new)
    assert outcome_metrics(new)['polar/format/recovered_step_count'] == 1
    assert post_process_rewards(a(**{FLAG: True}), new) == post_process_rewards(a(), old)


def test_completed_recovered_historical_retry_is_unchanged_by_training_scope():
    result = v2result(reward=.3, n=4)
    result.trajectory.traces[1].metadata.update(empty_action_discarded=True,
        format_parse_status='bad_tool_call_json', format_broken=True)
    result.trajectory.traces[1].loss_mask = [0, 0, 0]
    result.trajectory.traces[0].loss_mask = [1, 0, 0]
    result.trajectory.traces[-1].metadata['empty_action_resamples'] = 1
    old, new = samples_for(result, False), samples_for(result, True)
    assert without_scope(old) == without_scope(new)
    assert [s.loss_mask for s in new] == [[1, 0, 0], [0, 0, 0], [1, 0, 1], [1, 0, 1]]
    assert post_process_rewards(a(**{FLAG: True}), new) == post_process_rewards(a(), old)


@pytest.mark.parametrize('score', [0., .3, 1.])
def test_50_budget_masks_raw_rewards_and_both_episode_equal_advantages_unchanged(score):
    _, old, old_raw, old_adv = cohort(False, budget_reward=score)
    results, samples, raw, advantages = cohort(True, budget_reward=score)
    assert raw == old_raw and advantages == old_adv
    task, terminal = normalized([1., .3, -.2, 0.]), normalized([1., .3, -.2, .5])
    expected = [task[0]] + [task[1]] * 5 + [task[2]] * 5 + [task[3]] * 49 + [terminal[3]] + [0.] * 3
    assert advantages == expected
    assert raw == [1.] + [.3] * 5 + [1.] * 5 + [score] * 50 + [1.] * 3
    budget = [s for s in samples if s.index == 3]
    old_budget = [s for s in old if s.index == 3]
    assert without_scope(budget) == without_scope(old_budget)
    assert [s.loss_mask for s in budget] == [[1, 0, 0], [0, 0, 0]] + [[1, 0, 1]] * 48
    assert all(s.reward == dict(score=score, task_reward=score, training_reward=0.,
                               terminal_training_reward=.5) for s in budget)
    assert all(sample_outcome(s)['frontier_success'] == float(score > .8) for s in budget)
    assert all(s.metadata['polar']['training_advantage_branch'] == 'task'
               for s in samples if s.index == 2)
    assert advantages[6] != -.2  # Penalty is normalized with peers, never fixed advantage.


@pytest.mark.parametrize('count', [1, 2, 8, 16])
def test_all_format_constant_rewards_have_exact_zero_advantage_in_task_branch(count):
    samples = [s for i in range(count) for s in samples_for(format_result(i=i), True)]
    raw, advantages = post_process_rewards(a(**{FLAG: True}), samples)
    assert advantages == [0.] * len(samples) and raw == [0.] * len(samples)
    assert sum(sum(s.loss_mask) for s in samples) == count * 5
    assert all(s.metadata['polar']['training_advantage_branch'] == 'task' for s in samples)


@pytest.mark.parametrize('value,expected', [(True, True), (False, False),
    ('true', True), ('TRUE', True), ('yes', True), ('on', True), ('1', True),
    ('false', False), ('FALSE', False), ('no', False), ('off', False), ('0', False)])
def test_configuration_resolves_boolean_values_and_strings(value, expected):
    config = resolve_polar_slime_config(config_args(value))
    assert config.format_failure_train_entire_trajectory is expected
    default = config_args()
    delattr(default, FLAG)
    assert resolve_polar_slime_config(default).format_failure_train_entire_trajectory is False


@pytest.mark.parametrize('value', [None, '', 'sometimes', [], {}, 1.5, -1, 2])
def test_configuration_rejects_invalid_boolean_values(value):
    with pytest.raises(ValueError): resolve_polar_slime_config(config_args(value))


@pytest.mark.parametrize('policy', ['disabled', POLICY, TERMINAL_TURN_POLICY])
def test_non_v3_policies_reject_true_but_accept_false(policy):
    false_args = config_args(False, polar_model_failure_policy=policy)
    assert resolve_polar_slime_config(false_args).format_failure_train_entire_trajectory is False
    with pytest.raises(ValueError):
        resolve_polar_slime_config(config_args(True, polar_model_failure_policy=policy))
    with pytest.raises(ValueError):
        session_result_to_samples(v2result('model'), 0, trajectory_index=0,
                                  model_failure_policy=policy,
                                  format_failure_train_entire_trajectory=True)
    with pytest.raises(ValueError):
        post_process_rewards(args(polar_model_failure_policy=policy, **{FLAG: True}), [])


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('transport', ['legacy', 'episode-v2'])
def test_both_transport_conversion_entrypoints_forward_scope_and_dispatch_identity(enabled, transport):
    extra = {} if transport == 'legacy' else dict(
        polar_result_transport='episode-v2', polar_callback_enabled=False,
        polar_bulk_result_url='http://localhost:1235')
    config = resolve_polar_slime_config(config_args(enabled, **extra))
    result = format_result('new')
    dispatch = SimpleNamespace(group_index=12, index=45,
                               metadata={'frontier_sampling': {'task_id': 'app:0', 'selection_sequence': 200}})
    if transport == 'legacy':
        task = TaskResult(task_id='task', status='completed', results=[result])
        actual = _convert_task_result_to_samples(config, task, [dispatch])
    else:
        actual = _convert_episode_to_samples(config, result, [dispatch], position=0)
    expected = samples_for(result, enabled)
    assert [s.loss_mask for s in actual] == [s.loss_mask for s in expected]
    assert all(sample_outcome(s)[SCOPE] == ('whole_trajectory' if enabled else 'terminal_only') for s in actual)
    assert all(s.index == 45 and s.group_index == 12 and s.status.name == 'FAILED' for s in actual)
    assert all(s.metadata['frontier_sampling'] == dispatch.metadata['frontier_sampling'] for s in actual)


@pytest.mark.parametrize('producer,consumer', [(False, True), (True, False)])
@pytest.mark.parametrize('kind', ['model', 'completed', 'system'])
def test_producer_consumer_scope_mismatch_is_rejected_before_frontier(monkeypatch, producer, consumer, kind):
    from slime_bridge import reward_post_process as rp
    calls = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *a: calls.append(a))
    samples = samples_for(v2result(kind), producer)
    with pytest.raises(OutcomeContractError):
        post_process_rewards(a(**{FLAG: consumer}), samples)
    assert calls == []


@pytest.mark.parametrize('value', [None, '', 'entire_trajectory', 'WHOLE_TRAJECTORY', True, 1])
def test_invalid_scope_enum_fails_closed_before_frontier(monkeypatch, value):
    from slime_bridge import reward_post_process as rp
    calls = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *a: calls.append(a))
    samples = samples_for(format_result(), True)
    for s in samples: s.metadata['polar']['outcome'][SCOPE] = value
    with pytest.raises(OutcomeContractError): post_process_rewards(a(**{FLAG: True}), samples)
    assert calls == []


def test_old_v3_outcome_missing_scope_is_terminal_only_not_whole(monkeypatch):
    from slime_bridge import reward_post_process as rp
    samples = samples_for(format_result(), False)
    expected = post_process_rewards(a(), copy.deepcopy(samples))
    for s in samples: s.metadata['polar']['outcome'].pop(SCOPE)
    assert post_process_rewards(a(), copy.deepcopy(samples)) == expected
    assert post_process_rewards(a(**{FLAG: False}), copy.deepcopy(samples)) == expected
    calls = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *a: calls.append(a))
    with pytest.raises(OutcomeContractError): post_process_rewards(a(**{FLAG: True}), samples)
    assert calls == []


@pytest.mark.parametrize('damage', ['missing_terminal', 'duplicate_terminal', 'duplicate_history',
                                   'invalid_trace', 'zero_terminal', 'removed_terminal', 'one_scope_changed'])
def test_whole_format_requires_unique_present_trainable_terminal_before_frontier(monkeypatch, damage):
    from slime_bridge import reward_post_process as rp
    calls = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *a: calls.append(a))
    samples = samples_for(format_result(), True) + samples_for(v2result(i=1, reward=1.), True)
    if damage == 'missing_terminal': del samples[4]
    elif damage == 'duplicate_terminal': samples.append(copy.deepcopy(samples[4]))
    elif damage == 'duplicate_history': samples.append(copy.deepcopy(samples[0]))
    elif damage == 'invalid_trace': samples[0].metadata['polar']['trace_index'] = 99
    elif damage == 'zero_terminal': samples[4].loss_mask = [0, 0, 0]
    elif damage == 'removed_terminal': samples[4].remove_sample = True
    else: samples[0].metadata['polar']['outcome'][SCOPE] = 'terminal_only'
    with pytest.raises(OutcomeContractError): post_process_rewards(a(**{FLAG: True}), samples)
    assert calls == []


def test_whole_format_terminal_cannot_be_lost_during_adapter_token_filtering():
    with pytest.raises(OutcomeContractError):
        convert(format_result('new'), format_failure_train_entire_trajectory=True, max_tokens=1)


def frontier_samples(enabled):
    samples = []
    for i in range(8):
        result = (format_result('new', i=i, reward=1.) if i < 4
                  else v2result(i=i, reward=1., budget=i >= 6))
        for s in samples_for(result, enabled):
            s.metadata['frontier_sampling'] = {'task_id': 'app:0', 'selection_sequence': 0}
            samples.append(s)
    return samples


def test_frontier_same_binary_task_math_checkpoint_schema_and_false_to_true_resume(tmp_path):
    old, new = source(tmp_path, P), source(tmp_path, P)
    old.args.polar_format_failure_train_entire_trajectory = False
    new.args.polar_format_failure_train_entire_trajectory = True
    for enabled, ds in [(False, old), (True, new)]:
        samples = frontier_samples(enabled)
        ds._selection_sequence = 1
        ds.update_from_rollout(samples, [s.reward['score'] for s in samples])
    assert old.frontier_sampler.task_stats == new.frontier_sampler.task_stats
    assert old.frontier_sampler.task_stats['app:0'] == pytest.approx(dict(ema_success_rate=.5, count=1))
    old.save(0)
    path = tmp_path / 'rollout/global_dataset_state_dict_0.pt'
    saved = torch.load(path, weights_only=False)['frontier_sampling']
    assert saved['outcome_policy'] == P
    assert FLAG not in saved and SCOPE not in saved and 'format_failure_train_entire_trajectory' not in saved
    resumed = source(tmp_path, P)
    resumed.args.polar_format_failure_train_entire_trajectory = True
    resumed.load(0)
    assert resumed.frontier_sampler.task_stats == old.frontier_sampler.task_stats
    assert resumed.frontier_sampler.sample_batch(2) == old.frontier_sampler.sample_batch(2)
    resumed.save(0)
    saved_new = torch.load(path, weights_only=False)['frontier_sampling']
    assert set(saved_new) == set(saved)


@pytest.mark.parametrize('producer,consumer', [(False, True), (True, False)])
def test_direct_frontier_consumer_checks_scope_before_sampler_state_change(producer, consumer):
    ds = source(policy=P)
    ds.args.polar_format_failure_train_entire_trajectory = consumer
    before = copy.deepcopy(ds.frontier_sampler.task_stats)
    samples = frontier_samples(producer)
    with pytest.raises(OutcomeContractError):
        ds.update_from_rollout(samples, [s.reward['score'] for s in samples])
    assert ds.frontier_sampler.task_stats == before and ds._last_updated_sequence == -1


@pytest.mark.parametrize('recipe', ['ppo', 'tis'])
@pytest.mark.parametrize('kl', [False, True])
def test_actual_production_loss_new_history_gradients_only_native_positions(loss_bodies, recipe, kl):
    _, old, _, old_adv = cohort(False)
    _, samples, _, advantages = cohort(True)
    assert advantages == old_adv
    current = run_outer(loss_bodies, samples, advantages, recipe=recipe, kl=kl)
    # A common denominator isolates the new mask support; normal production
    # denominators themselves may differ because additional tokens participate.
    previous = run_outer(loss_bodies, old, old_adv, recipe=recipe, kl=kl, denominator=current.n)
    expected = -torch.tensor(advantages)[:, None] * 1.1 * current.mask / current.n
    if kl: expected += 1e-4 * (1. - math.exp(.2)) * current.mask / current.n
    torch.testing.assert_close(current.gradient, expected, rtol=2e-6, atol=1e-8)
    changed = (current.gradient - previous.gradient).abs() > 1e-9
    added = current.mask.bool() & ~previous.mask.bool()
    assert torch.equal(changed, added)
    assert added[6].tolist() == [True, False, False]
    assert added[9].tolist() == [True, False, True]
    assert torch.count_nonzero(current.gradient[:, 1]) == 0
    assert torch.count_nonzero(current.gradient[7:9]) == 0  # native empty + discarded
    assert torch.count_nonzero(current.gradient[12]) == 0  # budget native empty
    assert torch.count_nonzero(current.gradient[61:]) == 0  # infrastructure
    assert current.n == sum(max(sum(s.loss_mask), 1) for s in samples)
    assert current.n > sum(sum(s.loss_mask) for s in samples)  # Existing empty-row floor.
    assert advantages[11:61] == old_adv[11:61]  # Budget branches never change.


@pytest.mark.parametrize('recipe', ['ppo', 'tis'])
@pytest.mark.parametrize('kl', [False, True])
def test_all_format_zero_pg_retains_only_existing_masked_kl_and_normalizer_floor(loss_bodies, recipe, kl):
    samples = [s for i in range(2) for s in samples_for(format_result(i=i), True)]
    _, advantages = post_process_rewards(a(**{FLAG: True}), samples)
    assert advantages == [0.] * 10
    actual = run_outer(loss_bodies, samples, advantages, recipe=recipe, kl=kl)
    expected = (1e-4 * (1. - math.exp(.2)) * actual.mask / actual.n
                if kl else torch.zeros_like(actual.gradient))
    torch.testing.assert_close(actual.gradient, expected, rtol=2e-6, atol=1e-10)
    assert actual.n == 14 and actual.mask.sum().item() == 10
    if not kl: assert actual.loss == 0. and torch.count_nonzero(actual.gradient) == 0
