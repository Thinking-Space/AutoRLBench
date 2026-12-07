"""CPU numerical/routing/launch/resume checks for frozen task baseline v1."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from test_budget_split_grpo_policy import a, convert, normalized, v2result
from test_format_failure_policy import source
from slime_bridge.budget_terminal import (FROZEN, LEGACY, MODE_ARG, MIGRATION_ARG,
    EXPECTED_MODE_ENV, FRONTIER_SOURCE, configured_mode, contract, restore_contract)
from slime_bridge.outcome import BUDGET_SPLIT_POLICY as P, OutcomeContractError, sample_outcome
from slime_bridge.reward_post_process import post_process_rewards


def opts(**kw):
    return a(**({'polar_budget_stop_reward': 1., MODE_ARG: FROZEN, 'frontier_sampling_enabled':True, 'rollout_global_dataset':True, 'data_source_path':FRONTIER_SOURCE} | kw))


@pytest.fixture(autouse=True)
def no_live_frontier_feedback(monkeypatch):
    # Numeric tests use valid runtime options but no active data source.
    from slime_bridge import reward_post_process as rp
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *args: None)


def samples(results):
    return [s for r in results for s in convert(r, budget_stop_reward=1.)]


def fp32_expected(scores):
    x = torch.tensor(scores, dtype=torch.float32)
    return min(3., float(((1. - x.mean()) / (x.std(correction=1) + 1e-6)).item()))


def test_seven_success_one_budget_reuses_task_stats_without_renormalizing(monkeypatch):
    rs = [v2result(reward=1., i=i, n=1) for i in range(7)] + [v2result(budget=True, i=7, n=50)]
    ss = samples(rs); before = copy.deepcopy(ss)
    from slime_bridge import reward_post_process as rp
    feedback = []; logs = []
    monkeypatch.setattr(rp, 'record_frontier_outcomes', lambda *x: feedback.append(x[2]))
    from slime.observability import lightweight_debug
    monkeypatch.setattr(lightweight_debug, 'append_lightweight_debug', logs.append)
    raw, adv = post_process_rewards(opts(), ss)
    expected = normalized([1.] * 7 + [0.])
    assert adv[:7] == expected[:7]
    assert adv[7:-1] == [expected[-1]] * 49
    assert adv[-1] == fp32_expected([1.] * 7 + [0.])
    assert adv[-1] == pytest.approx(.3535524, abs=1e-6)
    assert feedback == [raw]
    for x, y in zip(ss, before):
        assert (x.tokens, x.loss_mask, x.rollout_log_probs, x.reward, x.status) == (y.tokens, y.loss_mask, y.rollout_log_probs, y.reward, y.status)
        assert sample_outcome(x) == sample_outcome(y)
    event = next(e for e in logs if e.get('record_type') == 'outcome_advantages')
    row = next(e for e in event['episodes'] if e['kind'] == 'budget_failure')
    assert event['advantage_mode'] == FROZEN
    assert row['terminal_baseline_mean'] == .875
    assert row['terminal_baseline_sample_std'] == torch.tensor([1.] * 7 + [0.]).std().item()
    assert row['terminal_advantage_capped'] is False
    assert row['budget_terminal_advantage_contract'] == contract(FROZEN)


@pytest.mark.parametrize('peer', [0.1, 0.00001, -0.2])
def test_actual_small_std_cases_upper_cap3_not_sigma_floor(peer):
    rs = [v2result(budget=True, i=0, n=50)]
    rs += [v2result(reward=0., i=i, n=1) for i in range(1, 7)]
    rs += [v2result('model' if peer < 0 else 'completed', reward=max(peer, 0), i=7, n=1)]
    ss = samples(rs); _, adv = post_process_rewards(opts(), ss)
    assert adv[49] == 3.
    task = normalized([0.] * 7 + [peer])
    assert adv[:49] == [task[0]] * 49
    assert adv[50:] == task[1:]


@pytest.mark.parametrize('count', [2, 8, 16])
def test_all_zero_task_group_budget_finals_positive_but_histories_zero(count):
    ss = samples([v2result(budget=True, i=i, n=3) for i in range(count)])
    _, adv = post_process_rewards(opts(), ss)
    assert adv == [0., 0., 1.] * count


def test_zero_group_only_budget_terminal_gets_auxiliary_feedback():
    ss = samples([v2result(budget=True, i=0), v2result(reward=0., i=1)])
    assert post_process_rewards(opts(), ss)[1] == [0., 0., 1., 0., 0., 0.]


@pytest.mark.parametrize('excluded_kind', [None, 'system', 'unknown'])
def test_less_than_two_valid_episodes_does_not_get_auxiliary(excluded_kind):
    rs = [v2result(budget=True, i=0)]
    if excluded_kind: rs += [v2result(excluded_kind, reward=1., i=1)]
    ss = samples(rs)
    assert post_process_rewards(opts(), ss)[1] == [0.] * len(ss)


def test_multiple_budget_episodes_do_not_raise_each_others_baseline():
    rs = [v2result(budget=True, i=i, n=3) for i in range(2)] + [v2result(reward=1., i=2, n=1)]
    ss = samples(rs); _, adv = post_process_rewards(opts(), ss)
    task = normalized([0., 0., 1.]); terminal = fp32_expected([0., 0., 1.])
    assert adv == [task[0], task[0], terminal, task[1], task[1], terminal, task[2]]
    order = [6, 2, 5, 0, 1, 4, 3]
    assert post_process_rewards(opts(), [ss[i] for i in order])[1] == [adv[i] for i in order]


def test_nonbudget_and_format_and_infra_exactly_same_as_legacy():
    rs = [v2result(reward=.5, i=0), v2result('model', i=1), v2result('system', reward=1., i=2), v2result(budget=True, i=3)]
    old = samples(rs); new = copy.deepcopy(old)
    raw0, a0 = post_process_rewards(opts(**{MODE_ARG: LEGACY}), old)
    raw1, a1 = post_process_rewards(opts(), new)
    assert raw0 == raw1 and a0[:-1] == a1[:-1]
    assert a1[-1] == fp32_expected([.5, -.2, 0.])


@pytest.mark.parametrize('damage', ['early', 'nonfailure', 'unexecuted'])
def test_only_verified_budget_terminal_receives_new_advantage(damage):
    r = v2result(budget=True, i=0)
    trace = r.trajectory.traces[-1]
    if damage == 'early':
        trace.metadata.update(format_step_index=19, runtime_reached_step=20)
    elif damage == 'nonfailure':
        trace.metadata['terminal_failure_declared'] = False
        trace.metadata['terminal_failure_single_valid'] = False
        trace.metadata['terminal_fail_executed'] = False
        # Structured declaration fallback is authoritative when no response text exists.
    else: trace.metadata['terminal_fail_executed'] = False
    ss = samples([r, v2result(reward=1., i=1)])
    assert all(sample_outcome(s)['kind'] != 'budget_failure' for s in ss)
    assert post_process_rewards(opts(), ss)[1] == post_process_rewards(opts(**{MODE_ARG: LEGACY}), copy.deepcopy(ss))[1]


@pytest.mark.parametrize('mode,reward', [(None,1), (True,1), ('typo',1), ('frozen_task_baseline_v2',1), (FROZEN,.9), (FROZEN,True)])
def test_invalid_explicit_modes_rejected(mode,reward):
    with pytest.raises(OutcomeContractError): configured_mode(opts(**{MODE_ARG:mode, 'polar_budget_stop_reward':reward}))


def test_runtime_mode_pin_and_upper_reward_bound_fail_before_feedback(monkeypatch):
    from slime_bridge import reward_post_process as rp
    calls=[]; monkeypatch.setattr(rp,'record_frontier_outcomes',lambda *a:calls.append(a))
    monkeypatch.setenv(EXPECTED_MODE_ENV,LEGACY)
    with pytest.raises(OutcomeContractError): post_process_rewards(opts(),samples([v2result(budget=True)]))
    monkeypatch.delenv(EXPECTED_MODE_ENV)
    with pytest.raises(OutcomeContractError,match='task reward must be finite'):
        post_process_rewards(opts(),samples([v2result(budget=True),v2result(reward=1.1,i=1)]))
    assert calls == []


def test_modes_and_numerical_contract_require_explicit_checkpoint_migration():
    with pytest.raises(OutcomeContractError,match='checkpoint-specific'):
        restore_contract(opts(),{},439)
    spec={'from':LEGACY,'to':FROZEN,'checkpoint_rollout_id':439}
    history=restore_contract(opts(**{MIGRATION_ARG:spec}),{},439)
    assert history==[{**spec,'legacy_checkpoint':True,'historical_ema_recomputed':False}]
    saved={'budget_terminal_advantage_contract':contract(FROZEN),'budget_terminal_advantage_migrations':history}
    assert restore_contract(opts(),saved,440)==history
    with pytest.raises(OutcomeContractError):restore_contract(opts(**{MODE_ARG:LEGACY}),saved,440)
    for key,value in [('advantage_cap',4.),('advantage_cap',2.),('epsilon',1e-5),('version',True)]:
        bad=copy.deepcopy(saved);bad['budget_terminal_advantage_contract'][key]=value
        with pytest.raises(OutcomeContractError):restore_contract(opts(),bad,440)
    with pytest.raises(OutcomeContractError):restore_contract(opts(**{MIGRATION_ARG:spec}),{},438)


def test_frontier_real_cpu_checkpoint_migration_does_not_recompute_rng_ema(tmp_path):
    ds=source(tmp_path,P);ds.args.polar_budget_stop_reward=.9
    ds._selection_sequence=1;ds._last_updated_sequence=0;ds.save(0)
    dst=source(tmp_path,P);dst.args.polar_budget_stop_reward=1.
    setattr(dst.args,MODE_ARG,FROZEN)
    dst.args.frontier_sampling_enabled=True;dst.args.data_source_path=FRONTIER_SOURCE
    setattr(dst.args,'polar_budget_stop_reward_migration',{'from':.9,'to':1.,'checkpoint_rollout_id':0})
    with pytest.raises(OutcomeContractError):dst.load(0)
    setattr(dst.args,MIGRATION_ARG,{'from':LEGACY,'to':FROZEN,'checkpoint_rollout_id':0})
    dst.load(0)
    assert dst.frontier_sampler.task_stats==ds.frontier_sampler.task_stats
    assert torch.equal(dst.frontier_sampler.state_dict()['generator_state'],ds.frontier_sampler.state_dict()['generator_state'])
    dst.save(0)
    saved=torch.load(Path(dst.args.save)/'rollout/global_dataset_state_dict_0.pt',weights_only=False)['frontier_sampling']
    assert saved['budget_terminal_advantage_contract']==contract(FROZEN)
    again=source(tmp_path,P);again.args.polar_budget_stop_reward=1.;setattr(again.args,MODE_ARG,FROZEN);again.args.frontier_sampling_enabled=True;again.args.data_source_path=FRONTIER_SOURCE;again.load(0)
    assert again._budget_terminal_advantage_migrations==dst._budget_terminal_advantage_migrations


def test_submit_guard_checks_mode_pin_and_actual_yaml_sha(tmp_path):
    from slime_bridge.launch_scope_guard import approve_config
    cfg={'polar_model_failure_policy':P,'polar_budget_stop_reward':1.,MODE_ARG:FROZEN,'frontier_sampling_enabled':True}
    p=tmp_path/'c.yaml';p.write_text(yaml.safe_dump(cfg));approved=approve_config(p)
    runtime={'env_vars':{'SLIME_CUA_EXPECTED_FORMAT_FAILURE_TRAINING_SCOPE':'terminal_only'}}
    kw=dict(expected_scope='terminal_only',expected_sha256=approved['config_sha256'],trainer_args=['--custom-config-path',str(p),'--data-source-path',FRONTIER_SOURCE])
    with pytest.raises(OutcomeContractError):approve_config(p,runtime_env_json=json.dumps(runtime),**kw)
    runtime['env_vars'][EXPECTED_MODE_ENV]=FROZEN
    assert approve_config(p,runtime_env_json=json.dumps(runtime),**kw)['budget_terminal_advantage_contract']==contract(FROZEN)
    cfg[MODE_ARG]=LEGACY;p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(OutcomeContractError):approve_config(p,runtime_env_json=json.dumps(runtime),**kw)


@pytest.mark.parametrize('requested,actual,reward,ok',[(FROZEN,FROZEN,1.,True),(FROZEN,None,1.,False),(FROZEN,FROZEN,.9,False),('',None,.9,True)])
def test_actual_shell_render_approval_detects_dropped_mode(tmp_path,requested,actual,reward,ok):
    root=Path(__file__).resolve().parents[1];shell=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    code=shell.split('"${_POLAR_BUDGET_MIGRATION_REQUEST}" <<\'PY\'\n')[1].split('\nPY\n',1)[0]
    cfg={'polar_model_failure_policy':P,'polar_budget_stop_reward':reward,'frontier_sampling_enabled':True}
    if actual is not None:cfg[MODE_ARG]=actual
    p=tmp_path/'args.yaml';p.write_text(yaml.safe_dump(cfg))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','SLIME_CUA_REQUESTED_BUDGET_MODE':requested,'SLIME_CUA_REQUESTED_BUDGET_MODE_MIGRATION':''}
    r=subprocess.run([sys.executable,'-c',code,str(p),'',''],env=env,text=True,capture_output=True)
    assert (r.returncode==0)==ok,(r.stdout,r.stderr)


@pytest.mark.parametrize('mode,reward',[(LEGACY,.9),(FROZEN,1.)])
def test_real_scalecua_template_render_includes_new_variables(tmp_path,mode,reward):
    """Exercise actual TEMPLATE_VARS + renderer, not a hand-rendered approval input."""
    import re
    root=Path(__file__).resolve().parents[1]
    shell=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    start=shell.index("TEMPLATE_VARS='")
    end=shell.index('\nPY\n',start)+4
    block=shell[start:end]
    template=root/'configs/polar/osworld_scalecua_mage_hybrid_slime_grpo.yaml'
    all_names=set(re.findall(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}',block+template.read_text()))
    env={**os.environ,**{name:'0' for name in all_names},'CUDA_VISIBLE_DEVICES':'',
         'PYTHON_BIN':sys.executable,'CUSTOM_CONFIG_TEMPLATE':str(template),
         'CUSTOM_CONFIG_PATH':str(tmp_path/'rendered.yaml'),
         'POLAR_MODEL_FAILURE_POLICY':P,'POLAR_BUDGET_STOP_REWARD':str(reward),'FRONTIER_SAMPLING_ENABLED':'true',
         'POLAR_BUDGET_STOP_REWARD_MIGRATION':'null',
         'POLAR_BUDGET_TERMINAL_ADVANTAGE_MODE':mode,
         'POLAR_BUDGET_TERMINAL_ADVANTAGE_MIGRATION':'null'}
    r=subprocess.run(['bash','-e','-c',block],env=env,text=True,capture_output=True)
    assert r.returncode==0,(r.stdout,r.stderr)
    cfg=yaml.safe_load((tmp_path/'rendered.yaml').read_text())
    assert cfg[MODE_ARG]==mode and cfg[MIGRATION_ARG] is None
    assert configured_mode(SimpleNamespace(**cfg))==mode


@pytest.mark.parametrize('field,value',[('frontier_sampling_enabled',False),('rollout_global_dataset',False),('data_source_path','slime_bridge.data_source.CeilEpochRolloutDataSourceWithBuffer')])
def test_new_mode_requires_full_checkpointed_frontier_runtime(field,value):
    from slime_bridge.outcome import validate_learning_options
    with pytest.raises(OutcomeContractError):validate_learning_options(opts(**{field:value}))


@pytest.mark.parametrize('global_dataset',[True,False])
def test_ceil_cannot_silently_drop_saved_frontier_contract(tmp_path,global_dataset):
    from slime_bridge.data_source import CeilEpochRolloutDataSourceWithBuffer as Ceil
    p=tmp_path/'rollout/global_dataset_state_dict_439.pt';p.parent.mkdir()
    torch.save({'frontier_sampling':{'budget_terminal_advantage_contract':contract(FROZEN)}},p)
    ds=Ceil.__new__(Ceil);ds.args=opts(**{MODE_ARG:LEGACY,'frontier_sampling_enabled':False,'rollout_global_dataset':global_dataset,'load':str(tmp_path)})
    with pytest.raises(ValueError,match='Frontier checkpoint'):ds.load(439)
    with pytest.raises(ValueError):Ceil(opts())


@pytest.mark.parametrize('field,value',[('rollout_global_dataset',False),('frontier_sampling_enabled',False)])
def test_new_frontier_save_load_cannot_skip_contract_by_disabling_flags(tmp_path,field,value):
    ds=source(tmp_path,P);ds.args=opts(save=str(tmp_path),load=str(tmp_path),**{field:value})
    with pytest.raises(OutcomeContractError):ds.save(0)
    with pytest.raises(OutcomeContractError):ds.load(0)


@pytest.mark.parametrize('extra,override',[
    (['--disable-rollout-global-dataset'],{}),
    ([],{'rollout_global_dataset':False}),
    ([],{'data_source_path':'slime.rollout.data_source.RolloutDataSourceWithBuffer'}),
    (['--data-source-path',FRONTIER_SOURCE],{}),
])
def test_exact_submit_args_and_yaml_cannot_bypass_frontier_restore(tmp_path,extra,override):
    from slime_bridge.launch_scope_guard import approve_config
    cfg={'polar_model_failure_policy':P,'polar_budget_stop_reward':1.,MODE_ARG:FROZEN,'frontier_sampling_enabled':True,**override}
    p=tmp_path/'c.yaml';p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(OutcomeContractError):approve_config(p,trainer_args=['--custom-config-path',str(p),'--data-source-path',FRONTIER_SOURCE,*extra])


from test_budget_split_grpo_loss import loss_bodies, run_outer


@pytest.mark.parametrize('cap_case',[False,True])
@pytest.mark.parametrize('kl',[False,True])
def test_real_loss_cpu_bodies_change_only_budget_terminal_gradient(loss_bodies,cap_case,kl):
    # Actual unchanged Slime loss bodies; CPU logprob leaves replace the model.
    # This is not a native model backward or historical-gradient reconstruction.
    peer=v2result('model',i=0,n=2) if cap_case else v2result(reward=1.,i=0,n=2)
    ss=samples([peer,v2result(budget=True,i=1,n=3)])
    _,old=post_process_rewards(opts(**{MODE_ARG:LEGACY}),copy.deepcopy(ss))
    _,new=post_process_rewards(opts(),ss)
    prior=run_outer(loss_bodies,ss,old,recipe='tis',kl=kl)
    after=run_outer(loss_bodies,ss,new,recipe='tis',kl=kl)
    assert torch.equal(prior.gradient[:-1],after.gradient[:-1])
    assert after.gradient[-1,1].item()==0  # Original native mask hole remains.
    assert after.gradient[-1,0].item()<0 and after.gradient[-1,2].item()<0
    assert torch.isfinite(after.gradient).all()
    if cap_case:assert new[-1]==3.


def test_upper_cap3_retains_values_between_two_and_three():
    scores=[0.,0.,.5,0.,.5,.5,.5,0.]
    rs=[v2result(budget=True,i=0,n=3)] + [v2result(reward=r,i=i,n=1) for i,r in enumerate(scores[1:],1)]
    _,adv=post_process_rewards(opts(),samples(rs))
    assert adv[2]==fp32_expected(scores) and 2.<adv[2]<3.
    assert contract(FROZEN)['advantage_cap']==3.
