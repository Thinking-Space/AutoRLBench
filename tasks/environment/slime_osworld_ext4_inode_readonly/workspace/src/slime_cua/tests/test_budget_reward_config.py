"""Focused CPU-only configurable-budget reward, routing and resume contracts."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_budget_split_grpo_policy import a, convert, normalized, v2result
from test_format_failure_policy import source
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.config import resolve_polar_slime_config
from slime_bridge.outcome import (BUDGET_SPLIT_POLICY as P, TERMINAL_TURN_POLICY as V2,
    OutcomeContractError, resolve_budget_stop_reward, restore_budget_reward_contract,
    sample_outcome, validate_learning_options)
from slime_bridge.reward_post_process import post_process_rewards
from slime_bridge.rollout import _convert_episode_to_samples


def test_only_budget_final_adv_changes_not_task_raw_tokens_masks_or_frontier():
    rs=[v2result(reward=1.,i=0,n=2),v2result(reward=.3,i=1,n=2),
        v2result('model',i=2,n=2),v2result(reward=0.,budget=True,i=3,n=50)]
    before=copy.deepcopy(rs)
    old=[s for r in rs for s in convert(r)]
    new=[s for r in rs for s in convert(r,budget_stop_reward=.9)]
    raw0, adv0=post_process_rewards(a(),old)
    raw1, adv1=post_process_rewards(a(polar_budget_stop_reward=.9),new)
    assert raw0==raw1 and adv0[:-1]==adv1[:-1]
    assert adv1[-1]==normalized([1.,.3,-.2,.9])[-1]
    assert adv1[-1]!=adv0[-1]
    assert [r.model_dump() for r in rs]==[r.model_dump() for r in before]
    for s,t in zip(old,new):
        assert (s.tokens,s.loss_mask,s.rollout_log_probs,s.status)==(t.tokens,t.loss_mask,t.rollout_log_probs,t.status)
        assert sample_outcome(s)['frontier_success']==sample_outcome(t)['frontier_success']
    assert sample_outcome(new[-1])['training_reward']==0.


@pytest.mark.parametrize('value',[None,True,False,'0.9',float('nan'),float('inf'),-.1,1.01])
def test_bad_reward_values_rejected(value):
    with pytest.raises(OutcomeContractError):resolve_budget_stop_reward(P,value)
    with pytest.raises(OutcomeContractError):convert(v2result(budget=True),budget_stop_reward=value)


@pytest.mark.parametrize('policy',[V2,'disabled','format_terminal_v1'])
def test_v2_and_other_policies_cannot_change_reward(policy):
    with pytest.raises(OutcomeContractError):
        session_result_to_samples(v2result(budget=True),0,trajectory_index=0,model_failure_policy=policy,budget_stop_reward=.9)


def test_legacy_v3_default_compatible_and_mismatch_rejected_before_feedback(monkeypatch):
    from slime_bridge import reward_post_process as rp
    ss=convert(v2result(budget=True))
    for s in ss:s.metadata['polar']['outcome'].pop('budget_reward_contract')
    assert post_process_rewards(a(),ss)[1]==[0.]*len(ss)
    calls=[];monkeypatch.setattr(rp,'record_frontier_outcomes',lambda *x:calls.append(x))
    with pytest.raises(OutcomeContractError,match='differs from requested'):post_process_rewards(a(polar_budget_stop_reward=.9),ss)
    assert not calls


@pytest.mark.parametrize('damage',['missing_version','null_version','bool_version','bad_version','mixed_score','bool_terminal'])
def test_new_receipt_contract_damage_fails_before_feedback(monkeypatch,damage):
    from slime_bridge import reward_post_process as rp
    ss=convert(v2result(budget=True),budget_stop_reward=.9)
    o=ss[-1].metadata['polar']['outcome']
    if damage=='missing_version':o.pop('budget_reward_contract')
    elif damage=='null_version':o['budget_reward_contract']=None
    elif damage=='bool_version':o['budget_reward_contract']=True
    elif damage=='bad_version':o['budget_reward_contract']=2
    elif damage=='mixed_score':o['budget_stop_reward']=.5
    else:o['terminal_training_reward']=True
    calls=[];monkeypatch.setattr(rp,'record_frontier_outcomes',lambda *x:calls.append(x))
    with pytest.raises(OutcomeContractError):post_process_rewards(a(polar_budget_stop_reward=.9),ss)
    assert not calls


def test_all_budget_zero_and_binary_success_group_stays_negative():
    ss=[s for i in range(8) for s in convert(v2result(budget=True,i=i),budget_stop_reward=.9)]
    assert post_process_rewards(a(polar_budget_stop_reward=.9),ss)[1]==[0.]*len(ss)
    ss=convert(v2result(budget=True,n=50),budget_stop_reward=.9)+[s for i in range(1,8) for s in convert(v2result(reward=1.,i=i,n=1),budget_stop_reward=.9)]
    adv=post_process_rewards(a(polar_budget_stop_reward=.9),ss)[1]
    assert adv[49]==pytest.approx(-2.4748737,abs=1e-4)


def test_actual_config_to_rollout_adapter_propagates_score():
    args=a(polar_rollout_url='http://unused',polar_task_template={'agent':{}},frontier_exclude_session_errors=True,polar_budget_stop_reward=.9)
    cfg=resolve_polar_slime_config(args);assert cfg.budget_stop_reward==.9
    ss=_convert_episode_to_samples(cfg,v2result(budget=True),[],position=0)
    assert sample_outcome(ss[-1])['terminal_training_reward']==.9


def test_runtime_args_must_match_launch_reward_pin(monkeypatch):
    monkeypatch.setenv('SLIME_CUA_EXPECTED_BUDGET_STOP_REWARD','0.9')
    validate_learning_options(a(polar_budget_stop_reward=.9))
    with pytest.raises(OutcomeContractError,match='launcher-approved'):validate_learning_options(a())


@pytest.mark.parametrize('spec',[None,{'from':.5,'to':.9,'checkpoint_rollout_id':198},
    {'from':.4,'to':.9,'checkpoint_rollout_id':199},{'from':.5,'to':.8,'checkpoint_rollout_id':199},
    {'from':.5,'to':.9,'checkpoint_rollout_id':True},{'from':True,'to':.9,'checkpoint_rollout_id':199},
    True,{'from':.5,'to':.9,'checkpoint_rollout_id':199,'extra':1}])
def test_legacy_reward_migration_is_exact_and_not_generic_flag(spec):
    with pytest.raises(OutcomeContractError):restore_budget_reward_contract(a(polar_budget_stop_reward=.9,polar_budget_stop_reward_migration=spec,frontier_allow_outcome_policy_migration=True),{},199)


@pytest.mark.parametrize('saved',[{'budget_stop_reward':.5},{'budget_reward_contract':1},
    {'budget_reward_contract':True,'budget_stop_reward':.5},{'budget_reward_contract':2,'budget_stop_reward':.5},
    {'budget_reward_contract':1,'budget_stop_reward':float('nan')}])
def test_partial_or_unknown_checkpoint_contract_rejected(saved):
    with pytest.raises(OutcomeContractError):restore_budget_reward_contract(a(),saved,199)


def test_actual_frontier_legacy_migration_roundtrip_and_no_recompute(tmp_path):
    ds=source(tmp_path,P);ds._selection_sequence=1;ds._last_updated_sequence=0;ds.save(0)
    file=Path(ds.args.save)/'rollout/global_dataset_state_dict_0.pt'
    saved=torch.load(file,weights_only=False);old=saved['frontier_sampling']
    for k in ['budget_reward_contract','budget_stop_reward','budget_reward_migrations']:old.pop(k)
    torch.save(saved,file)
    denied=source(tmp_path,P);denied.args.polar_budget_stop_reward=.9
    with pytest.raises(OutcomeContractError):denied.load(0)
    dst=source(tmp_path,P);dst.args.polar_budget_stop_reward=.9;dst.args.polar_budget_stop_reward_migration={'from':.5,'to':.9,'checkpoint_rollout_id':0};dst.load(0)
    assert dst.frontier_sampler.task_stats==ds.frontier_sampler.task_stats
    assert torch.equal(dst.frontier_sampler.state_dict()['generator_state'],ds.frontier_sampler.state_dict()['generator_state'])
    assert dst._budget_reward_migrations==[{'from':.5,'to':.9,'checkpoint_rollout_id':0,'legacy_checkpoint':True,'historical_ema_recomputed':False}]
    dst.save(0);saved=torch.load(file,weights_only=False)['frontier_sampling'];assert saved['budget_stop_reward']==.9 and saved['budget_reward_contract']==1
    again=source(tmp_path,P);again.args.polar_budget_stop_reward=.9;again.load(0);assert again._budget_reward_migrations==dst._budget_reward_migrations
    with pytest.raises(OutcomeContractError):source(tmp_path,P).load(0)


@pytest.mark.parametrize('requested,config_value,migration,config_migration,ok',[
    ('.9',.9,'',None,True),('.9',None,'',None,False),('.9',.5,'',None,False),
    ('',.5,'',None,True),('true',True,'',None,False),
    ('.9',.9,'{"from":0.5,"to":0.9,"checkpoint_rollout_id":199}',None,False),
    ('.9',.9,'{"from":0.5,"to":0.9,"checkpoint_rollout_id":199}',{'from':.5,'to':.9,'checkpoint_rollout_id':199},True)])
def test_exact_launcher_yaml_gate_no_gpu_or_ray(tmp_path,requested,config_value,migration,config_migration,ok):
    import yaml
    root=Path(__file__).resolve().parents[1];shell=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    marker='"${_POLAR_BUDGET_MIGRATION_REQUEST}" <<\'PY\'\n';assert shell.count(marker)==1
    code=shell.split(marker)[1].split('\nPY\n',1)[0]
    c={'polar_model_failure_policy':P}
    if config_value is not None:c['polar_budget_stop_reward']=config_value
    if config_migration is not None:c['polar_budget_stop_reward_migration']=config_migration
    p=tmp_path/'args.yaml';p.write_text(yaml.safe_dump(c))
    res=subprocess.run([sys.executable,'-c',code,str(p),requested,migration],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
    assert (res.returncode==0)==ok,(res.stdout,res.stderr)
