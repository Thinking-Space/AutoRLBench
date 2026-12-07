"""CPU-only actual runtime/evaluator/gateway/adapter/GRPO + Frontier contracts."""
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from test_budget_split_grpo_policy import convert, normalized, v2result
from test_frozen_budget_terminal_advantage import opts
from test_format_failure_policy import source
from test_osworld_runtime_defaults import run_loop, GOOD, BAD
from test_success_termination_eval_gate import SUCCESS, FAIL, BASH
from test_terminal_turn_budget_policy import run_runtime
from polar.gateway.node import GatewayNodeManager
from polar.trajectory.models import EvaluatorSpec
from slime_cua.polar.osworld_evaluator import OSWorldEvaluator
from slime_cua.polar.task_payload import build_polar_task_payload
from slime_bridge.evaluation_gate import COEFFICIENT, OPTION, reward_coefficient
from slime_bridge.reward_options import (
    MIRROR, MIGRATION, KEY, HISTORY, STRATEGY, contract, configured_options, restore_contract,
)
from slime_bridge.outcome import OutcomeContractError, outcome_metrics, sample_outcome
from slime_bridge.reward_post_process import post_process_rewards, _frozen_zero_advantages


def config(coefficient=.5, gate=False, mirror=False):
    return opts(**{MIRROR:mirror, 'polar_task_template':{'evaluator':{
        'strategy':STRATEGY, 'refresh_runtime':False,
        'config':{COEFFICIENT:coefficient, OPTION:gate}}}})


@pytest.fixture(autouse=True)
def no_live_feedback(monkeypatch):
    monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes', lambda *a:None)


def evaluate(rt, r, coefficient=.5, gate=False):
    ev=asyncio.run(OSWorldEvaluator(wait_seconds=0,
        require_success_termination_for_eval=gate,
        non_success_termination_reward_coefficient=coefficient).evaluate(r.trajectory,runtime=rt))
    r.trajectory=GatewayNodeManager._merge_eval_result(r.trajectory,ev,EvaluatorSpec(strategy=STRATEGY))
    return r,ev


def episode(tmp_path, monkeypatch, *, i=0, step=50, success=False, budget=False,
            kind='completed', raw=1., coefficient=.5, gate=False):
    final=(SUCCESS,['DONE']) if success else (FAIL,['FAIL']) if budget else (BAD,[]) if kind=='model' else (GOOD,BASH)
    predictions=[(GOOD,BASH)]*(step-1)+[final]
    seen,rt,summary=run_loop(tmp_path,monkeypatch,predictions,
        kwargs={'max_steps':step,'format_error_retries':0})
    # Each completion receives exactly the producer's actual merged metadata.
    r=v2result(kind,reward=raw,i=i,n=len(seen.metadata))
    r.trajectory.metadata['end_reason']=summary['end_reason'] if kind in {'completed','model'} else 'exception'
    for t,meta in zip(r.trajectory.traces,seen.metadata,strict=True):t.metadata.update(meta)
    seen.eval_calls=0
    def judge():seen.eval_calls+=1;return raw
    rt.env_obj.evaluate=judge
    r,ev=evaluate(rt,r,coefficient,gate)
    return r,ev,seen


@pytest.mark.parametrize('step',[1,49,50])
@pytest.mark.parametrize('success',[False,True])
@pytest.mark.parametrize('coefficient',[0.,.5,1.])
def test_real_evaluator_discount_is_not_step50_only(tmp_path,monkeypatch,step,success,coefficient):
    r,ev,seen=episode(tmp_path,monkeypatch,step=step,success=success,raw=.8,coefficient=coefficient)
    expected=.8 if success else .8*coefficient
    assert seen.eval_calls==1 and ev.outcome_reward==expected
    assert ev.metadata['pre_discount_evaluator_score']==.8
    assert ev.metadata['non_success_discount_applied'] is (not success)
    assert [t.reward for t in r.trajectory.traces]==[expected]*step
    o=sample_outcome(convert(r,budget_stop_reward=1.)[-1])
    assert o['task_reward']==o['training_reward']==expected
    assert o['frontier_success']==float(expected>.8)


@pytest.mark.parametrize('success',[False,True])
def test_gate_precedence_and_default_half(tmp_path,monkeypatch,success):
    r,ev,seen=episode(tmp_path,monkeypatch,step=1,success=success,gate=True,coefficient=0)
    assert ev.outcome_reward==int(success) and seen.eval_calls==int(success)
    assert ev.metadata['non_success_discount_applied'] is False
    assert ev.metadata['pre_discount_evaluator_score']==(1. if success else None)
    r,ev,seen=episode(tmp_path,monkeypatch,step=1,success=False)
    assert ev.outcome_reward==.5
    assert OSWorldEvaluator().non_success_termination_reward_coefficient==.5
    assert build_polar_task_payload(task_config={'id':'t','instruction':'x'})['evaluator']['config'][COEFFICIENT]==.5


@pytest.mark.parametrize('value',[True,False,None,'0.5','bad',-.01,1.01,float('nan'),float('inf'),[],{}])
def test_coefficient_strict_type_and_range(value):
    with pytest.raises(ValueError):reward_coefficient(value)
    with pytest.raises(ValueError):OSWorldEvaluator(non_success_termination_reward_coefficient=value)
    with pytest.raises(ValueError):build_polar_task_payload(task_config={'id':'t','instruction':'x'},non_success_termination_reward_coefficient=value)


@pytest.mark.parametrize('value',[None,'',2,-1,.5,[],{},'maybe'])
def test_mirror_boolean_fails_closed(value):
    with pytest.raises(ValueError):configured_options(vars(config(mirror=value)))


def test_mirror_requires_frozen_recipe_without_changing_failure_score():
    for kw in [{'polar_budget_terminal_advantage_mode':'two_group_baselines'},
               {'polar_budget_stop_reward':.5},{'polar_model_failure_policy':'format_terminal_v1'},
               {'frontier_sampling_enabled':False}]:
        args=config(mirror=True);vars(args).update(kw)
        with pytest.raises(ValueError):post_process_rewards(args,[])


@pytest.mark.parametrize('coefficient',[.5,1.])
@pytest.mark.parametrize('mirror',[False,True])
def test_real_runtime_mixed_group_frozen_stats_and_frontier(tmp_path,monkeypatch,coefficient,mirror):
    specs=[dict(step=49,success=True),dict(success=True),dict(),dict(budget=True,raw=0),
           dict(step=30,success=True,raw=.5),dict(kind='model'),dict(kind='system'),dict(raw=0)]
    results=[episode(tmp_path,monkeypatch,i=i,coefficient=coefficient,**spec)[0] for i,spec in enumerate(specs)]
    ss=[s for r in results for s in convert(r,budget_stop_reward=1.)]
    # Preserve native holes and a discarded history turn; never revive it.
    ss[3].loss_mask=[0,0,0]
    before=copy.deepcopy(ss)
    scores=[1.,1.,coefficient,0.,.5,-.2,0.]
    task=normalized(scores);x=torch.tensor(scores);zero=max(-3.,min(0.,float((-x.mean()/(x.std()+1e-6)).item())))
    bonus=min(3.,float(((1-x.mean())/(x.std()+1e-6)).item()))
    observed=[]
    monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda a,s,r:observed.append(r))
    raw,adv=post_process_rewards(config(coefficient,mirror=mirror),ss)
    cursor=0
    for i,r in enumerate(results):
        n=len(r.trajectory.traces);part=adv[cursor:cursor+n];cursor+=n
        index=i if i<6 else i-1
        ordinary=task[index] if i!=6 else 0.
        assert part[:-1]==[ordinary]*(n-1)
        final=bonus if i==3 else zero if mirror and i in {1,2,7} else ordinary
        assert part[-1]==pytest.approx(final,abs=1e-6)
    for a,b in zip(ss,before,strict=True):
        assert (a.tokens,a.loss_mask,a.rollout_log_probs,a.reward)==(b.tokens,b.loss_mask,b.rollout_log_probs,b.reward)
    assert observed==[raw]
    assert [sample_outcome(convert(r,budget_stop_reward=1.)[0])['frontier_success'] for r in results]==[1.,1.,float(coefficient>.8),0.,0.,0.,None,0.]
    m=outcome_metrics(ss)
    assert m['polar/evaluation/pre_discount_evaluator_score_mean']==pytest.approx(.6875)
    assert m['polar/outcome/frontier_excluded_count']==1


@pytest.mark.parametrize('success,raw,expected',[(True,1,-1),(False,1,-1),(False,0,0)])
def test_all8_constant_histories_zero_actual_finals_only(tmp_path,monkeypatch,success,raw,expected):
    rs=[episode(tmp_path,monkeypatch,i=i,success=success,raw=raw)[0] for i in range(8)]
    ss=[s for r in rs for s in convert(r,budget_stop_reward=1.)]
    _,adv=post_process_rewards(opts(**{MIRROR:True}),ss)
    for i in range(8):assert adv[i*50:(i+1)*50]==[0.]*49+[expected]


def attested(r):
    for t in r.trajectory.traces:t.metadata.update(final_response_contract=1,runtime_response_executed=True)
    return r


@pytest.mark.parametrize('others,expected', [([0.]*7,0.), ([-.2]*7,0.),([.5]*7,-3.),([],0.)])
def test_edge_groups_negative_mean_clip_and_insufficient(others,expected):
    target=attested(v2result(reward=.50001 if expected==-3 else 0.,n=50))
    rs=[target]+[attested(v2result('model' if r<0 else 'completed',reward=max(0,r),i=i+1,n=1)) for i,r in enumerate(others)]
    ss=[s for r in rs for s in convert(r,budget_stop_reward=1.)]
    _,adv=post_process_rewards(opts(**{MIRROR:True}),ss)
    assert adv[49]==expected
    # Independent negative constant helper edge (no completed negative-score target possible).
    values,_=_frozen_zero_advantages({(0,0):49},{0:(8,torch.tensor(-.2),torch.tensor(0.),True)})
    assert values[(0,0)]==0


def test_allzero_budget_positive_one_unchanged_with_mirror():
    rs=[attested(v2result(budget=i%2==0,i=i,n=50)) for i in range(8)]
    ss=[s for r in rs for s in convert(r,budget_stop_reward=1.)]
    _,adv=post_process_rewards(opts(**{MIRROR:True}),ss)
    assert [adv[i*50+49] for i in range(8)]==[1.,0.]*4
    assert all(adv[i*50:i*50+49]==[0.]*49 for i in range(8))


def test_all8_uniform_scaling_nearly_cancels_only_epsilon_difference():
    scores=[0.,.1,.2,.3,.4,.6,.8,1.]
    full=[s for i,r in enumerate(scores) for s in convert(attested(v2result(reward=r,i=i)),budget_stop_reward=1.)]
    half=[s for i,r in enumerate(scores) for s in convert(attested(v2result(reward=r*.5,i=i)),budget_stop_reward=1.)]
    old=post_process_rewards(opts(),full)[1]
    scaled=post_process_rewards(opts(),half)[1]
    assert scaled==pytest.approx(old,abs=5e-6)
    assert scaled!=old  # epsilon was not silently rescaled or removed.


def test_default_compatibility_and_final_routing_shuffled():
    rs=[attested(v2result(reward=1,i=0,n=50)),attested(v2result(budget=True,i=1,n=50))]
    ss=[s for r in rs for s in convert(r,budget_stop_reward=1.)]
    assert post_process_rewards(config(1,mirror=False),copy.deepcopy(ss))==post_process_rewards(opts(),copy.deepcopy(ss))
    expected=post_process_rewards(opts(**{MIRROR:True}),copy.deepcopy(ss))[1]
    reverse=list(reversed(ss)); assert post_process_rewards(opts(**{MIRROR:True}),reverse)[1]==list(reversed(expected))


@pytest.mark.parametrize('damage',['missing_target','duplicate_target','fully_masked','removed','old_producer'])
def test_mirror_target_provenance_failclosed_before_feedback(monkeypatch,damage):
    r=attested(v2result(reward=1,n=50))
    if damage=='old_producer':r.trajectory.traces[-1].metadata.pop('final_response_contract')
    ss=convert(r,budget_stop_reward=1.)
    if damage=='missing_target':ss.pop()
    if damage=='duplicate_target':ss.append(copy.deepcopy(ss[-1]))
    if damage=='fully_masked':ss[-1].loss_mask=[0,0,0]
    if damage=='removed':ss[-1].remove_sample=True
    feedback=[];monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda *a:feedback.append(a))
    with pytest.raises(OutcomeContractError):post_process_rewards(opts(**{MIRROR:True}),ss)
    assert not feedback


def test_reached50_without_response_does_not_target_previous_trace(tmp_path,monkeypatch):
    normal=FAIL.replace('"terminate","status":"failure"','"screenshot"')
    seen,summary=run_runtime(tmp_path,monkeypatch,[(normal,['import time'])]*50,observation_fail_at50=True)
    assert seen.predictions==49 and seen.metadata[48]['runtime_reached_step']==50
    r=v2result('system',n=49);r.trajectory.metadata['end_reason']='observation_error'
    for t,meta in zip(r.trajectory.traces,seen.metadata.values(),strict=True):t.metadata.update(meta)
    ss=convert(r,budget_stop_reward=1.)
    assert sample_outcome(ss[-1])['step50_final_trace_index'] is None
    assert post_process_rewards(opts(**{MIRROR:True}),ss)[1]==[0.]*49


@pytest.mark.parametrize('field,value',[('terminal_response_received',False),('runtime_response_executed',False),
    ('format_step_index',48),('format_error_discarded',True),('format_error_exhausted',True),('format_accepted_action_count',0)])
def test_not_an_actual_accepted_executed_final_does_not_select_zero(field,value):
    r=attested(v2result(reward=1,n=50));r.trajectory.traces[-1].metadata[field]=value
    ss=convert(r,budget_stop_reward=1.)
    assert sample_outcome(ss[-1])['step50_final_trace_index'] is None
    assert all(s.metadata['polar'].get('training_advantage_branch')!='step50_terminal_zero' for s in ss)


@pytest.mark.parametrize('damage',['pre_score','coefficient','applied','orphan','version'])
def test_discount_receipt_tampering_fails_before_adapter(tmp_path,monkeypatch,damage):
    r,_,_=episode(tmp_path,monkeypatch,step=1)
    e=r.trajectory.metadata['evaluation']
    if damage=='pre_score':e['pre_discount_evaluator_score']=.1
    if damage=='coefficient':e[COEFFICIENT]=True
    if damage=='applied':e['non_success_discount_applied']=False
    if damage=='orphan':
        for key in ('evaluation_gate_contract',OPTION,'evaluation_skipped','evaluator_invoked'):e.pop(key)
    if damage=='version':e['termination_discount_contract']=True
    with pytest.raises(OutcomeContractError):convert(r,budget_stop_reward=1.)


@pytest.mark.parametrize('field,requested,actual,ok',[(COEFFICIENT,'0.2',.5,False),(COEFFICIENT,'0.5',.5,True),
    (COEFFICIENT,'true',.5,False),(MIRROR,'true',False,False),(MIRROR,'false',False,True),
    (MIRROR,'',True,True),(MIRROR,'maybe',False,False)])
def test_actual_launcher_embedded_preflight_no_lost_env(tmp_path,field,requested,actual,ok):
    root=Path(__file__).resolve().parents[1]
    shell=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    code=shell.split('"${_POLAR_REWARD_OPTIONS_MIGRATION_REQUEST}" <<\'PY\'\n')[1].split('\nPY\n',1)[0]
    args=config(coefficient=actual if field==COEFFICIENT else .5,mirror=actual if field==MIRROR else False)
    path=tmp_path/'c.yaml';path.write_text(yaml.safe_dump(vars(args)))
    p=subprocess.run([sys.executable,'-c',code,str(path),requested if field==COEFFICIENT else '',requested if field==MIRROR else '',''],capture_output=True,text=True,env=os.environ)
    assert (p.returncode==0)==ok,(p.stdout,p.stderr)


@pytest.mark.parametrize('historical_gate',[False,True])
def test_legacy_gate_unknown_requires_checkpoint_specific_operator_attestation(historical_gate):
    args=config(1,gate=historical_gate)
    with pytest.raises(OutcomeContractError,match='unknown evaluator gate'):restore_contract(args,{},510)
    old=contract(args);new=contract(config(.5,gate=historical_gate,mirror=True))
    spec={'from':old,'to':new,'checkpoint_rollout_id':510}
    current=config(.5,gate=historical_gate,mirror=True);setattr(current,MIGRATION,spec)
    history=restore_contract(current,{},510)
    assert history==[{**spec,'legacy_checkpoint':True,'historical_ema_recomputed':False}]
    with pytest.raises(OutcomeContractError):restore_contract(current,{},509)
    setattr(args,MIGRATION,{'from':old,'to':old,'checkpoint_rollout_id':510})
    assert restore_contract(args,{},510)[0]['from'][OPTION] is historical_gate
    saved={KEY:new,HISTORY:history}
    assert restore_contract(config(.5,gate=historical_gate,mirror=True),saved,511)==history
    with pytest.raises(OutcomeContractError):restore_contract(config(1,gate=historical_gate),saved,511)


def test_frontier_checkpoint_full_state_preserved(tmp_path):
    old=source(tmp_path,'budget_split_grpo_v3');vars(old.args).update(vars(config(1)))
    old._selection_sequence=1;old._last_updated_sequence=0;old.save(0)
    before=copy.deepcopy(old.frontier_sampler.state_dict())
    new=source(tmp_path,'budget_split_grpo_v3');vars(new.args).update(vars(config(.5,mirror=True)))
    with pytest.raises(OutcomeContractError):new.load(0)
    spec={'from':contract(old.args),'to':contract(new.args),'checkpoint_rollout_id':0}
    setattr(new.args,MIGRATION,spec);new.load(0);new.save(0)
    after=new.frontier_sampler.state_dict()
    assert torch.equal(before.pop('generator_state'),after.pop('generator_state')) and before==after
    saved=torch.load(Path(new.args.save)/'rollout/global_dataset_state_dict_0.pt',weights_only=False)['frontier_sampling']
    assert saved[KEY]==contract(new.args) and saved[HISTORY][0]['historical_ema_recomputed'] is False
    same=source(tmp_path,'budget_split_grpo_v3');vars(same.args).update(vars(config(.5,mirror=True)));same.load(0)
    assert same.frontier_sampler.task_stats==old.frontier_sampler.task_stats


def test_frontier_actual_ema_uses_discounted_score_and_not_mirror(tmp_path,monkeypatch):
    rs=[episode(tmp_path,monkeypatch,i=i,success=i==0)[0] for i in range(8)]
    ss=[s for r in rs for s in convert(r,budget_stop_reward=1.)]
    ds=source();vars(ds.args).update(vars(config(mirror=True)))
    for s in ss:s.metadata['frontier_sampling']={'task_id':'app:0','selection_sequence':0}
    monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda a,s,r:ds.update_from_rollout(s,r))
    raw,_=post_process_rewards(config(mirror=True),ss)
    assert ds.frontier_sampler.task_stats['app:0']==pytest.approx({'ema_success_rate':.8*.5+.2*(1/8),'count':1})
    ds.update_from_rollout(ss,raw)
    assert ds.frontier_sampler.task_stats['app:0']['count']==1


def test_repeated_evaluation_does_not_compound_raw_cache(tmp_path,monkeypatch):
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)])
    calls=[];rt.env_obj.evaluate=lambda:calls.append(1) or 1.
    for _ in range(3):
        _,ev=evaluate(rt,v2result(n=1))
        assert ev.outcome_reward==.5 and ev.metadata['pre_discount_evaluator_score']==1.
    assert calls==[1] and rt.last_score==1.


@pytest.mark.parametrize('text,actions',[(SUCCESS.replace('"success"','"unknown"'),['DONE']),
    (SUCCESS.replace('"success"','"unknown"')+'\n'+SUCCESS[SUCCESS.index('<tool_call>'):],['DONE','DONE']),
    (SUCCESS.replace('</think>',''),['DONE']), (FAIL,['FAIL'])])
def test_discount_uses_legitimate_actual_success_not_later_or_rejected_text(tmp_path,monkeypatch,text,actions):
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(text,actions)],kwargs={'format_error_retries':0})
    rt.env_obj.evaluate=lambda:1.
    _,ev=evaluate(rt,v2result(n=1))
    assert ev.outcome_reward==.5 and ev.metadata['success_termination'] is None


def test_old_runtime_requires_receipts_only_when_needed():
    async def judge(**kw):return 1.
    rt=SimpleNamespace(evaluate_current_task=judge)
    with pytest.raises(RuntimeError,match='updated OSWorldRuntime'):evaluate(rt,v2result(),.5)
    assert evaluate(rt,v2result(),1.)[1].outcome_reward==1.


def test_stale_or_mismatched_evaluator_fails_before_frontier(tmp_path,monkeypatch):
    ss=convert(attested(v2result(n=50)),budget_stop_reward=1.)
    with pytest.raises(OutcomeContractError,match='discount receipt'):post_process_rewards(config(),ss)
    r,_,_=episode(tmp_path,monkeypatch,step=1,coefficient=1.)
    with pytest.raises(OutcomeContractError,match='coefficient differs'):post_process_rewards(config(),convert(r,budget_stop_reward=1.))


def test_actual_final50_with_larger_maximum_still_targets(tmp_path,monkeypatch):
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(SUCCESS,['DONE'])],kwargs={'max_steps':60})
    r=v2result(n=50,reward=1)
    for t,meta in zip(r.trajectory.traces,seen.metadata,strict=True):t.metadata.update(meta)
    assert sample_outcome(convert(r,budget_stop_reward=1.)[-1])['step50_final_trace_index']==49


def test_final_receipt_transport_requires_identity_ack(monkeypatch):
    from slime_cua.polar.osworld_runtime import _attach_last_generate_metadata
    calls=[]
    class Client:
        def update_completion_metadata(self,*a,**kw):calls.append((a,kw))
    agent=SimpleNamespace(_slime_cua_generate_client=Client(),_slime_cua_last_generate_result=SimpleNamespace(completion_id='c'))
    _attach_last_generate_metadata(agent,{'final_response_contract':1,'runtime_response_executed':True},runtime_logger=SimpleNamespace(info=lambda *a:None))
    assert calls[0][1]['require_ack'] is True


def test_legitimate_fail50_larger_maximum_neither_bonus_nor_mirror(tmp_path,monkeypatch):
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(FAIL,['FAIL'])],kwargs={'max_steps':60})
    r=v2result(n=50,reward=1)
    for t,meta in zip(r.trajectory.traces,seen.metadata,strict=True):t.metadata.update(meta)
    ss=convert(r,budget_stop_reward=1.);o=sample_outcome(ss[-1])
    assert o['kind']=='completed' and o['step50_final_trace_index'] is None
    _,adv=post_process_rewards(opts(**{MIRROR:True}),ss)
    assert adv==[0.]*50


def test_actual_retry_at50_targets_trace51_not_discarded_capture(tmp_path,monkeypatch):
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(BAD,[]),(SUCCESS,['DONE'])],kwargs={'max_steps':50})
    assert len(seen.metadata)==51
    r=v2result(n=51,reward=1)
    for t,meta in zip(r.trajectory.traces,seen.metadata,strict=True):t.metadata.update(meta)
    r.trajectory.traces[49].loss_mask=[0,0,0]
    ss=convert(r,budget_stop_reward=1.)+convert(attested(v2result(i=1,n=1,reward=1)),budget_stop_reward=1.)
    before=copy.deepcopy(ss)
    assert sample_outcome(ss[0])['step50_final_trace_index']==50
    _,adv=post_process_rewards(opts(**{MIRROR:True}),ss)
    assert adv==[0.]*50+[-1.,0.]
    assert [s.loss_mask for s in ss]==[s.loss_mask for s in before]
    assert ss[49].loss_mask==[0,0,0] and ss[50].loss_mask==[1,0,1]


def test_actual_generation_failure_at50_never_targets_step49(tmp_path,monkeypatch):
    from slime_cua.polar import osworld_runtime as module
    original=module.OSWorldRuntime._run_agent_loop_sync
    runtimes=[];records=[]
    def capture_runtime(self,*a,**kw):runtimes.append(self);return original(self,*a,**kw)
    monkeypatch.setattr(module.OSWorldRuntime,'_run_agent_loop_sync',capture_runtime)
    class Parser:
        count=0
        def parse_response(self,response):
            self.count+=1
            if self.count==1:
                transport=module._attach_last_generate_metadata
                def capture(agent,meta,**kw):
                    if 'format_step_index' in meta:records.append(dict(meta))
                    else:records[-1].update(meta)
                    return transport(agent,meta,**kw)
                monkeypatch.setattr(module,'_attach_last_generate_metadata',capture)
            if self.count==50:raise TimeoutError('step50 generation failed')
            return None,BASH
    with pytest.raises(TimeoutError,match='step50 generation failed'):
        run_loop(tmp_path,monkeypatch,[(GOOD,BASH)],kwargs={'max_steps':50},parser=Parser())
    assert len(records)==49 and records[-1]['format_step_index']==48 and records[-1]['runtime_reached_step']==50
    assert runtimes[0].last_agent_summary is None
    r=v2result('unknown',n=49)
    for t,meta in zip(r.trajectory.traces,records,strict=True):t.metadata.update(meta)
    ss=convert(r,budget_stop_reward=1.)
    assert sample_outcome(ss[-1])['step50_final_trace_index'] is None
    assert post_process_rewards(opts(**{MIRROR:True}),ss)[1]==[0.]*49


@pytest.mark.parametrize('maximum',[50,60])
def test_legitimate_multi_action_failure_exempt_without_expanding_budget_bonus(tmp_path,monkeypatch,maximum):
    response=FAIL.replace('<tool_call>','<tool_call>{"name":"computer_use","arguments":{"action":"screenshot"}}</tool_call>\n<tool_call>',1)
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(response,['import time','FAIL'])],kwargs={'max_steps':maximum})
    r=v2result(n=50,reward=1.)
    for trace,metadata in zip(r.trajectory.traces,seen.metadata,strict=True):trace.metadata.update(metadata)
    last=seen.metadata[-1]
    assert last['format_accepted_action_count']==2 and not last['terminal_failure_single_valid']
    assert last['runtime_failure_termination']['action']=='FAIL'
    assert last['runtime_failure_termination']['step']==50
    ss=convert(r,budget_stop_reward=1.);o=sample_outcome(ss[-1])
    assert o['kind']=='completed' and o['step50_final_trace_index'] is None
    assert o['terminal_training_reward'] is None
    assert post_process_rewards(opts(**{MIRROR:True}),ss)[1]==[0.]*50


@pytest.mark.parametrize('first_status',['unknown','success'])
def test_later_unexecuted_failure_does_not_exempt_first_done_at50(tmp_path,monkeypatch,first_status):
    response=SUCCESS.replace('"success"','"'+first_status+'"')+'\n'+FAIL[FAIL.index('<tool_call>'):]
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(response,['DONE','FAIL'])],kwargs={'max_steps':50})
    assert seen.computer_actions==['DONE']
    assert seen.metadata[-1]['runtime_failure_termination'] is None
    r=v2result(n=50,reward=1.)
    for trace,metadata in zip(r.trajectory.traces,seen.metadata,strict=True):trace.metadata.update(metadata)
    ss=convert(r,budget_stop_reward=1.)
    assert sample_outcome(ss[-1])['step50_final_trace_index']==49


@pytest.mark.parametrize('damage',['step','version','action','done','missing'])
def test_bad_executed_failure_receipt_fails_closed(tmp_path,monkeypatch,damage):
    response=FAIL.replace('<tool_call>','<tool_call>{"name":"computer_use","arguments":{"action":"screenshot"}}</tool_call>\n<tool_call>',1)
    seen,rt,_=run_loop(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(response,['import time','FAIL'])],kwargs={'max_steps':50})
    r=v2result(n=50,reward=1.)
    for trace,metadata in zip(r.trajectory.traces,seen.metadata,strict=True):trace.metadata.update(metadata)
    tm=r.trajectory.traces[-1].metadata
    if damage=='missing':tm.pop('runtime_failure_termination')
    else:tm['runtime_failure_termination'][damage]={'step':49,'version':True,'action':'DONE','done':False}[damage]
    with pytest.raises(OutcomeContractError,match='failure'):convert(r,budget_stop_reward=1.)


def test_payload_without_optional_vendored_bridge():
    code='''
import importlib.abc,sys
class NoBridge(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname == 'slime_bridge' or fullname.startswith('slime_bridge.'):
            raise ModuleNotFoundError('standalone wheel has no bridge')
sys.meta_path.insert(0,NoBridge())
from slime_cua.polar.task_payload import build_polar_task_payload
for coefficient in (0.,.5,1.):
    p=build_polar_task_payload(task_config={'id':'t','instruction':'x'},non_success_termination_reward_coefficient=coefficient)
    assert p['evaluator']['config']['non_success_termination_reward_coefficient']==coefficient
'''
    proc=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert proc.returncode==0,(proc.stdout,proc.stderr)


def generic_args(coefficient=.5,gate=False):
    from test_format_failure_policy import args
    return args(polar_model_failure_policy='disabled',polar_task_template={
        'evaluator':{'strategy':STRATEGY,'refresh_runtime':False,
                     'config':{COEFFICIENT:coefficient,OPTION:gate}}})


def generic_convert(result,i=0):
    from slime_bridge.adapter import session_result_to_samples
    return session_result_to_samples(result,0,trajectory_index=i,model_failure_policy='disabled')


@pytest.mark.parametrize('coefficient,reject',[(.5,True),(1.,False)])
def test_disabled_policy_legacy_receipt_guard_before_advantage_and_frontier(monkeypatch,coefficient,reject):
    from test_format_failure_policy import result
    ss=generic_convert(result('completed',reward=1.,n=1));args=generic_args(coefficient)
    calls=[];monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda *a:calls.append(a))
    if reject:
        with pytest.raises(OutcomeContractError,match='discount receipt'):post_process_rewards(args,ss)
        assert calls==[]
    else:
        assert post_process_rewards(args,ss)[0]==[1.]
        assert len(calls)==1


@pytest.mark.parametrize('damage',['coefficient','gate','score','partial_receipt'])
def test_disabled_policy_mismatches_fail_before_frontier(tmp_path,monkeypatch,damage):
    r,_,_=episode(tmp_path,monkeypatch,step=1)
    ss=generic_convert(r)
    args=generic_args()
    if damage=='coefficient':args=generic_args(1.)
    if damage=='gate':args=generic_args(gate=True)
    if damage=='score':ss[0].reward['score']=1.
    if damage=='partial_receipt':ss[0].metadata['polar']['trajectory_metadata']['evaluation'].pop('termination_discount_contract')
    calls=[];monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda *a:calls.append(a))
    with pytest.raises(OutcomeContractError):post_process_rewards(args,ss)
    assert calls==[]


def test_disabled_policy_actual_discounted_frontier_and_direct_guard(tmp_path,monkeypatch):
    from test_format_failure_policy import result
    ds=source(policy='disabled');ds.args.polar_task_template=generic_args().polar_task_template
    stale=[s for i in range(8) for s in generic_convert(result('completed',reward=1.,i=i,n=1),i)]
    for s in stale:s.metadata['frontier_sampling']={'task_id':'app:0','selection_sequence':0}
    before=copy.deepcopy(ds.frontier_sampler.task_stats)
    with pytest.raises(OutcomeContractError,match='discount receipt'):ds.update_from_rollout(stale,[1.]*8)
    assert ds.frontier_sampler.task_stats==before and ds._last_updated_sequence==-1
    ss=[]
    for i in range(8):
        r,_,_=episode(tmp_path,monkeypatch,i=i,step=1,success=i==0)
        ss.extend(generic_convert(r,i))
    for s in ss:s.metadata['frontier_sampling']={'task_id':'app:0','selection_sequence':0}
    monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes',lambda a,s,r:ds.update_from_rollout(s,r))
    raw,_=post_process_rewards(generic_args(),ss)
    assert raw==[1.]+[.5]*7
    assert ds.frontier_sampler.task_stats['app:0']==pytest.approx({'ema_success_rate':.425,'count':1})


def test_checkpoint_migration_logs_only_applied_event(tmp_path,caplog):
    import logging
    old=source(tmp_path,'budget_split_grpo_v3');vars(old.args).update(vars(config(1)))
    old._selection_sequence=1;old._last_updated_sequence=0;old.save(0)
    new=source(tmp_path,'budget_split_grpo_v3');vars(new.args).update(vars(config(.5,mirror=True)))
    spec={'from':contract(old.args),'to':contract(new.args),'checkpoint_rollout_id':0}
    setattr(new.args,MIGRATION,spec)
    with caplog.at_level(logging.INFO,logger='slime_bridge.data_source'):new.load(0)
    lines=[record.getMessage() for record in caplog.records if record.getMessage().startswith('TERMINATION_REWARD_OPTIONS_MIGRATION ')]
    assert len(lines)==1
    event=json.loads(lines[0].split(' ',1)[1])
    assert event=={**spec,'legacy_checkpoint':False,'historical_ema_recomputed':False}
    new.save(0);caplog.clear()
    with caplog.at_level(logging.INFO,logger='slime_bridge.data_source'):new.load(0)
    assert not any('TERMINATION_REWARD_OPTIONS_MIGRATION ' in record.getMessage() for record in caplog.records)
