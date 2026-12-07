"""CPU-only real runtime/evaluator/bridge paths; all guest actions are fakes."""
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from test_osworld_runtime_defaults import run_loop, GOOD, BAD
from test_budget_split_grpo_policy import convert, v2result, normalized
from test_frozen_budget_terminal_advantage import opts
from slime_cua.polar.osworld_evaluator import OSWorldEvaluator
from slime_cua.polar.task_payload import build_polar_task_payload
from slime_bridge.evaluation_gate import (OPTION, CONTRACT, SKIP_REASON, configured_gate,
    gate_enabled, success_receipt, validate_evaluation_metadata)
from slime_bridge.outcome import sample_outcome, outcome_metrics, OutcomeContractError
from slime_bridge.reward_post_process import post_process_rewards
from polar.gateway.node import GatewayNodeManager
from polar.trajectory.models import EvaluatorSpec

SUCCESS = '<think>Finished.</think>\nAction: Stop.\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","status":"success"}}</tool_call>'
FAIL = SUCCESS.replace('"success"', '"failure"')
BASH = [{"action_type": "bash", "command": "true"}]


@pytest.fixture(autouse=True)
def no_live_feedback(monkeypatch):
    monkeypatch.setattr('slime_bridge.reward_post_process.record_frontier_outcomes', lambda *a: None)


def runtime(tmp_path, monkeypatch, predictions, *, max_steps=1, score=1., **kwargs):
    seen, rt, summary = run_loop(tmp_path, monkeypatch, predictions,
                                kwargs={"max_steps": max_steps, **kwargs})
    seen.eval_calls = 0
    def evaluate():
        seen.eval_calls += 1
        return score
    rt.env_obj.evaluate = evaluate
    return seen, rt, summary


def merge(rt, result, *, enabled=True, score_on_error=True):
    evaluator = OSWorldEvaluator(wait_seconds=0, score_on_error=score_on_error,
                                require_success_termination_for_eval=enabled,
                                non_success_termination_reward_coefficient=1.0)
    ev = asyncio.run(evaluator.evaluate(result.trajectory, runtime=rt,
                                         session_id=result.session_id, task_id='task'))
    result = result.model_copy(deep=True)
    result.trajectory = GatewayNodeManager._merge_eval_result(
        result.trajectory, ev, EvaluatorSpec(strategy='slime_cua.polar.osworld_evaluator:OSWorldEvaluator'))
    return result, ev


@pytest.mark.parametrize('value,expected', [(True,True),(False,False),('true',True),('false',False),
    (' yes ',True),('off',False),(1,True),(0,False)])
def test_explicit_boolean(value, expected):
    assert gate_enabled(value) is expected
    assert OSWorldEvaluator(require_success_termination_for_eval=value).require_success_termination_for_eval is expected


@pytest.mark.parametrize('value', [None,'','tru','maybe',2,-1,0.,1.,[],{}])
def test_bad_boolean_fails_closed(value):
    with pytest.raises(ValueError): OSWorldEvaluator(require_success_termination_for_eval=value)


def test_budget_exhausted_skips_all_evaluator_work_broadcasts_zero(tmp_path, monkeypatch):
    seen, rt, summary = runtime(tmp_path, monkeypatch, [(GOOD,BASH)], max_steps=50)
    assert summary['end_reason']=='max_steps' and summary['steps']==50
    # A score request would cover eval sleep, postconfig/getters/metrics. None may run.
    def forbidden(*a,**kw): raise AssertionError('evaluator invoked')
    monkeypatch.setattr(rt, 'evaluate_current_task', forbidden)
    r = v2result(reward=1., n=50); old=copy.deepcopy(r)
    r, ev=merge(rt,r)
    assert ev.outcome_reward==0 and ev.metadata['evaluation_skipped'] is True
    assert 'skipped' not in ev.metadata and 'error' not in ev.metadata
    ss=convert(r);o=sample_outcome(ss[-1])
    assert o['kind']=='completed' and o['training_eligible'] and o['frontier_eligible']
    assert o['reason']=='success_termination_gate_zero'
    assert o['task_reward']==o['training_reward']==o['frontier_success']==0
    assert [t.reward for t in r.trajectory.traces]==[0.]*50
    for x,y in zip(r.trajectory.traces,old.trajectory.traces):
        assert (x.response_ids,x.loss_mask,x.response_logprobs)==(y.response_ids,y.loss_mask,y.response_logprobs)


@pytest.mark.parametrize('step', [1,49,50])
@pytest.mark.parametrize('score', [0.,.3,1.])
def test_executed_success_evaluates_actual_score_at_any_step(tmp_path,monkeypatch,step,score):
    preds=[(GOOD,BASH)]*(step-1)+[(SUCCESS,['DONE'])]
    seen,rt,summary=runtime(tmp_path,monkeypatch,preds,max_steps=50,score=score)
    assert summary['steps']==step and summary['success_termination']['step']==step
    r,ev=merge(rt,v2result(reward=score,n=step))
    assert seen.eval_calls==1 and ev.outcome_reward==score
    assert ev.metadata['evaluator_invoked'] and not ev.metadata['evaluation_skipped']
    assert sample_outcome(convert(r)[-1])['frontier_success']==float(score>.8)


@pytest.mark.parametrize('predictions', [[(GOOD,BASH)],[(FAIL,['FAIL'])],[(BAD,[])]])
def test_default_off_preserves_scoring_even_without_success(tmp_path,monkeypatch,predictions):
    seen,rt,_=runtime(tmp_path,monkeypatch,predictions,score=.7)
    _,ev=merge(rt,v2result(reward=.7),enabled=False)
    assert seen.eval_calls==1 and ev.outcome_reward==.7
    assert ev.metadata[OPTION] is False and ev.metadata['evaluation_skipped'] is False


def test_legacy_runtime_works_off_but_cannot_silently_zero_entire_enabled_run():
    calls=[]
    async def evaluate(**kw):calls.append(kw);return .8
    rt=SimpleNamespace(evaluate_current_task=evaluate)
    assert merge(rt,v2result(),enabled=False)[1].outcome_reward==.8
    with pytest.raises(RuntimeError,match='updated OSWorldRuntime'):merge(rt,v2result())
    assert len(calls)==1


@pytest.mark.parametrize('text,actions', [(FAIL,['FAIL']), (SUCCESS,[]),
    (SUCCESS.replace('"success"','"unknown"'),['DONE']),
    ('<think>terminate(success)</think>\nAction: Run.\n<tool_call>{"name":"bash","arguments":{"command":"echo DONE"}}</tool_call>',BASH),
    (SUCCESS.replace('</think>',''),['DONE'])])
def test_invalid_unexecuted_or_merely_mentioned_success_never_scores(tmp_path,monkeypatch,text,actions):
    seen,rt,_=runtime(tmp_path,monkeypatch,[(text,actions)],format_error_retries=0)
    _,ev=merge(rt,v2result())
    assert ev.outcome_reward==0 and seen.eval_calls==0


def test_recovered_format_attempt_requires_accepted_executed_success(tmp_path,monkeypatch):
    seen,rt,summary=runtime(tmp_path,monkeypatch,[(BAD,[]),(SUCCESS,['DONE'])],format_error_retries=1)
    assert summary['format_error_resamples']==1 and seen.computer_actions==['DONE']
    assert merge(rt,v2result())[1].outcome_reward==1 and seen.eval_calls==1


def test_parser_default_success_is_preserved(tmp_path,monkeypatch):
    text=SUCCESS.replace(',"status":"success"','')
    seen,rt,_=runtime(tmp_path,monkeypatch,[(text,['DONE'])])
    assert merge(rt,v2result())[1].outcome_reward==1


def test_later_unexecuted_success_cannot_authorize_unknown_status_done(tmp_path,monkeypatch):
    text=SUCCESS.replace('"success"','"unknown"')+'\n'+SUCCESS[SUCCESS.index('<tool_call>'):]
    seen,rt,_=runtime(tmp_path,monkeypatch,[(text,['DONE','DONE'])])
    assert seen.computer_actions==['DONE']
    assert merge(rt,v2result())[1].outcome_reward==0 and seen.eval_calls==0


def test_accepted_computer_actions_followed_by_executed_success(tmp_path,monkeypatch):
    text=SUCCESS.replace('{"action":"terminate","status":"success"}',
                         '{"action":"click","coordinate":[100,100]}')+'\n'+SUCCESS[SUCCESS.index('<tool_call>'):]
    seen,rt,_=runtime(tmp_path,monkeypatch,[(text,['pyautogui.click(100,100)','DONE'])])
    assert len(seen.computer_actions)==2
    assert merge(rt,v2result())[1].outcome_reward==1 and seen.eval_calls==1


@pytest.mark.parametrize('damage', ['not_done','wrong_action','gui_failed','fail_executed','rejected','discarded'])
def test_success_needs_actual_clean_done_ack(damage):
    meta={'format_parse_status':'ok','format_broken':False,'format_accepted_action_count':1}
    actions=[{'action':'DONE','done':True,'info':{}}]
    if damage=='not_done':actions[0]['done']=False
    elif damage=='wrong_action':actions[0]['action']='print("DONE")'
    elif damage=='gui_failed':actions[0]['info']['gui_action_failed']=True
    elif damage=='fail_executed':actions.insert(0,{'action':'FAIL','done':True})
    elif damage=='rejected':meta['format_accepted_action_count']=0
    elif damage=='discarded':meta['format_error_discarded']=True
    assert success_receipt(SUCCESS,meta,actions,step=50) is None


def test_success_with_evaluator_exception_is_not_silently_zero(tmp_path,monkeypatch):
    _,rt,_=runtime(tmp_path,monkeypatch,[(SUCCESS,['DONE'])])
    def fail():raise RuntimeError('judge failed')
    rt.env_obj.evaluate=fail
    with pytest.raises(RuntimeError,match='judge failed'):merge(rt,v2result())


def test_reused_runtime_cannot_leak_old_success_after_reset_error(tmp_path,monkeypatch):
    _,rt,_=runtime(tmp_path,monkeypatch,[(SUCCESS,['DONE'])])
    assert merge(rt,v2result())[1].outcome_reward==1
    rt.task_config=None
    with pytest.raises(RuntimeError):rt._run_agent_loop_sync({})
    assert rt.last_agent_summary is None and rt.last_score is None
    assert merge(rt,v2result())[1].outcome_reward==0


def test_budget_bonus_cap3_and_masks_survive_gate_zero(tmp_path,monkeypatch):
    seen,rt,_=runtime(tmp_path,monkeypatch,[(GOOD,BASH)]*49+[(FAIL,['FAIL'])],max_steps=50)
    r,_=merge(rt,v2result(budget=True,n=50))
    ss=convert(r,budget_stop_reward=1.)+convert(v2result(reward=1.,i=1,n=1),budget_stop_reward=1.)
    o=sample_outcome(ss[0]);assert o['kind']=='budget_failure'
    assert o['training_reward']==0 and o['terminal_training_reward']==1 and o['frontier_success']==0
    raw,adv=post_process_rewards(opts(),ss)
    expected=normalized([0.,1.]);assert adv[:49]==[expected[0]]*49
    assert adv[49]==pytest.approx(expected[1],abs=1e-6) and 0<adv[49]<=3
    assert all(s.loss_mask==[1,0,1] for s in ss) and seen.eval_calls==0
    ss=convert(r,budget_stop_reward=1.)+convert(v2result(reward=0.,i=1,n=1),budget_stop_reward=1.)
    assert post_process_rewards(opts(),ss)[1]==[0.]*49+[1.,0.]


@pytest.mark.parametrize('score_on_error',[True,False])
def test_format_penalty_survives_without_running_evaluator(tmp_path,monkeypatch,score_on_error):
    seen,rt,_=runtime(tmp_path,monkeypatch,[(BAD,[])],format_error_retries=0)
    r,_=merge(rt,v2result('model',n=3),score_on_error=score_on_error)
    ss=convert(r,budget_stop_reward=1.);o=sample_outcome(ss[-1])
    assert o['kind']=='model_format_failure' and o['training_reward']==-.2
    assert [s.loss_mask for s in ss]==[[0,0,0],[0,0,0],[1,0,1]]
    assert o['frontier_success']==0 and seen.eval_calls==0


@pytest.mark.parametrize('kind',['system','unknown'])
def test_infra_and_unknown_errors_remain_excluded(tmp_path,monkeypatch,kind):
    seen,rt,_=runtime(tmp_path,monkeypatch,[(GOOD,BASH)])
    r,_=merge(rt,v2result(kind,n=3));ss=convert(r,budget_stop_reward=1.)
    o=sample_outcome(ss[0]);assert not o['training_eligible'] and not o['frontier_eligible']
    assert o['training_reward'] is None and not any(any(s.loss_mask) for s in ss)
    assert seen.eval_calls==0


def test_metrics_distinguish_skip_from_evaluated_zero(tmp_path,monkeypatch):
    _,rt,_=runtime(tmp_path,monkeypatch,[(GOOD,BASH)])
    r,_=merge(rt,v2result());ss=convert(r,budget_stop_reward=1.)
    _,rt,_=runtime(tmp_path,monkeypatch,[(SUCCESS,['DONE'])],score=0)
    r,_=merge(rt,v2result(i=1));ss+=convert(r,budget_stop_reward=1.)
    m=outcome_metrics(ss)
    assert m['polar/evaluation/skipped_episodes']==1
    assert m['polar/evaluation/invoked_episodes']==1
    assert m['polar/evaluation/gate_enabled_episodes']==2
    assert m['polar/evaluation/invoked_task_reward_mean']==0
    assert m['polar/outcome/frontier_eligible_count']==2


@pytest.mark.parametrize('damage',['nonzero','partial','bad_version','not_bool','invoked','fake_success'])
def test_malformed_gate_receipts_rejected_before_learning(damage,tmp_path,monkeypatch):
    _,rt,_=runtime(tmp_path,monkeypatch,[(GOOD,BASH)])
    r,_=merge(rt,v2result());e=r.trajectory.metadata['evaluation']
    if damage=='nonzero':e['outcome_reward']=1
    elif damage=='partial':e.pop('evaluation_gate_contract')
    elif damage=='bad_version':e['evaluation_gate_contract']=True
    elif damage=='not_bool':e['evaluation_skipped']='true'
    elif damage=='invoked':e['evaluator_invoked']=True
    elif damage=='fake_success':e['evaluation_skipped']=False;e['evaluator_invoked']=True
    with pytest.raises(OutcomeContractError):convert(r)


def test_payload_and_all_templates_route_flag_to_evaluator():
    root=Path(__file__).resolve().parents[1]
    for flag in [False,True]:
        p=build_polar_task_payload(task_config={'id':'t','instruction':'x'},require_success_termination_for_eval=flag)
        assert p['evaluator']['config'][OPTION] is flag
        assert OPTION not in p['agent']['settings']  # not prompt/model-visible
    assert build_polar_task_payload(task_config={'id':'t','instruction':'x'})['evaluator']['config'][OPTION] is False
    for path in (root/'configs/polar').glob('osworld*slime_grpo.yaml'):
        assert f'{OPTION}: ${{OSWORLD_REQUIRE_SUCCESS_TERMINATION_FOR_EVAL}}' in path.read_text()


@pytest.mark.parametrize('value',['false','true',None,0,1])
def test_standalone_payload_requires_a_real_bool(value):
    with pytest.raises(ValueError):
        build_polar_task_payload(task_config={'id':'t','instruction':'x'},
                                require_success_termination_for_eval=value)


@pytest.mark.parametrize('actual,requested,ok',[(None,'',True),(None,'true',False),
    (False,'true',False),(True,'false',False),(True,'',True),(False,'false',True),('false','',True),('bad','',False)])
def test_launcher_rejects_lost_explicit_request_cpu_only(tmp_path,actual,requested,ok):
    root=Path(__file__).resolve().parents[1];shell=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    marker='"${_OSWORLD_SUCCESS_EVAL_REQUEST}" <<\'PY\'\n'
    code=shell.split(marker)[1].split('\nPY\n',1)[0]
    spec={'strategy':'slime_cua.polar.osworld_evaluator:OSWorldEvaluator','refresh_runtime':False,'config':{}}
    if actual is not None:spec['config'][OPTION]=actual
    p=tmp_path/'c.yaml';p.write_text(yaml.safe_dump({'polar_task_template':{'evaluator':spec}}))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(root/'3rd_party/ProRL-Agent-Server/src')}
    proc=subprocess.run([sys.executable,'-c',code,str(p),requested],env=env,capture_output=True,text=True)
    assert (proc.returncode==0)==ok,(proc.stdout,proc.stderr)


@pytest.mark.parametrize('change',[{'strategy':'other.Evaluator'},{'refresh_runtime':True}])
def test_gate_requires_live_osworld_evaluator(change):
    spec={'strategy':'slime_cua.polar.osworld_evaluator:OSWorldEvaluator','config':{OPTION:True},**change}
    with pytest.raises(ValueError):configured_gate({'polar_task_template':{'evaluator':spec}})
