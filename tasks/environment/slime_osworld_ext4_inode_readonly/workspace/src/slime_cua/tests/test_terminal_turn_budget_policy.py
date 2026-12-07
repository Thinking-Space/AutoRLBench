"""V2 actual bridge + runtime helper CPU tests. Never starts Ray/VM/GPU."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_format_failure_policy import result, args, source
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.outcome import (POLICY,TERMINAL_TURN_POLICY,OutcomeContractError,
    classify_session,outcome_metrics,sample_outcome,configured_outcome)
from slime_bridge.reward_post_process import post_process_rewards
from slime_bridge.config import resolve_polar_slime_config
from slime_cua.polar.osworld_runtime import _terminal_turn_evidence,_classify_mage_hybrid_parse

P=TERMINAL_TURN_POLICY
GOOD='<think>Budget exhausted.</think>\nAction: Stop.\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","status":"failure"}}</tool_call>'


def v2result(kind='completed',reward=0.,i=0,n=3,step=50,budget=False):
    r=result(kind,reward,i,n)
    for k,t in enumerate(r.trajectory.traces):
        t.metadata.update(terminal_turn_contract=2,runtime_max_steps=50,
            runtime_reached_step=k+1,terminal_response_received=True,terminal_failure_declared=False,
            terminal_failure_single_valid=False,terminal_fail_executed=False)
    if kind=='completed':
        for t in r.trajectory.traces:
            t.metadata.update(format_parse_status='ok',format_broken=False,format_action_count=1,empty_action_exhausted=False)
            t.loss_mask=[1,0,1]
    if budget:
        r.trajectory.metadata['end_reason']='model_done'
        t=r.trajectory.traces[-1]; t.metadata.update(format_step_index=step-1,
            runtime_reached_step=step,terminal_failure_declared=True,
            terminal_failure_single_valid=True,terminal_fail_executed=True)
    return r


def convert(r,i=0,**kw):
    return session_result_to_samples(r,0,trajectory_index=i,model_failure_policy=P,**kw)


def a(**kw):return args(polar_model_failure_policy=P,**kw)


def test_terminal_format_only_last_mask_keeps_ids_logprobs_and_legacy_score():
    r=v2result('model',reward=1);before=r.model_dump();ss=convert(r)
    assert r.model_dump()==before
    assert [s.loss_mask for s in ss]==[[0,0,0],[0,0,0],[1,0,1]]
    assert all(s.reward=={'score':1.,'task_reward':1.,'training_reward':-.2} for s in ss)
    assert all(s.tokens==[1,2,3,4,5] and s.rollout_log_probs==[-.3,0.,-.5] for s in ss)
    assert all(s.status.name=='FAILED' for s in ss)
    assert ss[-1].metadata['polar']['outcome']['terminal_trace_index']==2


@pytest.mark.parametrize('score',[0.,.3,1.])
def test_budget_score_half_only_terminal_and_frontier_real_task(score):
    ss=convert(v2result(reward=score,budget=True))
    assert [s.loss_mask for s in ss]==[[0,0,0],[0,0,0],[1,0,1]]
    assert all(s.reward=={'score':score,'task_reward':score,'training_reward':.5} for s in ss)
    o=sample_outcome(ss[0]);assert o['kind']=='budget_failure'
    assert o['frontier_success']==float(score>.8)


@pytest.mark.parametrize('field,value',[('format_step_index',48),('runtime_max_steps',51),
    ('terminal_failure_single_valid',False),('terminal_fail_executed',False),
    ('format_parse_status','bad_think_tags'),('format_broken',True),
    ('format_input_observation_valid',False),('format_action_count',2),
    ('empty_action_discarded',True)])
def test_budget_reward_gate_not_just_failure_text(field,value):
    r=v2result(budget=True);tm=r.trajectory.traces[-1].metadata;tm[field]=value
    o=classify_session(r,penalty=-.2,success_threshold=.8,policy=P)
    assert o['kind']=='completed' and o['training_reward']==0 and o['terminal_trace_index'] is None


@pytest.mark.parametrize('kind',['system','unknown'])
def test_infra_unknown_error_wins_over_budget_but_count_still_observed(kind):
    r=v2result(kind,budget=True);r.trajectory.metadata['end_reason']='observation_error' if kind=='system' else 'exception'
    ss=convert(r);assert not any(any(s.loss_mask) for s in ss)
    m=outcome_metrics(ss);assert m['polar/step_budget/reached_50_episodes']==1
    assert m['polar/step_budget/failure_output_episodes']==1
    assert m['polar/step_budget/rewarded_episodes']==0


def test_evaluator_error_and_server_abort_never_get_budget_reward():
    for field in ['evaluation_error','timeout_source']:
        r=v2result(budget=True);r.trajectory.metadata[field]='bad'
        ss=convert(r);assert not any(any(s.loss_mask) for s in ss)
        assert outcome_metrics(ss)['polar/step_budget/rewarded_episodes']==0
    r=v2result(budget=True);r.trajectory.traces[-1].finish_reason='abort'
    assert not any(any(s.loss_mask) for s in convert(r))


def test_old_producer_and_cross_policy_samples_failclosed():
    with pytest.raises(OutcomeContractError,match='runtime contract'):convert(result('completed'))
    ss=convert(v2result(budget=True))
    with pytest.raises(OutcomeContractError,match='policy'):post_process_rewards(args(),ss)
    old=session_result_to_samples(result('completed'),0,trajectory_index=0,model_failure_policy=POLICY)
    with pytest.raises(OutcomeContractError,match='policy'):post_process_rewards(a(),old)


def test_required_terminal_cannot_be_silently_dropped():
    for r in [v2result('model'),v2result(budget=True)]:
        with pytest.raises(OutcomeContractError):convert(r,max_tokens=1)
        r.trajectory.traces[-1].response_ids=[]
        if r.trajectory.metadata['end_reason']=='empty_actions':
            assert not any(any(s.loss_mask) for s in convert(r))
        else:
            with pytest.raises(OutcomeContractError):convert(r)


def test_single_episode_group_normalization_and_masks():
    results=[v2result(reward=1,i=0,n=1),v2result(reward=.3,i=1,n=5),
        v2result('model',i=2,n=4),v2result(i=3,n=3,budget=True)]
    ss=[s for i,r in enumerate(results) for s in convert(r,i)]
    raw,adv=post_process_rewards(a(),ss)
    vals=torch.tensor([1.,.3,-.2,.5]);expected=(vals-vals.mean())/(vals.std()+1e-6)
    assert adv==pytest.approx([expected[0].item()]+[expected[1].item()]*5+[expected[2].item()]*4+[expected[3].item()]*3)
    assert raw==[1.]+[.3]*5+[0.]*7
    assert [sum(s.loss_mask) for s in ss]==[2]*6+[0]*3+[2]+[0]*2+[2]


@pytest.mark.parametrize('kind',['model','budget'])
def test_all_equal_terminal_group_exact_zero_advantage(kind):
    ss=[s for i in range(8) for s in convert(v2result('model' if kind=='model' else 'completed',i=i,budget=kind=='budget'),i)]
    assert post_process_rewards(a(),ss)[1]==[0.]*len(ss)
    assert sum(sum(s.loss_mask) for s in ss)==16


def test_episode_metric_denominator_includes_all_reaching50_dedup_and_no_trace_count():
    rs=[v2result(budget=True,i=0),v2result('unknown',budget=True,i=1),v2result(i=2),v2result(i=3)]
    # No response was generated at step50: entry was attested on previous trace.
    rs[2].trajectory.traces[-1].metadata['runtime_reached_step']=50
    ss=[s for i,r in enumerate(rs) for s in convert(r,i)]
    m=outcome_metrics(ss)
    assert m['polar/step_budget/reached_50_episodes']==3
    assert m['polar/step_budget/failure_output_episodes']==2
    assert m['polar/step_budget/infeasible_rate']==2/3
    assert m['polar/step_budget/rewarded_episodes']==1
    # Source metrics survive dropping all ordinary traces.
    s=convert(rs[2],max_tokens=1);assert outcome_metrics(s)['polar/step_budget/reached_50_episodes']==1
    m=outcome_metrics(convert(v2result()))
    assert m['polar/step_budget/infeasible_rate_defined']==0 and 'polar/step_budget/infeasible_rate' not in m


@pytest.mark.parametrize('mutator',[lambda s:s.replace('failure','infeasible'),lambda s:s.replace('failure','success'),
    lambda s:s.replace('"status":"failure"','"msg_to_user":"infeasible failure"'),
    lambda s:s.replace('computer_use','bash')])
def test_response_helper_does_not_keyword_match(mutator):
    s=mutator(GOOD);m=_terminal_turn_evidence(s,['DONE'],{},step_index=49,max_steps=50)
    assert not m['terminal_failure_declared'] and not m['terminal_failure_single_valid']


def test_response_helper_strict_single_call_and_format():
    s=GOOD;parse=_classify_mage_hybrid_parse(s,['FAIL']);assert parse['format_parse_status']=='ok'
    m=_terminal_turn_evidence(s,['FAIL'],parse,step_index=49,max_steps=50)
    assert m['terminal_failure_single_valid'] and not m['terminal_fail_executed']
    for text in [s+s, s.replace('<think>',''), s+'\n<tool_call>{"name":"bash","arguments":{"command":"true"}}</tool_call>']:
        parse=_classify_mage_hybrid_parse(text,['FAIL','FAIL'])
        m=_terminal_turn_evidence(text,['FAIL','FAIL'],parse,step_index=49,max_steps=50)
        assert m['terminal_failure_declared'] and not m['terminal_failure_single_valid']


def test_v2_configuration_uses_existing_threshold_and_no_extra_whitening():
    obj=a(polar_rollout_url='http://localhost',polar_task_template={'agent':{}},frontier_exclude_session_errors=True,polar_format_stop_threshold=.2)
    assert resolve_polar_slime_config(obj).model_failure_policy==P
    obj.normalize_advantages=True
    with pytest.raises(OutcomeContractError):resolve_polar_slime_config(obj)


def test_v2_frontier_budget_reward_does_not_become_success(tmp_path):
    ds=source(tmp_path,P)
    samples=[]
    for i in range(8):
        s=convert(v2result(i=i,budget=True,reward=0),i)
        for x in s:x.metadata['frontier_sampling']={'task_id':'app:0','selection_sequence':0}
        samples.extend(s)
    ds._selection_sequence=1
    ds.update_from_rollout(samples,[0.]*len(samples))
    assert ds.frontier_sampler.task_stats['app:0']['ema_success_rate']==pytest.approx(.4)
    assert ds.frontier_sampler.task_stats['app:0']['count']==1
    ds.save(0)
    dst=source(tmp_path,P);dst.load(0)
    assert dst._outcome_policy()==P


def test_prompt_parser_contract_unchanged():
    # GUI execution-error feedback is intentionally added in this release.
    # Keep pinning the system prompt/tool schema and parser rather than rejecting
    # every unrelated change anywhere in the entire Hybrid agent file.
    import ast
    r=Path(__file__).resolve().parents[1]/'3rd_party/Custom-OSWorld-Verified/mm_agents'
    assert hashlib.sha256((r/'mage_gui_agent.py').read_bytes()).hexdigest()=='af34becb59cc37929d7335420b20688b41b00bafd6f81fdfe02edc0ac5ed9b30'
    expected={'system_prompt': 'f28f0309e4c0750bf96a628b9d5e185e73cb6fe91b68a8954e576d1a147e8404', 'parse_response': 'c83994bc35dce0aaf0cb38f7902c4ac0a89ca2b061bf8627b9488708b1f1b08b'}
    nodes={}
    for n in ast.walk(ast.parse((r/'mage_hybrid_agent.py').read_text())):
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MAGE_HYBRID_SYSTEM_PROMPT' for t in n.targets):nodes['system_prompt']=n
        if isinstance(n,ast.FunctionDef) and n.name=='parse_response':nodes['parse_response']=n
    assert {k:hashlib.sha256(ast.dump(v,include_attributes=False).encode()).hexdigest() for k,v in nodes.items()}==expected


def run_runtime(tmp_path,monkeypatch,predictions,*,max_steps=50,observation_fail_at50=False,step_raises=False):
    """Real production loop, fake agent/environment/metadata transport only."""
    import sys,threading
    from types import ModuleType
    from slime_cua.polar import osworld_runtime as rt
    seen=SimpleNamespace(predictions=0,metadata={},actions=[],instructions=[])
    class Agent:
        def __init__(self,**kw):
            self.responses=[];self.tool_names=[];self.last_parsed_tool_name=None
        def reset(self,logger):pass
        def bootstrap_guest(self,env,**kw):return {}
        def predict(self,instruction,obs):
            response,actions=predictions[seen.predictions]
            seen.predictions+=1;seen.instructions.append(instruction)
            self.last_parsed_tool_name='bash' if actions and isinstance(actions[0],dict) else 'computer_use'
            self.responses.append(response);self.tool_names.append(self.last_parsed_tool_name)
            return response,actions
        def execute_bash_actions(self,controller,actions,*,timeout):
            return [{'status':'success','returncode':0,'output':''} for _ in actions]
    pkg=ModuleType('mm_agents');pkg.__path__=[];mod=ModuleType('mm_agents.mage_hybrid_agent');mod.MAGEHybridAgent=Agent
    monkeypatch.setitem(sys.modules,'mm_agents',pkg);monkeypatch.setitem(sys.modules,'mm_agents.mage_hybrid_agent',mod)
    monkeypatch.setattr(rt,'_bind_openai_credentials',lambda *a,**kw:None)
    monkeypatch.setattr(rt,'_screenshot_ok',lambda obs:not(observation_fail_at50 and seen.predictions==49))
    monkeypatch.setattr(rt,'_write_screenshot',lambda *a,**kw:None)
    monkeypatch.setattr(rt,'_attach_last_generate_runtime_timing',lambda *a,**kw:None)
    def metadata(agent,delta,**kw):seen.metadata.setdefault(seen.predictions-1,{}).update(delta)
    monkeypatch.setattr(rt,'_attach_last_generate_metadata',metadata)
    runtime=object.__new__(rt.OSWorldRuntime)
    runtime.kwargs={'agent_type':'mage_hybrid','max_steps':max_steps,'initial_wait_seconds':0,'obs_retry_sleep_seconds':0}
    runtime.task_config={'id':'test-task','instruction':'Unchanged task prompt'}
    runtime.session_id='cpu-test';runtime.session_dir=tmp_path;runtime.artifacts_dir=tmp_path/'artifacts'
    runtime._cancel_event=threading.Event();runtime._ensure_osworld_on_path=lambda:None
    runtime._check_agent_deadline=lambda:None;runtime._current_agent_deadline=lambda:None
    def step(action,*a,**kw):
        if step_raises and action=='FAIL':raise RuntimeError('executor failure')
        seen.actions.append(action);return {'screenshot':b'unused'},0.,action in ['DONE','FAIL'],{}
    runtime.env_obj=SimpleNamespace(reset=lambda **kw:None,_get_obs=lambda:{'screenshot':b'unused'},
        step=step,controller=object(),_step_no=0,action_history=[],is_environment_used=False)
    if step_raises:
        with pytest.raises(RuntimeError,match='executor failure'):runtime._run_agent_loop_sync({})
        return seen,None
    summary=runtime._run_agent_loop_sync({})
    return seen,summary


@pytest.mark.parametrize('turn',[49,50])
def test_actual_loop_attests_declared_and_executed_failure_without_prompt_change(tmp_path,monkeypatch,turn):
    normal=GOOD.replace('"terminate","status":"failure"','"screenshot"')
    predictions=[(normal,['import time'])]*(turn-1)+[(GOOD,['FAIL'])]
    seen,summary=run_runtime(tmp_path,monkeypatch,predictions,max_steps=50)
    assert summary['steps']==turn and summary['end_reason']=='model_done'
    tm=seen.metadata[turn-1]
    assert tm['terminal_fail_executed'] and tm['terminal_failure_single_valid']
    assert tm['format_step_index']==turn-1 and tm['runtime_reached_step']==turn
    assert all(x=='Unchanged task prompt' for x in seen.instructions)
    if turn==50:assert seen.metadata[48]['runtime_reached_step']==50


def test_actual_loop_reached50_without_new_response_is_preserved(tmp_path,monkeypatch):
    normal=GOOD.replace('"terminate","status":"failure"','"screenshot"')
    seen,summary=run_runtime(tmp_path,monkeypatch,[(normal,['import time'])]*50,observation_fail_at50=True)
    assert summary['steps']==50 and summary['end_reason']=='observation_error'
    assert seen.predictions==49 and seen.metadata[48]['runtime_reached_step']==50
    assert not seen.metadata[48]['terminal_failure_declared']


def test_actual_loop_execute_failure_does_not_claim_successful_fail_receipt(tmp_path,monkeypatch):
    seen,_=run_runtime(tmp_path,monkeypatch,[(GOOD,['FAIL'])],max_steps=1,step_raises=True)
    assert seen.metadata[0]['terminal_failure_single_valid']
    assert not seen.metadata[0]['terminal_fail_executed']


@pytest.mark.parametrize('ack',[{'ok':False,'session_id':'ses','completion_id':'c'},
    {'ok':True,'session_id':'other','completion_id':'c'},
    {'ok':True,'session_id':'ses','completion_id':'other'},None])
def test_learning_metadata_requires_identity_ack_even_http200(monkeypatch,ack):
    from slime_cua.polar import qwen3vl_generate_client as m
    client=m.Qwen3VLGenerateClient(base_url='http://unused/v1',api_key='ses',processor_model_name='none',max_tokens=1)
    monkeypatch.setattr(m.requests,'post',lambda *a,**kw:SimpleNamespace(ok=True,json=lambda:ack))
    with pytest.raises(RuntimeError,match='identity'):client.update_completion_metadata('c',{},require_ack=True)


@pytest.mark.parametrize('mode',['ok','404','timeout'])
def test_learning_metadata_bounded_grace_not_silently_swallowed_on_expiry(monkeypatch,mode):
    from slime_cua.polar import qwen3vl_generate_client as m
    client=m.Qwen3VLGenerateClient(base_url='http://unused/v1',api_key='ses',processor_model_name='none',max_tokens=1,deadline_fn=lambda:0)
    called=[]
    def post(*a,**kw):
        called.append(kw['timeout'])
        if mode=='timeout':raise m.requests.exceptions.Timeout()
        return SimpleNamespace(ok=mode=='ok',status_code=200 if mode=='ok' else 404,text='',json=lambda:{'ok':True,'session_id':'ses','completion_id':'c'})
    monkeypatch.setattr(m.requests,'post',post)
    if mode=='ok':client.update_completion_metadata('c',{},require_ack=True)
    else:
        with pytest.raises((RuntimeError,m.GenerateDeadlineExceeded)):client.update_completion_metadata('c',{},require_ack=True)
    assert called==[3.]


def test_request_capture_unreceived_stop_retains_budget_count_without_training():
    r=v2result(budget=True)
    t=r.trajectory.traces[-1]
    t.metadata.update(terminal_response_received=False,terminal_failure_declared=False,
        terminal_failure_single_valid=False,terminal_fail_executed=False)
    for k in ['format_runtime_contract','format_parse_status','format_broken','format_input_observation_valid']:
        t.metadata.pop(k,None)
    # A naked JSON may be a stored model output, but never a legal-format reward.
    t.response_messages=[{'role':'assistant','content':'{"name":"computer_use","arguments":{"action":"terminate","status":"failure"}}'}]
    ss=convert(r)
    assert not any(any(s.loss_mask) for s in ss)
    o=sample_outcome(ss[0]);assert not o['training_eligible']
    m=outcome_metrics(ss);assert m['polar/step_budget/reached_50_episodes']==1
    assert m['polar/step_budget/infeasible_rate']==1 and m['polar/step_budget/rewarded_episodes']==0
    # Unparsed orphan response must not be invented as a format-broken attempt.
    assert m['polar/format/normal_generation_attempt_count']==2


def test_metadata_only_context_does_not_change_model_payload(monkeypatch):
    from slime_cua.polar import qwen3vl_generate_client as m
    messages=[{'role':'user','content':'Unchanged prompt'}];bodies=[]
    def post(payload):
        bodies.append(copy.deepcopy(payload))
        return {'text':GOOD,'meta_info':{'output_token_logprobs':[[-.3,3,'x']]},'output_ids':[3]}
    client=m.Qwen3VLGenerateClient(base_url='http://unused/v1',api_key='ses',processor_model_name='none',max_tokens=1)
    monkeypatch.setattr(client,'_render_prompt',lambda x:json.dumps(x))
    monkeypatch.setattr(client,'_post_generate',post)
    client.generate(messages,'model')
    client.metadata_extra.update(terminal_turn_contract=2,runtime_reached_step=50)
    client.generate(messages,'model')
    for field in ['text','messages','sampling_params','image_data','return_logprob']:
        assert bodies[0].get(field)==bodies[1].get(field)
    assert bodies[1]['metadata']['runtime_reached_step']==50


def test_naked_json_failure_counts_but_is_not_legal_reward():
    text='{"name":"computer_use","arguments":{"action":"terminate","status":"failure"}}'
    parse=_classify_mage_hybrid_parse(text,['FAIL'])
    m=_terminal_turn_evidence(text,['FAIL'],parse,step_index=49,max_steps=50)
    assert m['terminal_failure_declared'] and not m['terminal_failure_single_valid']


def test_real_gateway_completed_result_without_end_reason_gets_budget_reward():
    r=v2result(budget=True);r.trajectory.metadata.pop('end_reason')
    ss=convert(r);assert sample_outcome(ss[0])['kind']=='budget_failure'
    assert all(s.reward['training_reward']==.5 for s in ss)
    assert [sum(s.loss_mask) for s in ss]==[0,0,2]


def test_contradictory_budget_receipt_is_not_silently_accepted():
    r=v2result(budget=True);r.trajectory.metadata['end_reason']='max_steps'
    with pytest.raises(OutcomeContractError,match='contradicts'):convert(r)
