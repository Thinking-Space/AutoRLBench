"""Unified Hybrid validation/retry contracts; CPU only, no serving/model/guest."""
import asyncio
import copy
import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_osworld_runtime_defaults import run_loop, BAD, GOOD
from test_osworld_runtime_end_reason import _runtime_with_summary
from test_format_failure_policy import result, args, convert
from slime_cua.polar.osworld_runtime import _format_retry_budget, _classify_mage_parse
from slime_cua.polar.osworld_harness import OSWorldHarness
from slime_bridge.outcome import (
    POLICY, TERMINAL_TURN_POLICY, BUDGET_SPLIT_POLICY,
    classify_session, outcome_metrics, OutcomeContractError,
)
from slime_bridge.adapter import session_result_to_samples
from slime_bridge.reward_post_process import post_process_rewards


@pytest.mark.parametrize('env,kwargs,expected', [
    ({}, {}, 2),
    ({}, {'format_error_retries': 0}, 0),
    ({}, {'format_error_retries': 3}, 3),
    ({}, {'empty_action_retries': 1}, 1),
    ({}, {'format_error_retries': 2, 'empty_action_retries': 2}, 2),
    ({'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES': '0'}, {'format_error_retries': 2}, 0),
    ({'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES': '0'}, {'empty_action_retries': 2}, 0),
    ({'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES': '2'}, {'empty_action_retries': 2}, 2),
    ({'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES': ' ', 'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES': ''}, {'format_error_retries': None}, 2),
])
def test_alias_resolution_and_explicit_zero(env, kwargs, expected):
    assert _format_retry_budget(env, kwargs) == expected


@pytest.mark.parametrize('env,kwargs', [
    ({}, {'format_error_retries': 2, 'empty_action_retries': 0}),
    ({'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES': '2', 'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES': '0'}, {}),
    ({'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES': '2'}, {'empty_action_retries': 0}),
    ({'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES': '0'}, {'format_error_retries': 2}),
])
def test_conflicting_aliases_fail_before_any_agent_prediction(tmp_path, monkeypatch, env, kwargs):
    with pytest.raises(ValueError, match='conflicting'):
        run_loop(tmp_path, monkeypatch, [(GOOD, [{'action_type':'bash','command':'true'}])], env=env, kwargs=kwargs)


@pytest.mark.parametrize('value', [-1, True, False, 1.5, 'bad', '-1'])
def test_invalid_retry_budget_is_rejected(value):
    with pytest.raises(ValueError, match='nonnegative integer'):
        _format_retry_budget({}, {'format_error_retries': value})


def harness(settings):
    # Only invokes the real config-to-ExecInput method, no harness process.
    return OSWorldHarness.run_steps(SimpleNamespace(settings=settings, model_name='test'), 'inspect')[0]


@pytest.mark.parametrize('setting', ['format_error_retries', 'empty_action_retries'])
def test_harness_alias_reaches_actual_runtime(tmp_path, monkeypatch, setting):
    inp = harness({'agent_type':'mage_hybrid', setting:1, 'max_steps':1, 'initial_wait_seconds':0})
    expected_key = 'SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES' if setting.startswith('format') else 'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES'
    assert inp.env[expected_key] == '1'
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(BAD, [])], env=inp.env)
    assert seen.predictions == 2 and summary['end_reason'] == 'format_error'
    assert all(not any(k.startswith('empty_action') for k in m) for m in seen.metadata)


def test_harness_conflicting_aliases_fail():
    with pytest.raises(ValueError, match='conflicting'):
        harness({'agent_type':'mage_hybrid', 'format_error_retries':2, 'empty_action_retries':0})


def test_canonical_setting_emits_only_new_environment_key():
    env = harness({'agent_type':'hybrid', 'format_error_retries':2}).env
    assert env['SLIME_CUA_OSWORLD_FORMAT_ERROR_RETRIES'] == '2'
    assert 'SLIME_CUA_OSWORLD_EMPTY_ACTION_RETRIES' not in env


def test_other_agent_keeps_old_acceptance_and_event_names(tmp_path, monkeypatch):
    # A format-broken response with usable actions still executes for legacy MAGE.
    response = GOOD.replace('Action: run true\n', '')
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(response, ['WAIT'])], kwargs={'agent_type':'mage'})
    assert seen.predictions == 1 and seen.computer_actions == ['WAIT']
    assert seen.metadata[0]['format_broken'] is True
    assert 'format_validation_contract' not in seen.metadata[0]
    assert summary['empty_action_resamples'] == 0
    assert 'format_error_resamples' not in summary
    assert _classify_mage_parse(GOOD, [])['format_parse_status'] != 'action_parse_error'


def test_other_agent_does_not_silently_accept_hybrid_setting():
    with pytest.raises(ValueError, match='only by MAGE Hybrid'):
        harness({'agent_type':'qwen3vl', 'format_error_retries':2})


@pytest.mark.parametrize('response', [
    GOOD.replace('<think>inspect</think>\n', ''),
    GOOD.replace('Action: run true\n', ''),
    GOOD + '\n<tool_call>{broken}</tool_call>',
])
def test_real_parser_nonempty_broken_actions_never_execute(tmp_path, monkeypatch, response):
    # Import the actual parser before run_loop installs only its fake predict I/O.
    import sys
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'3rd_party/Custom-OSWorld-Verified'))
    from mm_agents.mage_hybrid_agent import MAGEHybridAgent
    parser = object.__new__(MAGEHybridAgent)
    parser.logger = logging.getLogger('format-retry-cpu-test')
    assert len(parser.parse_response(response)[1]) == 1
    seen, runtime, summary = run_loop(tmp_path, monkeypatch, [(response, [])], parser=parser)
    assert seen.predictions == 3 and not seen.timeouts and not seen.computer_actions
    assert runtime.env_obj.action_history == [] and summary['end_reason'] == 'format_error'
    assert all(m['format_action_count'] == 1 and m['format_accepted_action_count'] == 0 for m in seen.metadata)


def test_rejected_parsed_action_then_valid_retry_executes_once(tmp_path, monkeypatch):
    bad = GOOD.replace('Action: run true\n', '')
    acts = [{'action_type':'bash','command':'true'}]
    seen, runtime, summary = run_loop(tmp_path, monkeypatch, [(bad,acts), (GOOD,acts)])
    assert seen.predictions == 2 and seen.timeouts == [180]
    assert runtime.env_obj.action_history == acts
    assert seen.agent.responses == [GOOD] and seen.history_before == [[],[]]
    assert summary['format_error_recovered_steps'] == 1
    assert seen.metadata[0]['format_action_count'] == 1
    assert seen.metadata[0]['format_error_discarded'] is True
    assert seen.metadata[-1]['format_accepted_action_count'] == 1


@pytest.mark.parametrize('status,action', [('success','DONE'), ('failure','FAIL')])
def test_valid_terminal_action_is_not_a_format_error(tmp_path, monkeypatch, status, action):
    response='<think>done</think>\nAction: finish\n<tool_call>'+json.dumps({'name':'computer_use','arguments':{'action':'terminate','status':status}})+'</tool_call>'
    seen, _, summary = run_loop(tmp_path, monkeypatch, [(response,[action])])
    assert seen.predictions == 1 and seen.computer_actions == [action]
    assert summary['end_reason'] == 'model_done' and summary['format_error_resamples'] == 0
    assert seen.metadata[0]['format_broken'] is False


def new_result(parsed=1, n=3):
    r = result(n=n)
    r.trajectory.metadata['end_reason'] = 'format_error'
    for j,t in enumerate(r.trajectory.traces):
        t.metadata.update(agent_type='mage_hybrid', format_validation_contract=1,
            format_parse_status='missing_action_line', format_broken=True,
            format_action_count=parsed, format_accepted_action_count=0,
            format_attempt_index=j, format_error_retry_budget=n-1,
            format_error_discarded=j<n-1, format_error_exhausted=j==n-1,
            terminal_fail_executed=False)
        for k in list(t.metadata):
            if k.startswith('empty_action'):del t.metadata[k]
        t.loss_mask=[0,0,0]
        # Budget-V2/V3 require these existing independent provenance fields.
        t.metadata.update(terminal_turn_contract=2, runtime_max_steps=50,
            runtime_reached_step=1, format_step_index=0, terminal_response_received=True,
            terminal_failure_declared=False, terminal_failure_single_valid=False)
    return r


@pytest.mark.parametrize('policy', [POLICY, TERMINAL_TURN_POLICY, BUDGET_SPLIT_POLICY])
@pytest.mark.parametrize('parsed', [0, 1, 3])
def test_new_terminal_format_error_keeps_reward_and_policy_mask_rules(policy, parsed):
    r = new_result(parsed);before=r.model_dump()
    ss=session_result_to_samples(r,0,trajectory_index=0,model_failure_policy=policy)
    assert r.model_dump()==before
    assert all(s.reward['training_reward']==-.2 and s.metadata['polar']['outcome']['frontier_success']==0 for s in ss)
    assert all(s.metadata['polar']['outcome']['kind']=='model_format_failure' for s in ss)
    expected=[[1,0,1]]*3 if policy==POLICY else [[0,0,0],[0,0,0],[1,0,1]]
    assert [s.loss_mask for s in ss]==expected
    raw,adv=post_process_rewards(args(polar_model_failure_policy=policy),ss)
    assert raw==[0.]*3 and adv==[0.]*3  # one eligible episode, no invented PG


@pytest.mark.parametrize('patch', [
    {'format_validation_contract':None}, {'format_validation_contract':True},
    {'agent_type':'qwen3vl'}, {'format_error_exhausted':False},
    {'format_error_discarded':True}, {'format_error_discarded':None},
    {'format_accepted_action_count':1}, {'format_accepted_action_count':False},
    {'format_action_count':-1}, {'format_action_count':True},
    {'format_error_retry_budget':1}, {'format_error_retry_budget':True},
    {'format_attempt_index':0}, {'terminal_fail_executed':True},
    {'terminal_fail_executed':None}, {'format_broken':False},
    {'format_input_observation_valid':False}, {'format_parse_status':'unknown'},
])
def test_new_terminal_receipt_must_prove_validation_rejection_and_exhaustion(patch):
    r=new_result();r.trajectory.traces[-1].metadata.update(patch)
    out=classify_session(r,penalty=-.2,success_threshold=.8)
    assert out['kind']=='unknown_error' and out['training_eligible'] is False


def test_new_receipt_cannot_fall_back_to_legacy_action_count_gate():
    r=new_result(parsed=0);r.trajectory.metadata['end_reason']='empty_actions'
    r.trajectory.traces[-1].metadata['empty_action_exhausted']=True
    assert classify_session(r,penalty=-.2,success_threshold=.8)['training_eligible'] is False


@pytest.mark.parametrize('failure', ['timeout','observation','evaluation','aborted'])
def test_infrastructure_failure_does_not_turn_into_format_penalty(failure):
    r=new_result()
    if failure=='timeout':r.status='TIMEOUT'
    elif failure=='observation':r.trajectory.metadata['end_reason']='observation_error'
    elif failure=='evaluation':r.trajectory.metadata['evaluation']['error']='failed'
    else:r.trajectory.traces[-1].finish_reason='abort'
    out=classify_session(r,penalty=-.2,success_threshold=.8)
    assert not out['training_eligible'] and out['training_reward'] is None


def test_rejected_nonempty_attempts_are_not_false_recoveries():
    r=new_result();r.trajectory.traces[-1].metadata['format_error_resamples']=2
    ss=session_result_to_samples(r,0,trajectory_index=0,model_failure_policy=POLICY)
    m=outcome_metrics(ss)
    assert m['polar/format/retried_step_count']==1
    assert m['polar/format/recovered_step_count']==0
    assert m['polar/format/recovery_fraction']==0
    assert not any('empty_action' in k for k in m)


def test_new_recovery_metrics_count_only_accepted_retry():
    r=new_result();r.status=r.trajectory.status='COMPLETED';r.error=r.trajectory.error=None
    r.trajectory.metadata['end_reason']='max_steps'
    t=r.trajectory.traces[-1];t.loss_mask=[1,0,1]
    t.metadata.update(format_parse_status='ok',format_broken=False,format_error_exhausted=False,
                      format_accepted_action_count=1,format_error_resamples=2)
    ss=session_result_to_samples(r,0,trajectory_index=0,model_failure_policy=POLICY)
    assert [s.loss_mask for s in ss]==[[0,0,0],[0,0,0],[1,0,1]]
    m=outcome_metrics(ss)
    assert m['polar/format/recovered_step_count']==1 and m['polar/format/recovery_fraction']==1


def test_new_failure_exec_status_and_end_reason_reach_gateway(tmp_path):
    from polar.gateway.node import GatewayNodeManager
    from polar.runtime.models import ExecInput
    runtime=_runtime_with_summary({'steps':1,'end_reason':'format_error','format_error_resamples':2})
    returned=asyncio.run(runtime._run_agent_exec({},timeout_sec=None))
    assert returned.return_code==1
    assert returned.stderr=='end_reason=format_error steps=1 format_error_resamples=2 session=sk-test'
    class FailedRuntime:
        async def exec(self,*args,**kwargs):return returned
    manager=object.__new__(GatewayNodeManager)
    manager._remaining_deadline=lambda *_:30.
    manager._write_exec_log=lambda *a,**k:None
    manager._step_metadata=lambda *_:{'step_index':0}
    async def invoke():
        return await manager._run_exec_inputs(FailedRuntime(),[ExecInput(command='test')],{},
            SimpleNamespace(session_dir=tmp_path,cancel_requested=False),deadline=None,timeout_source='agent_exec_timeout')
    result_=asyncio.run(invoke())
    assert result_.status=='failed' and result_.metadata['end_reason']=='format_error'


def test_current_template_uses_new_key_for_both_runtime_and_harness():
    import re,yaml
    root=Path(__file__).resolve().parents[1]
    source=(root/'configs/polar/osworld_scalecua_mage_hybrid_slime_grpo.yaml').read_text()
    # Render only to parse/inspect structure, never execute the production launcher.
    text=re.sub(r'\$\{([^}]+)\}',lambda m:'2' if m[1]=='OSWORLD_FORMAT_ERROR_RETRIES' else '0',source)
    cfg=yaml.safe_load(text)['polar_task_template']
    assert cfg['runtime']['kwargs']['format_error_retries']==2
    assert cfg['agent']['settings']['format_error_retries']==2
    assert 'empty_action_retries' not in source
    launch=(root/'scripts/polar/run_osworld_slime_grpo.sh').read_text()
    assert 'export OSWORLD_FORMAT_ERROR_RETRIES="${OSWORLD_FORMAT_ERROR_RETRIES:-2}"' in launch
    assert 'TEMPLATE_VARS+=" \\${OSWORLD_FORMAT_ERROR_RETRIES}"' in launch


def test_artifact_reader_filters_new_and_historical_discarded_attempts(tmp_path):
    root=Path(__file__).resolve().parents[1]
    path=root/'scripts/osworld/reconstruct_polar_osworld_artifacts.py'
    spec=importlib.util.spec_from_file_location('format_retry_reconstruct',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'metadata':{'empty_action_discarded':True}}, {'metadata':{'format_error_discarded':True}}, {'metadata':{}}]
    source=tmp_path/'source.json';source.write_text(json.dumps({'session_id':'test','trajectory':{'traces':rows}}))
    out=module.reconstruct(source,tmp_path/'out')
    assert out['format_error_discarded_traces']==2
    assert not any('empty_action' in k for k in out)


def test_actual_hybrid_predict_rollback_preserves_same_prompt_and_bash_output(monkeypatch):
    from slime_cua.polar.osworld_runtime import _snapshot_agent_step_state, _restore_agent_step_state
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'3rd_party/Custom-OSWorld-Verified'))
    from mm_agents.mage_hybrid_agent import MAGEHybridAgent
    agent=object.__new__(MAGEHybridAgent)
    agent.logger=logging.getLogger('actual-predict-rollback')
    agent.model='not-loaded';agent.max_tokens=100;agent.top_p=1.;agent.temperature=.8
    agent.history_n=3;agent.images_to_keep=3;agent.max_steps=50
    agent.screen_width=1920;agent.screen_height=1080
    agent.responses=[GOOD];agent.actions=[[{'action_type':'bash','command':'true'}]]
    agent.action_summaries=['run true'];agent.step_inputs=[{'kind':'image','data':'unused'}]
    agent.tool_names=['bash'];agent.last_parsed_tool_name='bash'
    agent._pending_bash_output='original tool output';agent._has_pending_bash_output=True
    bad=GOOD.replace('Action: run true\n','');calls=[]
    def fake_llm(payload, model):
        calls.append(copy.deepcopy(payload))
        return bad if len(calls)==1 else GOOD
    agent.call_llm=fake_llm
    before=_snapshot_agent_step_state(agent)
    _,parsed=agent.predict('instruction', {})
    assert len(parsed)==1 and agent._has_pending_bash_output is False
    _restore_agent_step_state(agent,before)
    assert agent._pending_bash_output=='original tool output' and agent._has_pending_bash_output is True
    assert agent.responses==[GOOD]
    agent.predict('instruction',{})
    assert calls[0]==calls[1]  # Same prompt, parameters, tool output and GUI step.


@pytest.mark.parametrize('exc', [RuntimeError('parser implementation error'), TimeoutError('generation deadline')])
def test_predict_exceptions_are_not_retried_as_format_failures(tmp_path, monkeypatch, exc):
    class RaisingParser:
        calls=0
        def parse_response(self,response):
            self.calls+=1
            raise exc
    parser=RaisingParser()
    with pytest.raises(type(exc),match=str(exc)):
        run_loop(tmp_path,monkeypatch,[(GOOD,[])],parser=parser)
    assert parser.calls==1


@pytest.mark.parametrize('recovers', [False,True])
def test_actual_runtime_metadata_builder_and_v3_outcome_close_the_loop(tmp_path,monkeypatch,recovers):
    from test_osworld_vlm_builder import _completion
    from polar.trajectory.models import CompletionSession
    from slime_cua.polar.osworld_vlm_builder import OSWorldVLMBuilder
    # This is a token-only fixture with synthetic IDs, not a processor parity
    # test. Do not claim its [1,2] IDs were produced by the real HF tokenizer.
    monkeypatch.delenv('SLIME_BRIDGE_PROCESSOR_MODEL',raising=False)
    monkeypatch.setenv('SLIME_BRIDGE_MM_PRODUCER_MODE','full')
    bad=GOOD.replace('Action: run true\n','');acts=[{'action_type':'bash','command':'true'}]
    texts=[bad,bad,GOOD if recovers else bad]
    seen,_,summary=run_loop(tmp_path,monkeypatch,[(text,acts) for text in texts])
    completions=[]
    for i,(text,meta) in enumerate(zip(texts,seen.metadata,strict=True)):
        c=_completion(broken=meta['format_broken']);c.completion_id=f'completion-{i}'
        c.metadata.pop('processor_model_name',None)
        c.original_request.pop('image_data',None)
        c.request['messages']=c.original_request['messages']=[{'role':'user','content':'inspect'}]
        c.response['choices'][0]['message']['content']=text
        c.metadata.update(meta);completions.append(c)
    trajectory=asyncio.run(OSWorldVLMBuilder().build(CompletionSession(session_id='ses-0',completions=completions)))
    r=result('completed' if recovers else 'model',n=3)
    trajectory.status=r.status;trajectory.error=r.error
    trajectory.metadata.update(end_reason=summary['end_reason'],evaluation={'outcome_reward':0.})
    for t in trajectory.traces:t.reward=0.
    r.trajectory=trajectory
    ss=session_result_to_samples(r,0,trajectory_index=0,model_failure_policy=BUDGET_SPLIT_POLICY)
    assert [s.loss_mask for s in ss]==[[0,0],[0,0],[1,1]]
    assert all(s.reward['training_reward']==(0. if recovers else -.2) for s in ss)
    metrics=outcome_metrics(ss)
    assert metrics['polar/format/recovered_step_count']==int(recovers)
    assert metrics['polar/outcome/frontier_eligible_count']==1
    if not recovers:assert metrics['polar/outcome/model_format_failure/episodes']==1


def test_existing_gateway_legacy_error_regression_without_optional_pytest_asyncio(tmp_path):
    root=Path(__file__).resolve().parents[1]
    path=root/'3rd_party/ProRL-Agent-Server/tests/gateway/test_node_exec_error_metadata.py'
    spec=importlib.util.spec_from_file_location('legacy_gateway_exec_error_regression',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    asyncio.run(module.test_exec_failure_preserves_stderr_detail_and_end_reason(tmp_path))
