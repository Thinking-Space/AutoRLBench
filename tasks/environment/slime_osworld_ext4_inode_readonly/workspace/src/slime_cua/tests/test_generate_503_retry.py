"""HTTP503 has an opt-in additional retry budget; other retries stay legacy."""
from types import SimpleNamespace
import ast
from pathlib import Path
import threading
import pytest
import requests
import slime_cua.polar.qwen3vl_generate_client as mod


def client(**kw):
    return mod.Qwen3VLGenerateClient(base_url='http://example/v1',api_key='sid',processor_model_name='unused',max_tokens=32,**kw)


def scenario(monkeypatch, values, **kw):
    c=client(**kw);calls=[];sleeps=[];seq=iter(values)
    def post(*a,**k):
        calls.append(dict(k['json']))
        x=next(seq)
        if isinstance(x,Exception): raise x
        return SimpleNamespace(ok=x==200,status_code=x,text='error',json=lambda:{'text':'ok'})
    monkeypatch.setattr(mod.requests,'post',post)
    monkeypatch.setattr(c,'_sleep_or_raise',sleeps.append)
    return c,calls,sleeps


def test_eight_retries_then_success(monkeypatch):
    c,calls,sleeps=scenario(monkeypatch,[503]*8+[200],max_503_retries=8)
    assert c._post_generate({'text':'fixed'})=={'text':'ok'}
    assert len(calls)==9 and sleeps==[10.0]*8
    assert all(x['text']=='fixed' for x in calls)


def test_eight_retries_exhausted(monkeypatch):
    c,calls,sleeps=scenario(monkeypatch,[503]*9,max_503_retries=8)
    with pytest.raises(RuntimeError,match='after 9 attempts'):c._post_generate({})
    assert len(calls)==9 and sleeps==[10.0]*8


@pytest.mark.parametrize('kw,n,delays',[({},2,[1.5]),({'max_503_retries':0},1,[]),({'max_503_retries':1,'retry_503_interval_seconds':3},2,[3.0])])
def test_legacy_and_zero(monkeypatch,kw,n,delays):
    c,calls,sleeps=scenario(monkeypatch,[503]*n,**kw)
    with pytest.raises(RuntimeError):c._post_generate({})
    assert len(calls)==n and sleeps==delays


@pytest.mark.parametrize('failure',[500,502,requests.ConnectionError('offline')])
def test_non503_unchanged(monkeypatch,failure):
    c,calls,sleeps=scenario(monkeypatch,[failure]*2,max_503_retries=8)
    with pytest.raises(RuntimeError,match='after 2 attempts'):c._post_generate({})
    assert len(calls)==2 and sleeps==[1.5]


@pytest.mark.parametrize('failure',[404,408,409,499,504,requests.Timeout('slow')])
def test_deadline_status_not_retried(monkeypatch,failure):
    c,calls,sleeps=scenario(monkeypatch,[failure],max_503_retries=8)
    with pytest.raises(mod.GenerateDeadlineExceeded):c._post_generate({})
    assert len(calls)==1 and not sleeps


def test_mixed_errors_bounded(monkeypatch):
    c,calls,sleeps=scenario(monkeypatch,[503]*4+[500]+[503]*4+[500],max_503_retries=8)
    with pytest.raises(RuntimeError,match='after 10 attempts'):c._post_generate({})
    assert len(calls)==10 and sleeps==[10.0]*4+[1.5]+[10.0]*4


def test_cancel_during_sleep(monkeypatch):
    event=threading.Event();c=client(max_503_retries=8,cancel_event=event)
    monkeypatch.setattr(mod.requests,'post',lambda *a,**k:SimpleNamespace(ok=False,status_code=503,text='busy'))
    monkeypatch.setattr(event,'wait',lambda _:True)
    with pytest.raises(mod.GenerateDeadlineExceeded,match='cancelled'):c._post_generate({})


def test_deadline_insufficient_for_retry(monkeypatch):
    monkeypatch.setattr(mod.time,'monotonic',lambda:100)
    c,calls,sleeps=scenario(monkeypatch,[503],max_503_retries=8,deadline_fn=lambda:110)
    with pytest.raises(mod.GenerateDeadlineExceeded,match='cannot accommodate'):c._post_generate({})
    assert len(calls)==1 and not sleeps


def test_deadline_expired_after_retry_sleep(monkeypatch):
    clock=[100];monkeypatch.setattr(mod.time,'monotonic',lambda:clock[0])
    c,calls,sleeps=scenario(monkeypatch,[503],max_503_retries=8,deadline_fn=lambda:120)
    monkeypatch.setattr(c,'_sleep_or_raise',lambda _:clock.__setitem__(0,130))
    with pytest.raises(mod.GenerateDeadlineExceeded,match='expired'):c._post_generate({})
    assert len(calls)==1


@pytest.mark.parametrize('kw',[{'max_503_retries':-1},{'retry_503_interval_seconds':-1},{'retry_503_interval_seconds':float('inf')},{'retry_503_interval_seconds':float('nan')}])
def test_invalid_retry_values(kw):
    with pytest.raises(ValueError):client(**kw)


def test_runtime_branches_pass_new_options():
    source=Path(mod.__file__).with_name('osworld_runtime.py').read_text();tree=ast.parse(source)
    binds=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_bind_openai_credentials']
    assert len(binds)==4
    for n in binds:assert {'generate_503_retries','generate_503_retry_interval_seconds'} <= {k.arg for k in n.keywords}


def test_actual_bound_client(monkeypatch):
    from slime_cua.polar.osworld_runtime import _bind_openai_credentials
    import logging
    agent=SimpleNamespace()
    monkeypatch.setattr(mod.Qwen3VLGenerateClient,'generate',lambda self,*a:'OK')
    _bind_openai_credentials(agent,base_url='http://example/v1',api_key='sid',processor_model_name='unused',image_max_long_side=None,runtime_logger=logging.getLogger('test'),generate_503_retries=8,generate_503_retry_interval_seconds=10)
    assert agent._call_llm_openai([], 'model')=='OK'
    assert agent._slime_cua_generate_client.max_retries==2
    assert agent._slime_cua_generate_client.max_503_retries==8
    assert agent._slime_cua_generate_client.retry_503_interval_seconds==10


@pytest.mark.parametrize('settings,expected', [({},None),({'generate_503_retries':8},8),({'generate_503_retries':0},0)])
def test_harness_runtime_flow(tmp_path,monkeypatch,settings,expected):
    from slime_cua.polar.osworld_harness import OSWorldHarness
    from test_osworld_runtime_defaults import run_loop, GOOD
    env=OSWorldHarness.run_steps(SimpleNamespace(settings={'agent_type':'mage_hybrid','max_steps':1,'initial_wait_seconds':0,'sleep_after_execution':0,**settings},model_name='m'),'task')[0].env
    assert env['SLIME_CUA_OSWORLD_GENERATE_MAX_RETRIES']=='2'
    assert env['SLIME_CUA_OSWORLD_GENERATE_503_RETRIES']==('' if expected is None else str(expected))
    seen,_,_=run_loop(tmp_path,monkeypatch,[(GOOD,[{'action_type':'bash','command':'true'}])],env=env)
    assert seen.binds[0]['generate_503_retries']==expected
    assert seen.binds[0]['generate_503_retry_interval_seconds']==10.0


def test_harness_env_precedes_kwargs(tmp_path,monkeypatch):
    from test_osworld_runtime_defaults import run_loop,GOOD
    seen,_,_=run_loop(tmp_path,monkeypatch,[(GOOD,[{'action_type':'bash','command':'true'}])],kwargs={'generate_503_retries':8,'generate_503_retry_interval_seconds':10},env={'SLIME_CUA_OSWORLD_GENERATE_503_RETRIES':'0','SLIME_CUA_OSWORLD_GENERATE_503_RETRY_INTERVAL_SECONDS':'3'})
    assert seen.binds[0]['generate_503_retries']==0 and seen.binds[0]['generate_503_retry_interval_seconds']==3
