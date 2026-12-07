"""CPU-only contracts; AST loads exact production bodies without desktop imports."""
import ast
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any, Dict, Optional

import pytest
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OSW = ROOT/'3rd_party/Custom-OSWorld-Verified'


def ast_scope(path, names):
    body = []
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names:
            n.decorator_list = []
            body.append(n)
    scope = dict(globals())
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def controller():
    ns = ast_scope(OSW/'desktop_env/controllers/python.py', ['PythonController'])
    ns['logger'] = logging.getLogger('gui-cpu-test')
    c = ns['PythonController']('127.0.0.1', 1)
    return c, ns


def response(value, code=200):
    return SimpleNamespace(status_code=code, json=lambda: value)


def result(**changes):
    return {'status':'success','returncode':0,'gui_action_contract':1,
            'gui_action_timeout_seconds':30.0, **changes}


@pytest.mark.parametrize('reply', [
    response({},404), response({},302), response(result(),500),
    response({'status':'success','returncode':0}),
    response(result(status=[])), response(result(status={})),
    response(result(returncode=False)), response(result(returncode=1)),
    response(result(gui_action_contract=True)),
    response(result(gui_action_timeout_seconds=120)),
    requests.ReadTimeout(), requests.ConnectionError(), requests.ConnectTimeout(),
])
def test_gui_never_replays_and_fails_closed(monkeypatch, reply):
    c, ns = controller(); calls=[]
    def post(*a, **kw):
        calls.append((a,kw))
        if isinstance(reply, Exception): raise reply
        return reply
    monkeypatch.setattr(requests,'post',post)
    got=c.execute_gui_action('pass')
    assert len(calls)==1 and got['status']=='error' and got['execution_uncertain']
    a,kw=calls[0]
    assert a[0].endswith('/execute/gui') and kw['timeout']==(5.0,35.0)
    assert kw['allow_redirects'] is False
    assert c.retry_times==3 and c.retry_interval==5  # legacy/Bash untouched


def test_gui_success_and_explicit_timeout(monkeypatch):
    c, ns=controller();calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**kw:(calls.append(kw) or response(result(gui_action_timeout_seconds=60))))
    got=c.execute_gui_action('pass',60)
    assert got['status']=='success' and calls[0]['json']['gui_action_timeout_seconds']==60
    assert calls[0]['timeout']==(5.0,65.0)


@pytest.mark.parametrize('value',[0,-1,True,False,float('nan'),float('inf'),121,'bad'])
def test_invalid_gui_timeout_rejected_before_http(monkeypatch,value):
    c,ns=controller()
    monkeypatch.setattr(requests,'post',lambda *a,**kw:pytest.fail('must not submit'))
    with pytest.raises(ValueError):c.execute_gui_action('pass',value)


@pytest.mark.parametrize('setting,expected',[(None,2),('6',2),('2',2),('1',1),('0',1)])
def test_screenshot_cap_fixed_delay_and_none(monkeypatch,setting,expected):
    if setting is None:monkeypatch.delenv('OSWORLD_SCREENSHOT_RETRY_TIMES',raising=False)
    else:monkeypatch.setenv('OSWORLD_SCREENSHOT_RETRY_TIMES',setting)
    monkeypatch.setenv('OSWORLD_SCREENSHOT_RETRY_BASE','99')
    monkeypatch.setenv('OSWORLD_SCREENSHOT_RETRY_MAX','999')
    c,ns=controller();calls=[];sleeps=[]
    ns['time']=SimpleNamespace(time=lambda:0,sleep=sleeps.append)
    monkeypatch.setattr(requests,'get',lambda *a,**kw:(calls.append(kw) or SimpleNamespace(status_code=500)))
    assert c.get_screenshot() is None and len(calls)==expected
    assert sleeps==([12.0] if expected==2 else [])
    assert all(x['timeout']==15 for x in calls)


def test_screenshot_second_attempt_success(monkeypatch):
    monkeypatch.delenv('OSWORLD_SCREENSHOT_RETRY_TIMES',raising=False)
    c,ns=controller();calls=[];sleeps=[]
    ns['time']=SimpleNamespace(time=lambda:0,sleep=sleeps.append)
    good=SimpleNamespace(status_code=200,headers={'Content-Type':'image/png'},content=b'\x89PNG\r\n\x1a\nbody')
    def get(*a,**kw):
        calls.append(1)
        if len(calls)==1:raise requests.ReadTimeout()
        return good
    monkeypatch.setattr(requests,'get',get)
    assert c.get_screenshot()==good.content and len(calls)==2 and sleeps==[12.0]


def server_ns(data):
    ns=ast_scope(OSW/'desktop_env/server/main.py',['execute_gui_command','_cleanup_gui_process'])
    ns.update(request=SimpleNamespace(get_json=lambda **kw:data),jsonify=lambda d:d)
    return ns


@pytest.mark.parametrize('updates',[
    {'gui_action_timeout_seconds':0},{'gui_action_timeout_seconds':True},
    {'gui_action_timeout_seconds':float('nan')},{'gui_action_timeout_seconds':121},
    {'gui_action_timeout_seconds':'30'},{'gui_action_contract':True},
    {'gui_action_contract':None},{'command':['bash','-c','true']},{'shell':True},
])
def test_guest_validation_before_spawn(monkeypatch,updates):
    data={'command':['python','-c','pass'],'gui_action_contract':1,**updates}
    ns=server_ns(data);ns['subprocess']=SimpleNamespace(Popen=lambda *a,**kw:pytest.fail('must not spawn'))
    value,code=ns['execute_gui_command']()
    assert code==400


@pytest.mark.parametrize('command,code,expected',[('print("ok")',0,'success'),('raise SystemExit(7)',7,'error')])
def test_real_guest_cpu_process_returncode(command,code,expected):
    ns=server_ns({'command':['python','-c',command],'gui_action_contract':1})
    value,http=ns['execute_gui_command']()
    assert http==200 and value['returncode']==code and value['status']==expected
    assert value['gui_action_timeout_seconds']==30


def test_real_guest_timeout_kills_owned_group_only(tmp_path):
    child_pid=tmp_path/'child.pid'
    command=("import subprocess,sys,time; "
             "p=subprocess.Popen([sys.executable,'-S','-c','import time; time.sleep(20)']); "
             f"open({str(child_pid)!r},'w').write(str(p.pid)); time.sleep(20)")
    sentinel=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])
    try:
        # Give the synthetic Python parent time to spawn its child before the
        # timeout. A 250ms fixture can kill during interpreter startup and never
        # exercise descendant cleanup on a loaded host. Production stays30s.
        ns=server_ns({'command':['python','-c',command],'gui_action_contract':1,'gui_action_timeout_seconds':1.0})
        start=time.monotonic();value,http=ns['execute_gui_command']()
        assert time.monotonic()-start<4 and http==500
        assert value['timed_out'] and value['cleanup_complete'] and sentinel.poll() is None
        pid=int(child_pid.read_text());stat=Path(f'/proc/{pid}/stat')
        assert not stat.exists() or stat.read_text().split()[2]=='Z'
    finally:
        sentinel.terminate();sentinel.wait(timeout=3)


def test_guest_unexpected_communicate_error_cleans_process(monkeypatch):
    ns=server_ns({'command':['python','-c','import time;time.sleep(20)'],'gui_action_contract':1})
    real_popen=subprocess.Popen;owned=[]
    def popen(*a,**kw):
        p=real_popen(*a,**kw);owned.append(p)
        p.communicate=lambda **kw:(_ for _ in ()).throw(OSError('synthetic pipe error'))
        return p
    ns['subprocess']=SimpleNamespace(Popen=popen,PIPE=subprocess.PIPE,TimeoutExpired=subprocess.TimeoutExpired)
    value,http=ns['execute_gui_command']()
    assert http==500 and value['cleanup_complete'] and owned[0].poll() is not None



def desktop_step():
    path=OSW/'desktop_env/desktop_env.py'
    tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DesktopEnv')
    step=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    fix=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_fix_pyautogui_less_than_bug')
    ns=dict(globals());ns.update(logger=logging.getLogger('desktop-cpu-test'),re=__import__('re'))
    exec(compile(ast.Module(body=[fix,step],type_ignores=[]),str(path),'exec'),ns)
    ns['time']=SimpleNamespace(sleep=lambda _:None)
    return ns['step']


@pytest.mark.parametrize('failure',[False,True])
def test_real_desktop_gui_result_is_not_silently_lost(failure):
    calls=[];screens=[]
    ctl=SimpleNamespace(execute_gui_action=lambda cmd,timeout:(calls.append((cmd,timeout)) or result(status='error' if failure else 'success',returncode=1 if failure else 0)))
    env=SimpleNamespace(_step_no=0,_traj_no=0,action_history=[],is_environment_used=False,
        action_space='pyautogui',gui_action_timeout_seconds=30,controller=ctl,
        _get_obs=lambda:(screens.append(1) or {'screenshot':b'picture'}))
    obs,reward,done,info=desktop_step()(env,'pass',3,False)
    assert len(calls)==1 and not done and reward==0
    assert bool(info.get('gui_action_failed'))==failure
    assert len(screens)==(0 if failure else 1)


def test_desktop_legacy_without_policy_timeout_keeps_old_method():
    calls=[]
    ctl=SimpleNamespace(execute_python_command=calls.append)
    env=SimpleNamespace(_step_no=0,_traj_no=0,action_history=[],is_environment_used=False,
        action_space='pyautogui',controller=ctl,_get_obs=lambda:{'screenshot':b'pic'})
    obs,reward,done,info=desktop_step()(env,'pass',3,False)
    assert calls==['pass'] and info=={}


def test_runtime_stops_action_chain_and_fetches_observation(tmp_path,monkeypatch):
    from test_osworld_runtime_defaults import run_loop
    response_text='<think>inspect</think>\nAction: click then enter\n<tool_call>{"name":"computer_use","arguments":{"action":"click","coordinate":[1,1]}}</tool_call>\n<tool_call>{"name":"computer_use","arguments":{"action":"keypress","keys":["enter"]}}</tool_call>'
    seen,runtime,_=run_loop(tmp_path,monkeypatch,[(response_text,['first','second'])])
    seen.predictions=0;seen.computer_actions.clear();feedback=[];observations=[]
    def failed_step(action,*a,**kw):
        seen.computer_actions.append(action)
        return {'screenshot':None},0,False,{'gui_action_failed':True,'gui_execution':result(status='error',error='test timeout')}
    runtime.env_obj.step=failed_step
    runtime.env_obj._get_obs=lambda:(observations.append(1) or {'screenshot':b'pic'})
    monkeypatch.setattr(type(seen.agent),'record_gui_execution_failure',lambda self,*a:feedback.append(a),raising=False)
    summary=runtime._run_agent_loop_sync({})
    assert seen.computer_actions==['first'] and len(feedback)==1
    assert feedback[0][:2]==(0,1) and len(observations)==2 # initial plus failure refresh
    assert summary['end_reason']=='max_steps' and summary['format_error_resamples']==0
    assert runtime.env_obj.gui_action_timeout_seconds==30


def test_gui_feedback_is_model_visible_and_survives_format_rollback(monkeypatch):
    monkeypatch.syspath_prepend(str(OSW))
    from mm_agents.mage_hybrid_agent import MAGEHybridAgent
    from slime_cua.polar.osworld_runtime import _snapshot_agent_step_state,_restore_agent_step_state
    a=MAGEHybridAgent();a.responses=['previous'];a.tool_names=['computer_use']
    a.step_inputs=[{'kind':'image','data':'old'}];a.action_summaries=['click'];a.actions=[['click']]
    a.record_gui_execution_failure(1,2,{'error':'synthetic timeout'})
    image=io.BytesIO();Image.new('RGB',(8,8)).save(image,format='PNG')
    snap=_snapshot_agent_step_state(a)
    first=a._make_current_step_input({'screenshot':image.getvalue()})
    assert not a._pending_gui_feedback
    _restore_agent_step_state(a,snap)
    second=a._make_current_step_input({'screenshot':image.getvalue()})
    assert first==second and 'synthetic timeout' in first['feedback']
    messages=a._build_messages('inspect',second)
    assert 'remaining actions were NOT executed' in json.dumps(messages)
    assert any(isinstance(m['content'],list) and any(x.get('type')=='image_url' for x in m['content']) for m in messages)


def test_observation_outer_retry_still_uses_two_requests_each(monkeypatch):
    from slime_cua.polar.osworld_runtime import OSWorldRuntime
    c,ns=controller();calls=[];inner_sleeps=[];outer_sleeps=[]
    monkeypatch.delenv('OSWORLD_SCREENSHOT_RETRY_TIMES',raising=False)
    c.screenshot_retry_times=2
    ns['time']=SimpleNamespace(time=lambda:0,sleep=inner_sleeps.append)
    monkeypatch.setattr(requests,'get',lambda *a,**kw:(calls.append(1) or SimpleNamespace(status_code=500)))
    r=object.__new__(OSWorldRuntime);r._obs_max_retries=3;r._obs_retry_sleep=1
    r._check_agent_deadline=lambda:None;r._cancel_event=SimpleNamespace(wait=lambda t:outer_sleeps.append(t))
    env=SimpleNamespace(_get_obs=lambda:{'screenshot':c.get_screenshot()})
    obs=env._get_obs();final=r._recover_observation(env,obs,logging.getLogger('outer'))
    assert final=={'screenshot':None} and len(calls)==8
    assert inner_sleeps==[12]*4 and outer_sleeps==[1]*3


@pytest.mark.parametrize('value',[0,-1,True,None,'',float('nan'),float('inf'),121,10**500])
def test_public_timeout_validation(value):
    from slime_cua.polar.task_payload import build_polar_task_payload
    with pytest.raises(ValueError,match='gui_action_timeout_seconds'):
        build_polar_task_payload(task_config={'id':'test'},gui_action_timeout_seconds=value)


def test_payload_harness_runtime_setting_precedence(tmp_path,monkeypatch):
    from slime_cua.polar.task_payload import build_polar_task_payload
    from slime_cua.polar.osworld_harness import OSWorldHarness
    from test_osworld_runtime_defaults import run_loop,GOOD
    p=build_polar_task_payload(task_config={'id':'test'},agent_type='mage_hybrid',gui_action_timeout_seconds=60)
    assert p['runtime']['kwargs']['gui_action_timeout_seconds']==p['agent']['settings']['gui_action_timeout_seconds']==60
    inp=OSWorldHarness.run_steps(SimpleNamespace(settings=p['agent']['settings'],model_name='test'),'inspect')[0]
    # Force fast synthetic loop; no task/guest/model is created.
    inp.env['SLIME_CUA_OSWORLD_INITIAL_WAIT_SECONDS']='0'
    inp.env['SLIME_CUA_OSWORLD_MAX_STEPS']='1'
    seen,runtime,_=run_loop(tmp_path,monkeypatch,[(GOOD,[{'action_type':'bash','command':'true'}])],kwargs={'gui_action_timeout_seconds':90},env=inp.env)
    assert runtime.env_obj.gui_action_timeout_seconds==60
    assert seen.timeouts==[180] and seen.binds[0]['generate_max_retries']==2


def test_harness_unset_does_not_shadow_runtime_kwargs(tmp_path,monkeypatch):
    from slime_cua.polar.osworld_harness import OSWorldHarness
    from test_osworld_runtime_defaults import run_loop,GOOD
    inp=OSWorldHarness.run_steps(SimpleNamespace(settings={'agent_type':'mage_hybrid','max_steps':1,'initial_wait_seconds':0},model_name='test'),'inspect')[0]
    assert inp.env['SLIME_CUA_OSWORLD_GUI_ACTION_TIMEOUT_SECONDS']==''
    _,r,_=run_loop(tmp_path,monkeypatch,[(GOOD,[{'action_type':'bash','command':'true'}])],kwargs={'gui_action_timeout_seconds':60},env=inp.env)
    assert r.env_obj.gui_action_timeout_seconds==60


@pytest.mark.parametrize('mode',['success','timeout','old_guest'])
def test_real_http_client_guest_boundary(mode):
    import http.server
    import threading
    observed=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            observed.append(self.path)
            if mode=='old_guest':
                value,status={'error':'not found'},404
            elif self.path=='/execute/gui':
                ns=server_ns(body);value,status=ns['execute_gui_command']()
            else:
                value,status={'error':'unexpected legacy route'},500
            wire=json.dumps(value).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(wire)));self.end_headers();self.wfile.write(wire)
    server= http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True);thread.start()
    try:
        c,ns=controller();c.http_server=f'http://127.0.0.1:{server.server_port}'
        c.pkgs_prefix='{command}' # synthetic CPU-only execution, no pyautogui import
        got=c.execute_gui_action('import time;time.sleep(2)' if mode=='timeout' else 'print("ok")',.1 if mode=='timeout' else 2.0)
        assert got['status']==('success' if mode=='success' else 'error'), got
        assert observed==['/execute/gui']
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)
    assert not thread.is_alive()


def test_bash_legacy_execute_and_parser_bodies_unchanged():
    # Frozen before snapshots, independent of Git's other historical dirty changes.
    before=Path(os.environ.get('SLIME_CUA_GUI_TEST_BEFORE_ROOT', ROOT.parent/'before'))
    if not before.exists():pytest.skip('before snapshot is in release bundle parent')
    targets={
      '3rd_party/Custom-OSWorld-Verified/desktop_env/controllers/python.py':['run_bash_script','execute_python_command','run_python_script'],
      '3rd_party/Custom-OSWorld-Verified/desktop_env/server/main.py':['execute_command'],
      '3rd_party/Custom-OSWorld-Verified/mm_agents/mage_hybrid_agent.py':['parse_response','execute_bash_actions'],
    }
    def bodies(path,names):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names}
    for rel,names in targets.items():assert bodies(ROOT/rel,names)==bodies(before/rel,names)


def test_normal_hybrid_prompts_equal_before_for_gui_and_bash(monkeypatch):
    import importlib.util
    from slime_cua.polar.osworld_runtime import _snapshot_agent_step_state
    monkeypatch.syspath_prepend(str(OSW))
    from mm_agents.mage_hybrid_agent import MAGEHybridAgent
    before=Path(os.environ.get('SLIME_CUA_GUI_TEST_BEFORE_ROOT', ROOT.parent/'before'))
    oldpath=before/'3rd_party/Custom-OSWorld-Verified/mm_agents/mage_hybrid_agent.py'
    if not oldpath.exists():pytest.skip('before snapshot in release bundle parent')
    spec=importlib.util.spec_from_file_location('gui_test_before_hybrid',oldpath)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    image=io.BytesIO();Image.new('RGB',(8,8)).save(image,format='PNG')
    for prev in [None,'computer_use','bash']:
        agents=[MAGEHybridAgent(),mod.MAGEHybridAgent()]
        for a in agents:
            if prev:
                a.responses=['previous'];a.tool_names=[prev];a.step_inputs=[{'kind':'image','data':'old'}]
                a.action_summaries=['inspect'];a.actions=[['inspect']]
            if prev=='bash':a._has_pending_bash_output=True;a._pending_bash_output='ordinary shell output'
        inputs=[a._make_current_step_input({'screenshot':image.getvalue()}) for a in agents]
        assert inputs[0]==inputs[1]
        assert agents[0]._build_messages('inspect',inputs[0])==agents[1]._build_messages('inspect',inputs[1])
