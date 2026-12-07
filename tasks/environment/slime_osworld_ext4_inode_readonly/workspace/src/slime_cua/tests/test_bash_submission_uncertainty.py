"""Exact controller-method tests: no guest, network, or GUI actions."""
import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional
import requests
import pytest

def method():
    root=Path(__file__).resolve().parents[1]
    source=(root/'3rd_party/Custom-OSWorld-Verified/desktop_env/controllers/python.py').read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='PythonController')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run_bash_script')
    scope={'json':json,'logger':logging.getLogger('test'),'requests':requests,
           'time':SimpleNamespace(sleep=lambda _:None),'Any':Any,'Dict':Dict,'Optional':Optional}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<controller-source>','exec'),scope)
    return scope['run_bash_script']

class Response:
    def __init__(self,status,value): self.status_code=status;self.value=value
    def json(self):
        if isinstance(self.value,Exception):raise self.value
        return self.value

def run(monkeypatch, responses):
    calls=[]
    def post(*args,**kwargs):
        calls.append((args,kwargs))
        x=responses[min(len(calls)-1,len(responses)-1)]
        if isinstance(x,Exception):raise x
        return x
    monkeypatch.setattr(requests,'post',post)
    c=SimpleNamespace(http_server='http://no-network',retry_times=3,retry_interval=0)
    return method()(c,'synthetic command',timeout=180),calls

@pytest.mark.parametrize('response',[
    requests.ConnectionError('accepted then disconnected'),
    requests.exceptions.ChunkedEncodingError('response truncated'),
    Response(200,ValueError('bad json')),
    Response(500,ValueError('html error')),
    Response(503,{'detail':'unknown execution'}),
])
def test_unknown_execution_never_hidden_replayed(monkeypatch,response):
    result,calls=run(monkeypatch,[response])
    assert len(calls)==1 and result['execution_uncertain']
    assert 'not automatically retried' in result['error']

@pytest.mark.parametrize('status',[200,400,500])
def test_structured_terminal_result_is_unchanged(monkeypatch,status):
    value={'status':'error' if status!=200 else 'success','output':'result','error':'','returncode':-1 if status!=200 else 0}
    result,calls=run(monkeypatch,[Response(status,value)])
    assert result==value and len(calls)==1
    assert calls[0][1]['timeout']==280
    assert json.loads(calls[0][1]['data'])=={'script':'synthetic command','timeout':180,'working_dir':None}

def test_only_connect_timeout_retries_before_submission(monkeypatch):
    result,calls=run(monkeypatch,[requests.ConnectTimeout(),Response(200,{'status':'success','output':'ok','returncode':0})])
    assert len(calls)==2 and result['returncode']==0
    assert calls[0][1]['data']==calls[1][1]['data']

def test_connect_timeout_still_has_finite_retry_budget(monkeypatch):
    result,calls=run(monkeypatch,[requests.ConnectTimeout()])
    assert len(calls)==3 and result['returncode']==-1

def test_read_timeout_already_did_not_retry(monkeypatch):
    result,calls=run(monkeypatch,[requests.ReadTimeout()])
    assert len(calls)==1 and result['execution_uncertain']
    assert result['error']=='Script execution timed out after 180 seconds'

@pytest.mark.parametrize('partial_response',[False,True])
def test_real_loopback_lost_response_never_replays(monkeypatch,partial_response):
    import http.server
    import socket
    import threading
    accepted=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            accepted.append(self.rfile.read(int(self.headers['Content-Length'])))
            if partial_response:
                self.send_response(200)
                self.send_header('Content-Length','1000')
                self.end_headers()
                self.wfile.write(b'{');self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    monkeypatch.setenv('NO_PROXY','127.0.0.1')
    try:
        c=SimpleNamespace(http_server=f'http://127.0.0.1:{server.server_port}',retry_times=3,retry_interval=0)
        result=method()(c,'synthetic command; never executed by this test',timeout=1)
        assert result['execution_uncertain'] and len(accepted)==1
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)
    assert not thread.is_alive()
