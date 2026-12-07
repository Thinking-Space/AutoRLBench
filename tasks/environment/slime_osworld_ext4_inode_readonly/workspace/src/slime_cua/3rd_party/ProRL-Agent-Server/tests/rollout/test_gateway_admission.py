import asyncio
import types
import pytest
import httpx
from polar.rollout.pipeline import Pipeline, _GATEWAY_REQUEST_CONCURRENCY as LIMIT
from polar.rollout.balancer import NodeScheduler


def make():
    return Pipeline(callback_url='http://callback.invalid', save_dir=None, scheduler=NodeScheduler())


def run(fn):
    return asyncio.run(fn())


def test_pool_is_bounded_without_bootstrap_nodes():
    async def case():
        p=make();await p.start()
        try:
            assert p._client._transport._pool._max_connections == LIMIT == 128
            assert p._client._transport._pool._max_keepalive_connections == LIMIT
        finally:await p.close()
    run(case)


def test_4480_mixed_requests_preserve_content_and_bound_inflight():
    async def case():
        p=make();active=peak=0;seen=[];ticks=0;done=False
        async def handle(req):
            nonlocal active,peak
            active+=1;peak=max(peak,active)
            try:
                seen.append((req.method,req.url.path));await asyncio.sleep(.002)
                return httpx.Response(200,json={'method':req.method,'path':req.url.path})
            finally:active-=1
        async def heartbeat():
            nonlocal ticks
            while not done:ticks+=1;await asyncio.sleep(.001)
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle));h=asyncio.create_task(heartbeat())
        try:
            methods=['POST','GET','DELETE'];out=await asyncio.gather(*(p._gateway_request(methods[i%3],f'http://localhost/{i}',timeout=5) for i in range(4480)))
            assert peak==128 and len(seen)==4480 and ticks>2
            for i,r in enumerate(out):assert r.json()=={'method':methods[i%3],'path':f'/{i}'}
            assert p._request_slots._value==128
        finally:done=True;await h;await p._client.aclose()
    run(case)


def test_queue_deadline_does_not_send_or_leak():
    async def case():
        p=make();p._request_slots=asyncio.Semaphore(0);calls=[]
        async def handle(req):calls.append(req);return httpx.Response(200)
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            with pytest.raises(httpx.PoolTimeout):await p._gateway_request('GET','http://local/x',timeout=.005)
            assert not calls and p._request_slots._value==0
        finally:await p._client.aclose()
    run(case)


def test_waiting_cancellation_does_not_send_or_release_unowned_slot():
    async def case():
        p=make();p._request_slots=asyncio.Semaphore(0);calls=[]
        async def handle(req):calls.append(req);return httpx.Response(200)
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            t=asyncio.create_task(p._gateway_request('GET','http://local/x'));await asyncio.sleep(.01);t.cancel()
            with pytest.raises(asyncio.CancelledError):await t
            assert not calls and p._request_slots._value==0
        finally:await p._client.aclose()
    run(case)


def test_inflight_cancellation_releases_slot():
    async def case():
        p=make();entered=asyncio.Event()
        async def handle(req):entered.set();await asyncio.Event().wait()
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            t=asyncio.create_task(p._gateway_request('POST','http://local/x'));await entered.wait();assert p._request_slots._value==127;t.cancel()
            with pytest.raises(asyncio.CancelledError):await t
            assert p._request_slots._value==128
        finally:await p._client.aclose()
    run(case)


def test_request_exception_is_not_swallowed_or_retried():
    async def case():
        p=make();error=RuntimeError('sentinel');calls=[]
        async def handle(req):calls.append(req);raise error
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            with pytest.raises(RuntimeError) as got:await p._gateway_request('POST','http://local/x')
            assert got.value is error and len(calls)==1 and p._request_slots._value==128
        finally:await p._client.aclose()
    run(case)


def test_close_or_replace_while_queued_does_not_use_new_client():
    async def case():
        p=make();p._request_slots=asyncio.Semaphore(0);calls=[]
        async def handle(req):calls.append(req);return httpx.Response(200)
        old=httpx.AsyncClient(transport=httpx.MockTransport(handle));p._client=old
        t=asyncio.create_task(p._gateway_request('GET','http://local/x'));await asyncio.sleep(.01);p._client=None;p._request_slots.release()
        try:
            with pytest.raises(RuntimeError,match='closed'):await t
            assert not calls and p._request_slots._value==1
        finally:await old.aclose()
    run(case)


def test_every_production_rpc_uses_gate_and_status_logic_unchanged():
    async def case():
        p=make();calls=[]
        async def handle(req):
            calls.append(req.method)
            if req.method=='DELETE':return httpx.Response(404)
            return httpx.Response(200,json={'task_id':'task-1','status':'RUNNING','result':None})
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        session=types.SimpleNamespace(session_id='sk-session',task_id='task-1',gateway_url='http://node')
        try:
            assert await p._accepted_duplicate_dispatch(RuntimeError('original'),session.gateway_url,session,types.SimpleNamespace(task_id='task-1')) is True
            assert await p._accepted_duplicate_dispatch(RuntimeError('original'),session.gateway_url,session,types.SimpleNamespace(task_id='other')) is False
            assert await p._poll_session_state(session,timeout=1)==('RUNNING',None)
            await p._cleanup_session(session);assert calls==['GET','GET','GET','DELETE'];assert p._request_slots._value==128
        finally:await p._client.aclose()
    run(case)


def test_post_503_is_returned_once_without_hidden_retry():
    async def case():
        p=make();calls=[]
        async def handle(req):calls.append(req);return httpx.Response(503,text='unchanged')
        p._client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            r=await p._gateway_request('POST','http://node/sessions',json={'x':1})
            assert r.status_code==503 and r.text=='unchanged' and len(calls)==1
        finally:await p._client.aclose()
    run(case)
