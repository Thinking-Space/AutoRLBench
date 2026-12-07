"""Offline-only real HTTPX lifecycle/cap tests for the isolated candidate."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import httpx
import pytest
import slime_bridge.rollout as rollout
from slime_bridge.episode_transport import _request_raw, EpisodeTransportError


def cfg(v2=True, cap=8):
    return NS(result_transport='episode-v2' if v2 else 'legacy', callback_enabled=False,
              poll_interval=5, request_timeout=21600, max_terminal_fetch_concurrency=cap,
              max_terminal_conversion_concurrency=1, max_concurrency=16)


@pytest.mark.parametrize('v2', [False, True])
@pytest.mark.parametrize('cap', [1,8])
def test_training_scope_actual_clients_preserve_caps_and_close(monkeypatch,v2,cap):
    real=httpx.AsyncClient; seen=[]
    class Client(real):
        def __init__(self,**kwargs):
            super().__init__(**kwargs);self.test_limits=kwargs['limits'];seen.append(self)
    monkeypatch.setattr(rollout.httpx,'AsyncClient',Client)
    w=rollout.AsyncPolarRolloutWorker.__new__(rollout.AsyncPolarRolloutWorker)
    w.config=cfg(v2,cap);w._running=False
    asyncio.run(w._async_loop())
    assert len(seen)==2 and all(c.is_closed for c in seen)
    assert [c.test_limits.max_connections for c in seen]==[100,cap]
    assert [c.test_limits.max_keepalive_connections for c in seen]==([0,0] if v2 else [20,cap])
    assert all(c.timeout.read==21600 for c in seen)


@pytest.mark.parametrize('v2', [False, True])
def test_eval_scope_actual_clients_close_even_on_collector_failure(monkeypatch,v2):
    real=httpx.AsyncClient;seen=[]
    class Client(real):
        def __init__(self,**kwargs):
            super().__init__(**kwargs);self.test_limits=kwargs['limits'];seen.append(self)
    class StopProbe(Exception):pass
    async def fail(*a,**k):raise StopProbe()
    monkeypatch.setattr(rollout.httpx,'AsyncClient',Client)
    monkeypatch.setattr(rollout,'_build_task_payload',lambda **k:{'task_id':'isolated-test'})
    monkeypatch.setattr(rollout,'_resolve_max_tokens',lambda a:100)
    monkeypatch.setattr(rollout,'_collect_episode_v2',fail)
    monkeypatch.setattr(rollout,'_submit_and_wait_for_task',fail)
    c=cfg(v2);c.rollout_server_url='http://no-network'
    with pytest.raises(StopProbe):
        asyncio.run(rollout._submit_eval_groups(args=NS(),config=c,dataset_name='test',rollout_id=0,sample_groups=[[NS()]]))
    assert len(seen)==2 and all(x.is_closed for x in seen)
    assert [x.test_limits.max_connections for x in seen]==[100,100]
    assert [x.test_limits.max_keepalive_connections for x in seen]==([0,0] if v2 else [20,20])


@asynccontextmanager
async def server(handler):
    owned=set();writers=set()
    async def serve(r,w):
        t=asyncio.current_task();owned.add(t);writers.add(w)
        try:await handler(r,w)
        except (ConnectionError,asyncio.IncompleteReadError,asyncio.CancelledError):pass
        finally:
            w.close()
            try:await w.wait_closed()
            except ConnectionError:pass
            owned.discard(t);writers.discard(w)
    s=await asyncio.start_server(serve,'127.0.0.1',0)
    try:yield 'http://127.0.0.1:%d' % s.sockets[0].getsockname()[1], owned
    finally:
        s.close();await s.wait_closed()
        for t in list(owned):t.cancel()
        await asyncio.gather(*list(owned),return_exceptions=True)
        assert not owned and not writers


async def get(c,url,retries=2,cap=2):
    return await _request_raw(c,'GET',url,max_wire_bytes=1024,max_retries=retries,
                              retry_backoff=.001,request_timeout_seconds=cap)


@pytest.mark.parametrize('v2',[False,True])
def test_eight_stale_pool_entries_causal_model_and_negative_control(v2):
    async def scenario():
        count=0;warm=0;ready=asyncio.Event();events=[]
        async def handler(r,w):
            nonlocal count,warm
            count+=1;cid=count
            while True:
                req=await r.readuntil(b'\r\n\r\n');path=req.split(b' ')[1];events.append((cid,path.decode()))
                if path==b'/warm':
                    warm+=1
                    if warm==8:ready.set()
                    await ready.wait()
                elif cid<=8:
                    return # Models upstream-expired tunnel with delayed local EOF.
                w.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}');await w.drain()
        limits=rollout._episode_client_limits(cfg(v2),max_connections=8,max_keepalive_connections=8)
        async with server(handler) as (url,_),httpx.AsyncClient(limits=limits,trust_env=False) as c:
            await asyncio.gather(*(get(c,url+'/warm') for _ in range(8)))
            if v2:assert (await get(c,url+'/immutable'))[0]==b'{}'
            else:
                with pytest.raises(EpisodeTransportError,match='after 3 attempt'):await get(c,url+'/immutable')
        attempts=[e for e in events if e[1]=='/immutable']
        assert len(attempts)==(1 if v2 else 3)
        assert all(e[0]>8 for e in attempts) if v2 else all(e[0]<=8 for e in attempts)
    asyncio.run(scenario())


def test_no_reuse_pool_still_caps_active_tcp_and_cleans_up():
    async def scenario():
        active=0;peak=0;accepted=0
        async def handler(r,w):
            nonlocal active,peak,accepted
            accepted+=1;active+=1;peak=max(peak,active)
            try:
                await r.readuntil(b'\r\n\r\n');await asyncio.sleep(.01)
                w.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}');await w.drain();await r.read()
            finally:active-=1
        lim=rollout._episode_client_limits(cfg(),max_connections=8,max_keepalive_connections=8)
        async with server(handler) as (url,_),httpx.AsyncClient(limits=lim,trust_env=False) as c:
            out=await asyncio.gather(*(get(c,url+'/immutable',retries=0) for _ in range(32)))
        assert all(x[0]==b'{}' for x in out) and accepted==32 and peak<=8 and active==0
    asyncio.run(scenario())


@pytest.mark.parametrize('phase',['headers','body'])
def test_cancel_closes_connections_without_retry(phase):
    async def scenario():
        entered=asyncio.Event();peer_closed=asyncio.Event();calls=0
        async def handler(r,w):
            nonlocal calls
            calls+=1;await r.readuntil(b'\r\n\r\n')
            if phase=='body':w.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{');await w.drain()
            entered.set();await r.read();peer_closed.set()
        async with server(handler) as (url,_),httpx.AsyncClient(limits=rollout._episode_client_limits(cfg()),trust_env=False) as c:
            t=asyncio.create_task(get(c,url+'/immutable'))
            await asyncio.wait_for(entered.wait(),2);t.cancel()
            with pytest.raises(asyncio.CancelledError):await t
            await asyncio.wait_for(peer_closed.wait(),2)
        assert calls==1
    asyncio.run(scenario())
