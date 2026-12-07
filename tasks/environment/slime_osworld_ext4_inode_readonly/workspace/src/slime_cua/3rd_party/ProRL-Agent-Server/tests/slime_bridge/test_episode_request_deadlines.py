"""CPU-only real loopback and mock regression for per-GET deadlines."""
import asyncio
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest

from slime_bridge import episode_transport as tr
from test_episode_transport import collect, manifest, response, session
from polar.rollout.result_transport import pack_session


@asynccontextmanager
async def loopback(handler):
    owned = set()
    async def serve(reader, writer):
        task = asyncio.current_task()
        owned.add(task)
        try:
            await handler(reader, writer)
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            owned.discard(task)
    server = await asyncio.start_server(serve, '127.0.0.1', 0)
    try:
        yield 'http://127.0.0.1:%d/same-task' % server.sockets[0].getsockname()[1]
    finally:
        server.close()
        await server.wait_closed()
        pending = list(owned)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def get(client, url, *, cap=.08, retries=2):
    return await tr._request_raw(client, 'GET', url, max_wire_bytes=1024,
                                 max_retries=retries, retry_backoff=0,
                                 request_timeout_seconds=cap)


@pytest.mark.parametrize('phase', ['headers', 'body'])
def test_real_stalled_get_retries_same_identity_without_six_hour_wait(phase):
    async def scenario():
        paths = []
        async def handler(reader, writer):
            request = await reader.readuntil(b'\r\n\r\n')
            paths.append(request.split(b'\r\n')[0])
            if len(paths) == 1:
                if phase == 'body':
                    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{')
                    await writer.drain()
                await reader.read()  # Must close after attempt deadline.
                return
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}')
            await writer.drain()
        async with loopback(handler) as url, httpx.AsyncClient(timeout=21600) as client:
            started = asyncio.get_running_loop().time()
            raw, encoding = await asyncio.wait_for(get(client, url), 2)
            assert raw == b'{}'
            assert asyncio.get_running_loop().time() - started < 1
        assert paths == [b'GET /same-task HTTP/1.1'] * 2
    asyncio.run(scenario())


def test_real_slow_drip_cannot_extend_attempt_forever_and_retries_are_bounded():
    async def scenario():
        requests = []
        async def handler(reader, writer):
            requests.append(await reader.readuntil(b'\r\n\r\n'))
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n')
            for _ in range(100):
                writer.write(b'x')
                await writer.drain()
                await asyncio.sleep(.01)
        async with loopback(handler) as url, httpx.AsyncClient(timeout=21600) as client:
            started = asyncio.get_running_loop().time()
            with pytest.raises(tr.EpisodeTransportError, match='after 3 attempt'):
                await asyncio.wait_for(get(client, url), 2)
            assert asyncio.get_running_loop().time() - started < 1
        assert len(requests) == 3
    asyncio.run(scenario())


def test_valid_long_episode_exceeds_http_attempt_cap_and_still_succeeds():
    async def scenario():
        count = 0
        callback_indices = []
        async def control(req):
            nonlocal count
            if req.method == 'POST':
                return response({'task_id': 'task'})
            count += 1
            ready = count >= 15
            return response(manifest([ready], terminal='completed' if ready else 'running'))
        async def bulk(req):
            assert req.extensions['timeout']['read'] == .07
            return response(pack_session(session(0)))
        async def callback(index, result):
            callback_indices.append(index)
            return result.session_id
        with patch.object(tr, '_MANIFEST_REQUEST_TIMEOUT_SECONDS', .04), \
             patch.object(tr, '_EPISODE_FETCH_TIMEOUT_SECONDS', .07):
            start = asyncio.get_running_loop().time()
            result = await collect(control, bulk, callback, poll_interval=.01, timeout=2)
            assert asyncio.get_running_loop().time() - start > .1
        assert result.callback_results == ['s0']
        assert callback_indices == [0]
    asyncio.run(scenario())


def test_external_cancellation_is_not_retried():
    async def scenario():
        count = 0
        started = asyncio.Event()
        async def blocked(req):
            nonlocal count
            count += 1
            started.set()
            await asyncio.Event().wait()
        async with httpx.AsyncClient(transport=httpx.MockTransport(blocked)) as client:
            task = asyncio.create_task(get(client, 'http://test/same-task', cap=1))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert count == 1
    asyncio.run(scenario())


def test_unrelated_timeout_is_not_relabelled_or_retried():
    async def scenario():
        count = 0
        async def failure(req):
            nonlocal count
            count += 1
            raise TimeoutError('implementation-bug')
        async with httpx.AsyncClient(transport=httpx.MockTransport(failure)) as client:
            with pytest.raises(TimeoutError, match='implementation-bug'):
                await get(client, 'http://test/same-task')
        assert count == 1
    asyncio.run(scenario())


@pytest.mark.parametrize('value', [0, -1, True, None, float('nan'), float('inf')])
def test_invalid_attempt_budget_rejected(value):
    async def scenario():
        async with httpx.AsyncClient() as client:
            with pytest.raises(tr.EpisodeTransportError, match='finite and positive'):
                await get(client, 'http://unused', cap=value)
    asyncio.run(scenario())
