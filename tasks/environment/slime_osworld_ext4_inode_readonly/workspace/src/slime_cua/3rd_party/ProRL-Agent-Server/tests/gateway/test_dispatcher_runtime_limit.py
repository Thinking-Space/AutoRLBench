from __future__ import annotations

import asyncio
from types import SimpleNamespace

from polar.gateway.dispatcher import SessionDispatcher


def test_hard_live_runtime_limit_spans_pipeline_stages() -> None:
    async def run() -> None:
        dispatcher = SessionDispatcher.__new__(SessionDispatcher)
        dispatcher._live_slots = asyncio.Semaphore(2)

        def managed():
            return SimpleNamespace(
                cancel_event=asyncio.Event(),
                final_result=None,
                live_slot_acquired=False,
            )

        first, second, third = managed(), managed(), managed()
        assert await dispatcher._acquire_live_slot(first)
        assert await dispatcher._acquire_live_slot(second)
        blocked = asyncio.create_task(dispatcher._acquire_live_slot(third))
        await asyncio.sleep(0)
        assert not blocked.done()

        dispatcher._release_live_slot(first)
        assert await asyncio.wait_for(blocked, timeout=1)
        assert third.live_slot_acquired

        dispatcher._release_live_slot(second)
        dispatcher._release_live_slot(third)
        assert dispatcher._live_slots._value == 2

    asyncio.run(run())
