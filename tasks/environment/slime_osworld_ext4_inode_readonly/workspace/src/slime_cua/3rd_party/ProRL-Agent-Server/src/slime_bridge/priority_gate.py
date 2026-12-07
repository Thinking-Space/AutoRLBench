"""Priority slot gate for terminal episode fetch/conversion (opt-in).

``fifo`` (default) keeps plain ``asyncio.Semaphore`` gates. In
``oldest_batch_first`` mode, when slots are contended, the waiter whose group
targets the smallest rollout id is admitted first (then arrival order). Only
the ORDER in which already-running work acquires a slot changes; what is
fetched, how it is decoded/converted, and every result are unchanged.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

TERMINAL_FETCH_ORDERS = ("fifo", "oldest_batch_first")
TERMINAL_FETCH_ORDER_ENV = "POLAR_TERMINAL_FETCH_ORDER"


class PrioritySlots:
    """Counting gate that hands freed slots to the lowest (priority, arrival).

    A released slot is handed directly to the best live waiter, so a newcomer
    can never barge past queued work. Priority ``None`` sorts after every
    explicit priority. Single event loop only (like ``asyncio.Semaphore``).
    """

    def __init__(self, value: int) -> None:
        if type(value) is not int or value < 1:
            raise ValueError("PrioritySlots value must be a positive integer")
        self._capacity = value
        self._free = value
        self._waiters: list[tuple[tuple[int, Any], int, asyncio.Future[None]]] = []
        self._arrivals = itertools.count()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available(self) -> int:
        return self._free

    def waiting(self) -> int:
        return sum(1 for _, _, future in self._waiters if not future.done())

    @staticmethod
    def _key(priority: Any) -> tuple[int, Any]:
        return (1, 0) if priority is None else (0, priority)

    def _prune(self) -> None:
        while self._waiters and self._waiters[0][2].done():
            heapq.heappop(self._waiters)

    async def acquire(self, priority: Any = None) -> None:
        self._prune()
        if self._free > 0 and not self._waiters:
            self._free -= 1
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (self._key(priority), next(self._arrivals), future))
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                # The slot was handed over just as we were cancelled.
                self.release()
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, future = heapq.heappop(self._waiters)
            if not future.done():
                future.set_result(None)
                return
        if self._free >= self._capacity:
            raise ValueError("PrioritySlots released too many times")
        self._free += 1

    @asynccontextmanager
    async def slot(self, priority: Any = None) -> AsyncIterator[None]:
        await self.acquire(priority)
        try:
            yield
        finally:
            self.release()


def acquire_slot(gate: Any, priority: Any = None) -> Any:
    """Async context manager for one slot of ``gate``.

    A plain semaphore is returned unchanged (identical legacy behaviour);
    only a :class:`PrioritySlots` gate consults ``priority``.
    """

    if isinstance(gate, PrioritySlots):
        return gate.slot(priority)
    return gate


def make_terminal_gate(order: str, value: int) -> asyncio.Semaphore | PrioritySlots:
    if order == "fifo":
        return asyncio.Semaphore(value)
    if order == "oldest_batch_first":
        return PrioritySlots(value)
    raise ValueError(f"terminal fetch order must be one of {TERMINAL_FETCH_ORDERS}")
