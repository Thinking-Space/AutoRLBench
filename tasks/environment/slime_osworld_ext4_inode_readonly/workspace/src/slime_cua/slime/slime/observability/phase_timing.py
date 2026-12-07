"""Additive perf_counter spans for lightweight-debug phase records.

Purely observational: spans only accumulate wall time into a dict and never
raise into, or change the control flow of, the code they wrap. A timer is
activated per call (context variable), so helpers deep in the handoff path can
add sub-spans without changing their signatures; with no active timer every
span is a shared no-op.
"""

from __future__ import annotations

import contextvars
import time

_ACTIVE = contextvars.ContextVar("slime_phase_timer", default=None)


class _NullSpan:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL_SPAN = _NullSpan()


class _Span:
    __slots__ = ("timer", "name", "started")

    def __init__(self, timer, name):
        self.timer, self.name, self.started = timer, name, None

    def __enter__(self):
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.started is not None:
            self.timer.add(self.name, time.perf_counter() - self.started)
        return False  # never swallow the wrapped code's exception


class _Activation:
    __slots__ = ("timer", "token")

    def __init__(self, timer):
        self.timer, self.token = timer, None

    def __enter__(self):
        try:
            self.token = _ACTIVE.set(self.timer)
        except Exception:
            self.token = None
        return self.timer

    def __exit__(self, *exc):
        if self.token is not None:
            try:
                _ACTIVE.reset(self.token)
            except Exception:
                pass
        return False


class PhaseTimer:
    def __init__(self):
        self.started = time.perf_counter()
        self.ms = {}
        self.counts = {}

    def span(self, name):
        return _Span(self, name)

    def add(self, name, seconds):
        try:
            self.ms[name] = self.ms.get(name, 0.0) + max(0.0, float(seconds)) * 1000.0
            self.counts[name] = self.counts.get(name, 0) + 1
        except Exception:
            pass

    def activate(self):
        return _Activation(self)

    def timing_ms(self, total_name="total"):
        try:
            result = {str(k): float(v) for k, v in self.ms.items()}
            result[total_name] = max(0.0, time.perf_counter() - self.started) * 1000.0
            return result
        except Exception:
            return {}


def active():
    return _ACTIVE.get()


def add(name, seconds):
    """Add a measured duration to the caller's active timer, if any."""
    timer = _ACTIVE.get()
    if timer is not None:
        timer.add(name, seconds)


def span(name):
    """Sub-span on the caller's active timer; a no-op when none is active."""
    timer = _ACTIVE.get()
    return _NULL_SPAN if timer is None else timer.span(name)
