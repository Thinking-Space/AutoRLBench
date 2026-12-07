"""Gateway-node registration and stage-aware scheduling.

Two placement modes exist. ``legacy`` (the default) is the historical policy:
the first score key is the heartbeat's ``run_inflight`` and dispatch
reservations are zeroed by every heartbeat. ``projected`` (opt-in) scores a
node by the run demand it has already been promised -- heartbeat
init/ready/run occupancy plus reservations the heartbeat cannot yet reflect --
and caps that demand near ``max_run + max_init`` so burst overflow waits in
the rollout server's central admission loop instead of a node-local queue.
Neither mode decides *which* sessions exist; only where and when they start.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import itertools
import json
import logging
import os
import threading
import time
from typing import Callable

from polar.rollout.models import GatewayNodeInfo, NodeRegistrationRequest, NodeStageMetrics

logger = logging.getLogger(__name__)

BALANCER_MODES = ("legacy", "projected")
BALANCER_MODE_ENV = "POLAR_ROLLOUT_BALANCER_MODE"
PROJECTED_EXTRA_ADMISSION_ENV = "POLAR_ROLLOUT_BALANCER_PROJECTED_EXTRA_ADMISSION"
DECISION_LOG_RATE_ENV = "POLAR_BALANCER_DECISION_LOG_PER_SECOND"
SUMMARY_INTERVAL_ENV = "POLAR_BALANCER_SUMMARY_INTERVAL_SECONDS"

# Projected reservation states. A reservation is RESERVED while the rollout
# server's POST /sessions is in flight and ACCEPTED once the gateway has
# acknowledged it but no heartbeat sampled after the acknowledgement arrived.
_RESERVED = "reserved"
_ACCEPTED = "accepted"
# A heartbeat received at least this long after an acceptance is assumed to
# have been sampled after it (heartbeat transit + handler delay).  A larger
# value double-counts briefly (conservative); a smaller one can undercount.
_DEFAULT_RECONCILE_MARGIN_SECONDS = 5.0
# POST /sessions is bounded by <=30s slot admission + <=30s request + a 5s
# duplicate probe, so an older RESERVED entry is a leak, not a live dispatch.
_DEFAULT_RESERVATION_TTL_SECONDS = 300.0
# While no node can accept, waiters poll acquire_node every dispatch interval.
# Cache that answer until the scheduler state changes (or this long passes).
_NO_CAPACITY_CACHE_SECONDS = 1.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def resolve_balancer_mode(configured: str | None = None) -> tuple[str, str]:
    """Return ``(mode, source)``; the env var overrides the topology value.

    The env override exists so the coordinator alone can opt in (or roll back)
    without shipping a new topology key to gateway hosts running older builds.
    """

    env_value = os.environ.get(BALANCER_MODE_ENV, "").strip().lower()
    if env_value:
        if env_value not in BALANCER_MODES:
            raise ValueError(f"{BALANCER_MODE_ENV} must be one of {BALANCER_MODES}")
        return env_value, f"env:{BALANCER_MODE_ENV}"
    if configured is not None:
        if configured not in BALANCER_MODES:
            raise ValueError(f"rollout.balancer_mode must be one of {BALANCER_MODES}")
        return configured, "topology:rollout.balancer_mode"
    return "legacy", "default"


def resolve_projected_extra_admission(configured: int | None = None) -> int | None:
    env_value = os.environ.get(PROJECTED_EXTRA_ADMISSION_ENV, "").strip()
    if env_value:
        value = int(env_value)
        if value < 0:
            raise ValueError(f"{PROJECTED_EXTRA_ADMISSION_ENV} must be non-negative")
        return value
    return configured


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, raw)
        return default
    return max(0.0, value)


@dataclass(slots=True)
class _ProjectedReservation:
    state: str
    since: float  # scheduler clock (monotonic)


@dataclass(slots=True)
class GatewayNode:
    node_id: str
    gateway_url: str
    max_init_workers: int
    max_run_workers: int
    max_postrun_workers: int
    ready_buffer_target: int
    healthy: bool
    last_heartbeat: datetime
    heartbeat_interval_seconds: int
    metrics: NodeStageMetrics = field(default_factory=NodeStageMetrics)
    dispatch_reservations: int = 0
    draining: bool = False
    # Projected mode only; ``dispatch_reservations`` mirrors its length so
    # the admission limit, drain removal and exported views stay consistent.
    projected_pending: dict[str, _ProjectedReservation] = field(default_factory=dict)

    @property
    def total_sessions(self) -> int:
        return self.metrics.total_sessions + self.dispatch_reservations

    def to_model(self) -> GatewayNodeInfo:
        return GatewayNodeInfo(
            node_id=self.node_id,
            gateway_url=self.gateway_url,
            max_init_workers=self.max_init_workers,
            max_run_workers=self.max_run_workers,
            max_postrun_workers=self.max_postrun_workers,
            ready_buffer_target=self.ready_buffer_target,
            metrics=self.metrics.model_copy(),
            dispatch_reservations=self.dispatch_reservations,
            healthy=self.healthy,
            draining=self.draining,
            heartbeat_interval_seconds=self.heartbeat_interval_seconds,
            last_heartbeat=self.last_heartbeat,
        )


class _DecisionLog:
    """Bounded-rate export of placement decisions (logging only, never state).

    Per-decision lines use a token bucket; a per-window summary shows how a
    burst was spread across nodes. Both are purely additive log lines.
    """

    def __init__(
        self,
        *,
        per_second: float,
        summary_interval_seconds: float,
        clock: Callable[[], float],
    ) -> None:
        self.per_second = per_second
        self.burst = max(1.0, per_second)
        self.tokens = self.burst
        self.summary_interval_seconds = summary_interval_seconds
        self._clock = clock
        now = clock()
        self._last_refill = now
        self._window_started = now
        self.suppressed = 0
        self._window_assigned: Counter[str] = Counter()
        self._window_no_capacity = 0

    def allow_decision_line(self, now: float) -> bool:
        if self.per_second <= 0:
            return False
        self.tokens = min(self.burst, self.tokens + (now - self._last_refill) * self.per_second)
        self._last_refill = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        self.suppressed += 1
        return False

    def note_assignment(self, node_id: str) -> None:
        self._window_assigned[node_id] += 1

    def note_no_capacity(self) -> None:
        self._window_no_capacity += 1

    def maybe_summary(self, now: float, mode: str) -> None:
        if self.summary_interval_seconds <= 0:
            return
        elapsed = now - self._window_started
        if elapsed < self.summary_interval_seconds:
            return
        if self._window_assigned or self._window_no_capacity:
            counts = self._window_assigned
            logger.info(
                "Rollout balancer summary mode=%s window_s=%.1f decisions=%d "
                "no_capacity_polls=%d nodes_assigned=%d max_per_node=%d "
                "min_per_node=%d assigned=%s",
                mode,
                elapsed,
                sum(counts.values()),
                self._window_no_capacity,
                len(counts),
                max(counts.values(), default=0),
                min(counts.values(), default=0),
                json.dumps(dict(sorted(counts.items())), separators=(",", ":")),
            )
        self._window_started = now
        self._window_assigned = Counter()
        self._window_no_capacity = 0


class NodeScheduler:
    """Track registered nodes and assign sessions using stage-aware pressure."""

    def __init__(
        self,
        *,
        bootstrap_nodes: list[dict[str, object]] | None = None,
        stale_factor: float = 2.5,
        mode: str = "legacy",
        projected_extra_admission: int | None = None,
        reconcile_margin_seconds: float = _DEFAULT_RECONCILE_MARGIN_SECONDS,
        reservation_ttl_seconds: float = _DEFAULT_RESERVATION_TTL_SECONDS,
        decision_log_per_second: float | None = None,
        summary_interval_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in BALANCER_MODES:
            raise ValueError(f"balancer mode must be one of {BALANCER_MODES}, got {mode!r}")
        if projected_extra_admission is not None and projected_extra_admission < 0:
            raise ValueError("projected_extra_admission must be non-negative")
        self._nodes: dict[str, GatewayNode] = {}
        self._lock = threading.RLock()
        self._stale_factor = stale_factor
        self._mode = mode
        self._projected = mode == "projected"
        self._projected_extra_admission = projected_extra_admission
        self._reconcile_margin_seconds = max(0.0, float(reconcile_margin_seconds))
        self._reservation_ttl_seconds = max(1.0, float(reservation_ttl_seconds))
        self._clock = clock
        self._anonymous_tokens = itertools.count()
        # Projected mode: any mutation bumps the epoch, invalidating the cached
        # "no node can accept" answer used by waiters polling every interval.
        self._epoch = 0
        self._no_capacity_epoch: int | None = None
        self._no_capacity_at = 0.0
        self._decisions = _DecisionLog(
            per_second=(
                _env_float(DECISION_LOG_RATE_ENV, 2.0)
                if decision_log_per_second is None
                else max(0.0, float(decision_log_per_second))
            ),
            summary_interval_seconds=(
                _env_float(SUMMARY_INTERVAL_ENV, 30.0)
                if summary_interval_seconds is None
                else max(0.0, float(summary_interval_seconds))
            ),
            clock=clock,
        )

        for node in bootstrap_nodes or []:
            node_id = str(node["node_id"])
            max_run_workers = max(1, int(node.get("max_run_workers", node.get("capacity", 1))))
            self._nodes[node_id] = GatewayNode(
                node_id=node_id,
                gateway_url=str(node["gateway_url"]).rstrip("/"),
                max_init_workers=max(1, int(node.get("max_init_workers", 4))),
                max_run_workers=max_run_workers,
                max_postrun_workers=max(1, int(node.get("max_postrun_workers", 4))),
                ready_buffer_target=max(0, int(node.get("ready_buffer_target", max_run_workers))),
                healthy=False,
                last_heartbeat=_utcnow(),
                heartbeat_interval_seconds=max(1, int(node.get("heartbeat_interval_seconds", 30))),
            )

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def projected(self) -> bool:
        return self._projected

    def register_node(self, request: NodeRegistrationRequest) -> GatewayNodeInfo:
        now = _utcnow()
        with self._lock:
            existing = self._nodes.get(request.node_id)
            draining = existing.draining if existing is not None else False
            metrics = existing.metrics.model_copy() if existing is not None else NodeStageMetrics()
            # A fresh GatewayNode also resets projected reservations, exactly
            # like legacy resets dispatch_reservations on (re-)registration.
            self._nodes[request.node_id] = GatewayNode(
                node_id=request.node_id,
                gateway_url=request.gateway_url.rstrip("/"),
                max_init_workers=request.max_init_workers,
                max_run_workers=request.max_run_workers,
                max_postrun_workers=request.max_postrun_workers,
                ready_buffer_target=(
                    request.max_run_workers
                    if request.ready_buffer_target is None
                    else request.ready_buffer_target
                ),
                metrics=metrics,
                dispatch_reservations=0,
                healthy=True,
                last_heartbeat=now,
                heartbeat_interval_seconds=request.heartbeat_interval_seconds,
                draining=draining,
            )
            self._epoch += 1
            return self._nodes[request.node_id].to_model()

    def heartbeat(self, node_id: str, *, metrics: NodeStageMetrics) -> GatewayNodeInfo:
        with self._lock:
            node = self._require_node_locked(node_id)
            node.last_heartbeat = _utcnow()
            node.healthy = True
            node.metrics = metrics
            if self._projected:
                # Do not zero: reservations the heartbeat cannot have sampled
                # yet stay counted until a later heartbeat reflects them.
                self._reconcile_projected_locked(node, self._clock())
            else:
                node.dispatch_reservations = 0
            self._epoch += 1
            snapshot = node.to_model()
            self._maybe_remove_drained_locked(node_id, node)
            return snapshot

    def acquire_node(self, *, session_id: str | None = None) -> GatewayNodeInfo | None:
        """Reserve a node for one dispatch; ``session_id`` keys projected tokens.

        Legacy mode ignores ``session_id``.
        """
        with self._lock:
            now = self._clock()
            if (
                self._projected
                and self._no_capacity_epoch == self._epoch
                and now - self._no_capacity_at < _NO_CAPACITY_CACHE_SECONDS
            ):
                self._decisions.note_no_capacity()
                return None
            self._refresh_health_locked()
            can_accept = (
                self._can_accept_projected if self._projected else self._can_accept_session
            )
            candidates = [
                node
                for node in self._nodes.values()
                if node.healthy and not node.draining and can_accept(node)
            ]
            if not candidates:
                if self._projected:
                    self._no_capacity_epoch = self._epoch
                    self._no_capacity_at = now
                self._decisions.note_no_capacity()
                self._decisions.maybe_summary(now, self._mode)
                return None

            if self._projected:
                selected = min(candidates, key=self._projected_score)
                token = (
                    session_id
                    if session_id is not None
                    else f"_anonymous-{next(self._anonymous_tokens)}"
                )
                selected.projected_pending[token] = _ProjectedReservation(_RESERVED, now)
                self._sync_projected_count(selected)
                self._epoch += 1
            else:
                selected = min(candidates, key=self._node_score)
                selected.dispatch_reservations += 1
            self._record_decision_locked(selected, len(candidates), now)
            return selected.to_model()

    def confirm_dispatch(
        self, node_id: str, *, session_id: str | None = None
    ) -> GatewayNodeInfo | None:
        """The gateway accepted the session (projected mode bookkeeping).

        The reservation keeps counting until a heartbeat sampled after the
        acceptance reflects the session. Legacy mode: no-op (heartbeats reset).
        """
        if not self._projected:
            return None
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            token = self._find_token_locked(node, session_id, prefer_state=_RESERVED)
            if token is not None:
                reservation = node.projected_pending[token]
                reservation.state = _ACCEPTED
                reservation.since = self._clock()
            self._epoch += 1
            return node.to_model()

    def refresh_health(self) -> None:
        """Recompute stored health from heartbeat timestamps (call from a tick task)."""
        with self._lock:
            self._refresh_health_locked()

    def release_reservation(
        self, node_id: str, *, session_id: str | None = None
    ) -> GatewayNodeInfo | None:
        """Undo one reservation after a failed or cancelled dispatch.

        Legacy mode ignores ``session_id`` and decrements the counter.
        """
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            if self._projected:
                token = self._find_token_locked(node, session_id, prefer_state=_RESERVED)
                if token is not None:
                    node.projected_pending.pop(token, None)
                self._sync_projected_count(node)
                self._epoch += 1
            else:
                node.dispatch_reservations = max(0, node.dispatch_reservations - 1)
            snapshot = node.to_model()
            self._maybe_remove_drained_locked(node_id, node)
            return snapshot

    def mark_unhealthy(self, node_id: str) -> GatewayNodeInfo | None:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            node.healthy = False
            self._epoch += 1
            return node.to_model()

    def drain_node(self, node_id: str) -> GatewayNodeInfo:
        with self._lock:
            node = self._require_node_locked(node_id)
            node.draining = True
            self._epoch += 1
            snapshot = node.to_model()
            self._maybe_remove_drained_locked(node_id, node)
            return snapshot

    def get_node(self, node_id: str) -> GatewayNodeInfo | None:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            return self._fresh_model_locked(node, _utcnow())

    def list_nodes(self) -> list[GatewayNodeInfo]:
        with self._lock:
            now = _utcnow()
            return [
                self._fresh_model_locked(node, now)
                for node in sorted(self._nodes.values(), key=lambda item: item.node_id)
            ]

    def stats(self) -> dict[str, object]:
        with self._lock:
            now = _utcnow()
            return {
                "nodes": [
                    self._fresh_model_locked(node, now).model_dump(mode="json")
                    for node in sorted(self._nodes.values(), key=lambda item: item.node_id)
                ],
            }

    def _fresh_model_locked(self, node: GatewayNode, now: datetime) -> GatewayNodeInfo:
        """Return a snapshot with heartbeat-derived health but no mutation."""
        return replace(node, healthy=self._is_node_healthy(node, now)).to_model()

    def _is_node_healthy(self, node: GatewayNode, now: datetime) -> bool:
        timeout_seconds = max(1.0, node.heartbeat_interval_seconds * self._stale_factor)
        return (now - node.last_heartbeat).total_seconds() <= timeout_seconds

    def _refresh_health_locked(self) -> None:
        now = _utcnow()
        for node in self._nodes.values():
            node.healthy = self._is_node_healthy(node, now)

    @staticmethod
    def _node_score(node: GatewayNode) -> tuple[float, float, float, float, float, str]:
        run_pressure = node.metrics.run_inflight / node.max_run_workers
        postrun_pressure = (
            node.metrics.postrun_inflight + node.metrics.postrun_queue_depth
        ) / node.max_postrun_workers
        init_pressure = (
            node.metrics.init_inflight
            + node.metrics.init_queue_depth
            + node.dispatch_reservations
        ) / node.max_init_workers
        ready_gap = max(0, node.ready_buffer_target - node.metrics.ready_depth)
        admission_limit = (
            node.max_init_workers
            + node.ready_buffer_target
            + node.max_run_workers
            + node.max_postrun_workers
        )
        total_pressure = node.total_sessions / admission_limit
        return (
            run_pressure,
            postrun_pressure,
            init_pressure,
            -float(ready_gap),
            total_pressure,
            node.node_id,
        )

    @staticmethod
    def _can_accept_session(node: GatewayNode) -> bool:
        admission_limit = (
            node.max_init_workers
            + node.ready_buffer_target
            + node.max_run_workers
            + node.max_postrun_workers
        )
        if node.total_sessions >= admission_limit:
            return False
        postrun_backlog = node.metrics.postrun_inflight + node.metrics.postrun_queue_depth
        return postrun_backlog < (node.max_postrun_workers * 2)

    # ------------------------------------------------------------------
    # Projected mode
    # ------------------------------------------------------------------

    @staticmethod
    def projected_run_demand(node: GatewayNode) -> int:
        """Sessions promised a RUN slot: queued/initializing/ready/running + unseen."""
        metrics = node.metrics
        return (
            metrics.init_queue_depth
            + metrics.init_inflight
            + metrics.ready_depth
            + metrics.run_inflight
            + len(node.projected_pending)
        )

    def projected_admission_limit(self, node: GatewayNode) -> int:
        extra = (
            node.max_init_workers
            if self._projected_extra_admission is None
            else self._projected_extra_admission
        )
        return node.max_run_workers + extra

    def _can_accept_projected(self, node: GatewayNode) -> bool:
        # Never admit where legacy would not (total/postrun limits), and keep
        # promised run demand near the node's run capacity.
        if not self._can_accept_session(node):
            return False
        return self.projected_run_demand(node) < self.projected_admission_limit(node)

    def _projected_score(self, node: GatewayNode) -> tuple[float, float, float, float, float, str]:
        # Same tie-breakers as legacy; only the stale first key is replaced.
        legacy = self._node_score(node)
        return (self.projected_run_demand(node) / node.max_run_workers, *legacy[1:])

    @staticmethod
    def _sync_projected_count(node: GatewayNode) -> None:
        node.dispatch_reservations = len(node.projected_pending)

    @staticmethod
    def _find_token_locked(
        node: GatewayNode, session_id: str | None, *, prefer_state: str
    ) -> str | None:
        pending = node.projected_pending
        if session_id is not None:
            return session_id if session_id in pending else None
        # Anonymous callers: settle the oldest reservation, preferring the
        # in-flight state (mirrors legacy's plain counter decrement).
        for token, reservation in pending.items():
            if reservation.state == prefer_state:
                return token
        return next(iter(pending), None)

    def _reconcile_projected_locked(self, node: GatewayNode, now: float) -> None:
        pending = node.projected_pending
        for token, reservation in list(pending.items()):
            age = now - reservation.since
            if reservation.state == _ACCEPTED and age >= self._reconcile_margin_seconds:
                # The heartbeat was sampled after this acceptance.
                del pending[token]
            elif reservation.state == _RESERVED and age >= self._reservation_ttl_seconds:
                logger.warning(
                    "Rollout balancer dropping leaked dispatch reservation "
                    "node_id=%s token=%s age_s=%.1f",
                    node.node_id,
                    token,
                    age,
                )
                del pending[token]
        self._sync_projected_count(node)

    def _record_decision_locked(self, node: GatewayNode, candidates: int, now: float) -> None:
        decisions = self._decisions
        decisions.note_assignment(node.node_id)
        if decisions.allow_decision_line(now):
            metrics = node.metrics
            if self._projected:
                score = self._projected_score(node)
                limit = self.projected_admission_limit(node)
            else:
                score = self._node_score(node)
                limit = (
                    node.max_init_workers
                    + node.ready_buffer_target
                    + node.max_run_workers
                    + node.max_postrun_workers
                )
            logger.info(
                "Rollout balancer decision mode=%s node_id=%s score=%s "
                "projected_run_demand=%d admission_limit=%d max_run=%d run_inflight=%d "
                "ready=%d init_inflight=%d init_queue=%d postrun=%d reservations=%d "
                "heartbeat_age_s=%.1f candidates=%d nodes=%d suppressed=%d",
                self._mode,
                node.node_id,
                tuple(round(item, 4) if isinstance(item, float) else item for item in score),
                self.projected_run_demand(node) if self._projected else (
                    self.projected_run_demand(node) + node.dispatch_reservations
                ),
                limit,
                node.max_run_workers,
                metrics.run_inflight,
                metrics.ready_depth,
                metrics.init_inflight,
                metrics.init_queue_depth,
                metrics.postrun_inflight + metrics.postrun_queue_depth,
                node.dispatch_reservations,
                (_utcnow() - node.last_heartbeat).total_seconds(),
                candidates,
                len(self._nodes),
                decisions.suppressed,
            )
            decisions.suppressed = 0
        decisions.maybe_summary(now, self._mode)

    def _require_node_locked(self, node_id: str) -> GatewayNode:
        node = self._nodes.get(node_id)
        if node is None:
            raise KeyError(f"Unknown gateway node: {node_id}")
        return node

    def _maybe_remove_drained_locked(self, node_id: str, node: GatewayNode) -> None:
        if node.draining and node.total_sessions == 0:
            self._nodes.pop(node_id, None)
