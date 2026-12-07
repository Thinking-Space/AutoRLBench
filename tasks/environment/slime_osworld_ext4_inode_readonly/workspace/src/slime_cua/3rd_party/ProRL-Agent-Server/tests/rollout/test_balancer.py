from __future__ import annotations

from datetime import datetime, timedelta, timezone

from polar.rollout.balancer import NodeScheduler
from polar.rollout.models import NodeRegistrationRequest, NodeStageMetrics


def _register(
    scheduler: NodeScheduler,
    node_id: str,
    *,
    max_init_workers: int = 4,
    max_run_workers: int = 2,
    max_postrun_workers: int = 2,
) -> None:
    scheduler.register_node(
        NodeRegistrationRequest(
            node_id=node_id,
            gateway_url=f"http://127.0.0.1/{node_id}",
            max_init_workers=max_init_workers,
            max_run_workers=max_run_workers,
            max_postrun_workers=max_postrun_workers,
            heartbeat_interval_seconds=30,
        )
    )


def test_acquire_prefers_lower_run_pressure_before_init_pressure() -> None:
    scheduler = NodeScheduler()
    _register(scheduler, "busy-run", max_run_workers=2)
    _register(scheduler, "free-run", max_run_workers=2)
    scheduler.heartbeat(
        "busy-run",
        metrics=NodeStageMetrics(run_inflight=1, init_queue_depth=0),
    )
    scheduler.heartbeat(
        "free-run",
        metrics=NodeStageMetrics(run_inflight=0, init_queue_depth=3),
    )

    selected = scheduler.acquire_node()

    assert selected is not None
    assert selected.node_id == "free-run"
    assert selected.dispatch_reservations == 1


def test_release_reservation_decrements_dispatch_pressure() -> None:
    scheduler = NodeScheduler()
    _register(scheduler, "node-a")

    assert scheduler.acquire_node().dispatch_reservations == 1
    assert scheduler.release_reservation("node-a").dispatch_reservations == 0


def test_draining_node_does_not_receive_new_sessions() -> None:
    scheduler = NodeScheduler()
    _register(scheduler, "node-a")
    _register(scheduler, "node-b")

    scheduler.acquire_node()
    drained = scheduler.drain_node("node-a")
    selected = scheduler.acquire_node()

    assert drained.draining is True
    assert selected is not None
    assert selected.node_id == "node-b"


def test_stale_nodes_become_ineligible() -> None:
    scheduler = NodeScheduler(stale_factor=2.5)
    _register(scheduler, "node-a")
    scheduler._nodes["node-a"].last_heartbeat = datetime.now(timezone.utc) - timedelta(minutes=10)

    assert scheduler.acquire_node() is None
    assert scheduler.get_node("node-a").healthy is False


def test_postrun_backlog_blocks_admission() -> None:
    scheduler = NodeScheduler()
    _register(scheduler, "node-a", max_postrun_workers=2)
    scheduler.heartbeat(
        "node-a",
        metrics=NodeStageMetrics(postrun_queue_depth=4),
    )

    assert scheduler.acquire_node() is None


# ---------------------------------------------------------------------------
# Legacy equivalence and projected-load placement
# ---------------------------------------------------------------------------

import random
from collections import Counter

import pytest

import _legacy_balancer_reference as legacy_reference
from polar.rollout import balancer as balancer_module
from polar.rollout.balancer import resolve_balancer_mode, resolve_projected_extra_admission

# The production fleet: 4 INIT + 0 READY buffer + 16 RUN + 8 POSTRUN = 28.
_FLEET = {"max_init_workers": 4, "max_run_workers": 16, "max_postrun_workers": 8}


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _register_request(node_id: str, *, ready_buffer_target: int | None = 0, **caps):
    values = {**_FLEET, **caps}
    return NodeRegistrationRequest(
        node_id=node_id,
        gateway_url=f"http://127.0.0.1/{node_id}",
        ready_buffer_target=ready_buffer_target,
        heartbeat_interval_seconds=30,
        **values,
    )


def _projected(clock: _Clock | None = None, **kwargs) -> NodeScheduler:
    return NodeScheduler(
        mode="projected",
        clock=clock or _Clock(),
        decision_log_per_second=0,
        summary_interval_seconds=0,
        **kwargs,
    )


def _fleet(scheduler, count: int = 70, *, run_inflight=lambda index: 0) -> list[str]:
    node_ids = [f"cpu{index:02d}" for index in range(count)]
    for index, node_id in enumerate(node_ids):
        scheduler.register_node(_register_request(node_id))
        scheduler.heartbeat(node_id, metrics=NodeStageMetrics(run_inflight=run_inflight(index)))
    return node_ids


def _demand(scheduler, node_id: str) -> int:
    return NodeScheduler.projected_run_demand(scheduler._nodes[node_id])


def _dump(info):
    # Wall-clock heartbeat timestamps differ by microseconds between the two
    # schedulers; health (derived from them) is still compared.
    return None if info is None else info.model_dump(exclude={"last_heartbeat"})


def _random_metrics(rng: random.Random) -> NodeStageMetrics:
    return NodeStageMetrics(
        init_queue_depth=rng.randint(0, 6),
        init_inflight=rng.randint(0, 4),
        ready_depth=rng.randint(0, 3),
        run_inflight=rng.randint(0, 16),
        postrun_queue_depth=rng.randint(0, 9),
        postrun_inflight=rng.randint(0, 8),
    )


@pytest.mark.parametrize("seed", range(12))
def test_default_mode_decisions_match_frozen_pre_change_scheduler(seed) -> None:
    """Default NodeScheduler == the verbatim live-run scheduler, op for op."""

    rng = random.Random(seed)
    current = NodeScheduler(decision_log_per_second=0, summary_interval_seconds=0)
    reference = legacy_reference.NodeScheduler()
    assert current.mode == "legacy" and not current.projected
    node_ids = [f"n{index}" for index in range(rng.randint(2, 9))]
    for node_id in node_ids:
        caps = {
            "max_init_workers": rng.randint(1, 4),
            "max_run_workers": rng.randint(1, 16),
            "max_postrun_workers": rng.randint(1, 8),
        }
        ready = rng.choice([None, 0, 2])
        for scheduler in (current, reference):
            scheduler.register_node(_register_request(node_id, ready_buffer_target=ready, **caps))

    def view(scheduler):
        return [
            (n.node_id, n.dispatch_reservations, n.draining, n.healthy, n.metrics.model_dump())
            for n in scheduler.list_nodes()
        ]

    for _ in range(600):
        op = rng.random()
        node_id = rng.choice(node_ids)
        if op < 0.55:
            assert _dump(current.acquire_node()) == _dump(reference.acquire_node())
        elif op < 0.75:
            metrics = _random_metrics(rng)
            outcome = []
            for scheduler in (current, reference):
                try:
                    outcome.append(_dump(scheduler.heartbeat(node_id, metrics=metrics)))
                except KeyError:
                    outcome.append("missing")
            assert outcome[0] == outcome[1]
        elif op < 0.9:
            assert _dump(current.release_reservation(node_id)) == _dump(
                reference.release_reservation(node_id)
            )
        elif op < 0.95:
            assert _dump(current.mark_unhealthy(node_id)) == _dump(reference.mark_unhealthy(node_id))
        elif op < 0.97 and node_id in reference._nodes:
            assert _dump(current.drain_node(node_id)) == _dump(reference.drain_node(node_id))
        elif op < 0.99:
            stale = datetime.now(timezone.utc) - timedelta(minutes=rng.choice([0, 10]))
            for scheduler in (current, reference):
                if node_id in scheduler._nodes:
                    scheduler._nodes[node_id].last_heartbeat = stale
        # Confirming is a projected-only notion; legacy ignores it entirely.
        assert current.confirm_dispatch(node_id, session_id="ignored") is None
        assert view(current) == view(reference)


def test_legacy_burst_piles_sessions_onto_stale_low_run_nodes() -> None:
    """Documents the production pathology the projected mode removes."""

    scheduler = NodeScheduler(decision_log_per_second=0, summary_interval_seconds=0)
    # Half the fleet reported 8 running at its last heartbeat, half 0.
    _fleet(scheduler, run_inflight=lambda index: 8 if index % 2 else 0)
    placed = Counter(scheduler.acquire_node().node_id for _ in range(768))
    # The stale first score key sends the whole burst to the 35 "idle" hosts:
    # ~22 sessions each against 16 RUN slots, while 35 hosts get nothing.
    assert len(placed) == 35 and min(placed.values()) >= 21
    assert all(int(node_id[3:]) % 2 == 0 for node_id in placed)


def test_projected_burst_of_768_spreads_evenly_over_70_stale_hosts() -> None:
    scheduler = _projected()
    node_ids = _fleet(scheduler, run_inflight=lambda index: 8 if index % 2 else 0)
    placed = Counter()
    for index in range(768):
        node = scheduler.acquire_node(session_id=f"s{index}")
        assert node is not None
        scheduler.confirm_dispatch(node.node_id, session_id=f"s{index}")
        placed[node.node_id] += 1
    demands = [_demand(scheduler, node_id) for node_id in node_ids]
    # Pre-existing 35*8=280 + 768 = 1048 promised runs -> 14..15 per host.
    assert max(demands) - min(demands) <= 1
    assert max(demands) <= 16                  # nobody queues past its RUN slots
    assert len(placed) == 70
    assert sum(placed.values()) == 768


def test_projected_heartbeat_mid_burst_reconciles_without_losing_spread() -> None:
    clock = _Clock()
    scheduler = _projected(clock)
    node_ids = _fleet(scheduler)
    accepted: Counter[str] = Counter()
    for index in range(400):
        node = scheduler.acquire_node(session_id=f"a{index}")
        scheduler.confirm_dispatch(node.node_id, session_id=f"a{index}")
        accepted[node.node_id] += 1
    clock.advance(10.0)  # > reconcile margin: the next heartbeats saw them.
    for node_id in node_ids[:35]:
        # Node now reports the accepted sessions as initializing/queued.
        scheduler.heartbeat(
            node_id, metrics=NodeStageMetrics(init_inflight=4, init_queue_depth=accepted[node_id] - 4)
        )
        assert scheduler._nodes[node_id].dispatch_reservations == 0
    for node_id in node_ids[35:]:
        # Not yet heartbeated: reservations still count.
        assert scheduler._nodes[node_id].dispatch_reservations == accepted[node_id]
    for index in range(368):
        node = scheduler.acquire_node(session_id=f"b{index}")
        scheduler.confirm_dispatch(node.node_id, session_id=f"b{index}")
    demands = [_demand(scheduler, node_id) for node_id in node_ids]
    assert max(demands) - min(demands) <= 1 and sum(demands) == 768


def test_projected_reservation_lifecycle_is_not_zeroed_by_heartbeat() -> None:
    clock = _Clock()
    scheduler = _projected(clock)
    scheduler.register_node(_register_request("node-a"))
    assert scheduler.acquire_node(session_id="s1").dispatch_reservations == 1
    # A heartbeat during the POST keeps the in-flight reservation.
    assert scheduler.heartbeat("node-a", metrics=NodeStageMetrics()).dispatch_reservations == 1
    scheduler.confirm_dispatch("node-a", session_id="s1")
    clock.advance(2.0)
    # Heartbeat within the reconcile margin may predate the acceptance.
    assert scheduler.heartbeat("node-a", metrics=NodeStageMetrics()).dispatch_reservations == 1
    clock.advance(4.0)
    after = scheduler.heartbeat("node-a", metrics=NodeStageMetrics(init_inflight=1))
    assert after.dispatch_reservations == 0
    assert _demand(scheduler, "node-a") == 1   # now carried by the heartbeat
    # Failure path: a released reservation disappears immediately.
    scheduler.acquire_node(session_id="s2")
    assert scheduler.release_reservation("node-a", session_id="s2").dispatch_reservations == 0
    # Unknown / duplicate settlement is a harmless no-op (no negative counts).
    assert scheduler.release_reservation("node-a", session_id="s2").dispatch_reservations == 0
    assert scheduler.confirm_dispatch("node-a", session_id="never").dispatch_reservations == 0
    assert scheduler.release_reservation("missing-node", session_id="s2") is None
    # Anonymous callers keep the legacy counter semantics.
    scheduler.acquire_node()
    assert scheduler.release_reservation("node-a").dispatch_reservations == 0


def test_projected_leaked_inflight_reservation_expires() -> None:
    clock = _Clock()
    scheduler = _projected(clock, reservation_ttl_seconds=300.0)
    scheduler.register_node(_register_request("node-a"))
    scheduler.acquire_node(session_id="lost")
    clock.advance(299.0)
    assert scheduler.heartbeat("node-a", metrics=NodeStageMetrics()).dispatch_reservations == 1
    clock.advance(2.0)
    assert scheduler.heartbeat("node-a", metrics=NodeStageMetrics()).dispatch_reservations == 0


def test_projected_overflow_waits_centrally_and_binds_to_first_free_host() -> None:
    clock = _Clock()
    scheduler = _projected(clock)
    for node_id in ("node-a", "node-b"):
        scheduler.register_node(_register_request(node_id))
        scheduler.heartbeat(node_id, metrics=NodeStageMetrics(run_inflight=16))
    # 16 running + 4 promised = 20 = max_run + max_init per host.
    granted = [scheduler.acquire_node(session_id=f"s{i}") for i in range(8)]
    assert all(node is not None for node in granted)
    assert Counter(node.node_id for node in granted) == {"node-a": 4, "node-b": 4}
    assert scheduler.acquire_node(session_id="wait-1") is None
    assert scheduler.acquire_node(session_id="wait-1") is None  # cached answer
    for index in range(8):
        scheduler.confirm_dispatch(granted[index].node_id, session_id=f"s{index}")
    clock.advance(10.0)
    # node-b finished 6 runs (now in POSTRUN) and started its 4 promised ones.
    scheduler.heartbeat(
        "node-b", metrics=NodeStageMetrics(run_inflight=14, postrun_inflight=6)
    )
    assert scheduler.acquire_node(session_id="wait-1").node_id == "node-b"


def test_projected_never_exceeds_legacy_total_or_postrun_limits() -> None:
    scheduler = _projected()
    scheduler.register_node(_register_request("full-total"))
    scheduler.heartbeat(
        "full-total", metrics=NodeStageMetrics(run_inflight=4, postrun_queue_depth=8,
                                               postrun_inflight=8, init_inflight=8)
    )
    scheduler.register_node(_register_request("postrun-backlog", max_postrun_workers=2))
    scheduler.heartbeat("postrun-backlog", metrics=NodeStageMetrics(postrun_queue_depth=4))
    assert scheduler.acquire_node(session_id="x") is None


def test_projected_extra_admission_override() -> None:
    scheduler = _projected(projected_extra_admission=0)
    scheduler.register_node(_register_request("node-a"))
    granted = [scheduler.acquire_node(session_id=f"s{i}") for i in range(17)]
    assert sum(node is not None for node in granted) == 16


def test_projected_host_failure_stale_and_drain_paths_match_legacy() -> None:
    clock = _Clock()
    scheduler = _projected(clock)
    for node_id in ("node-a", "node-b", "node-c"):
        scheduler.register_node(_register_request(node_id))
    # Stale heartbeat -> ineligible (same health rule as legacy).
    scheduler._nodes["node-c"].last_heartbeat = datetime.now(timezone.utc) - timedelta(minutes=10)
    placed = {scheduler.acquire_node(session_id=f"s{i}").node_id for i in range(6)}
    assert placed == {"node-a", "node-b"}
    assert scheduler.get_node("node-c").healthy is False
    # Draining nodes get nothing new and are removed once nothing is pending.
    scheduler.drain_node("node-a")
    assert all(
        scheduler.acquire_node(session_id=f"d{i}").node_id == "node-b" for i in range(3)
    )
    for index in range(6):
        scheduler.release_reservation("node-a", session_id=f"s{index}")
    assert scheduler.get_node("node-a") is None
    # A dispatch failure releases + marks unhealthy, invalidating any cache.
    scheduler.release_reservation("node-b", session_id="d0")
    assert scheduler.mark_unhealthy("node-b").healthy is False
    # Re-registration (gateway restart) resets reservations like legacy.
    assert scheduler.register_node(_register_request("node-b")).dispatch_reservations == 0


def test_projected_no_capacity_cache_is_invalidated_by_state_changes() -> None:
    clock = _Clock()
    scheduler = _projected(clock, projected_extra_admission=0)
    scheduler.register_node(_register_request("node-a", max_run_workers=1))
    assert scheduler.acquire_node(session_id="s1") is not None
    assert scheduler.acquire_node(session_id="s2") is None
    scheduler.release_reservation("node-a", session_id="s1")
    assert scheduler.acquire_node(session_id="s2") is not None
    assert scheduler.acquire_node(session_id="s3") is None
    clock.advance(1.5)  # cache also expires with time
    scheduler._nodes["node-a"].projected_pending.clear()  # (simulate out-of-band change)
    scheduler._nodes["node-a"].dispatch_reservations = 0
    assert scheduler.acquire_node(session_id="s3") is not None


def test_decision_logs_are_rate_limited_and_summarised(caplog) -> None:
    clock = _Clock()
    scheduler = NodeScheduler(
        mode="projected", clock=clock, decision_log_per_second=1.0, summary_interval_seconds=30.0,
    )
    _fleet(scheduler, count=4)
    with caplog.at_level("INFO", logger=balancer_module.__name__):
        for index in range(20):
            scheduler.acquire_node(session_id=f"s{index}")
        clock.advance(31.0)
        scheduler.acquire_node(session_id="last")
    lines = [record.getMessage() for record in caplog.records]
    decisions = [line for line in lines if line.startswith("Rollout balancer decision")]
    summaries = [line for line in lines if line.startswith("Rollout balancer summary")]
    assert len(decisions) == 2
    assert "suppressed=19" in decisions[-1] and "mode=projected" in decisions[-1]
    assert len(summaries) == 1 and "decisions=21" in summaries[0]
    assert "max_per_node=6" in summaries[0] and "nodes_assigned=4" in summaries[0]


def test_resolve_balancer_mode_precedence_and_validation(monkeypatch) -> None:
    monkeypatch.delenv("POLAR_ROLLOUT_BALANCER_MODE", raising=False)
    monkeypatch.delenv("POLAR_ROLLOUT_BALANCER_PROJECTED_EXTRA_ADMISSION", raising=False)
    assert resolve_balancer_mode(None) == ("legacy", "default")
    assert resolve_balancer_mode("projected")[0] == "projected"
    monkeypatch.setenv("POLAR_ROLLOUT_BALANCER_MODE", "legacy")
    assert resolve_balancer_mode("projected") == ("legacy", "env:POLAR_ROLLOUT_BALANCER_MODE")
    monkeypatch.setenv("POLAR_ROLLOUT_BALANCER_MODE", "fastest")
    with pytest.raises(ValueError):
        resolve_balancer_mode(None)
    with pytest.raises(ValueError):
        NodeScheduler(mode="fastest")
    assert resolve_projected_extra_admission(3) == 3
    monkeypatch.setenv("POLAR_ROLLOUT_BALANCER_PROJECTED_EXTRA_ADMISSION", "0")
    assert resolve_projected_extra_admission(3) == 0
