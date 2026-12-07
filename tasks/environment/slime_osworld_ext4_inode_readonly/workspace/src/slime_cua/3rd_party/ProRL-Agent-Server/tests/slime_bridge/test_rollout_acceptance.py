from __future__ import annotations

import asyncio
import gzip
import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest

import slime_bridge.rollout as rollout_module
from slime_bridge.rollout import (
    AsyncPolarRolloutWorker,
    PolarRolloutSchedulerError,
    _CompletedGroup,
    _completed_trainable_session_count,
    _low_complete_accept_fraction_rejection_reason,
    _quiesce_timeout_seconds,
    _submit_and_wait_for_task,
    _validate_episode_policy_versions,
    abort_policy_update,
    commit_policy_update,
    finish_policy_update,
    generate_rollout_polar_async,
    prepare_policy_update,
)


def _config(threshold: float) -> SimpleNamespace:
    return SimpleNamespace(min_complete_accept_fraction=threshold)


def _task_result(statuses: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        task_id="task-1",
        results=[
            SimpleNamespace(session_id=f"session-{i}", status=status)
            for i, status in enumerate(statuses)
        ],
    )


def _sample(
    session_index: int,
    *,
    loss_mask: list[int] | None = None,
    remove_sample: bool = False,
) -> SimpleNamespace:
    loss_mask = [1] if loss_mask is None else loss_mask
    return SimpleNamespace(
        loss_mask=loss_mask,
        response_length=len(loss_mask),
        remove_sample=remove_sample,
        metadata={"polar": {"session_id": f"session-{session_index}"}},
    )


def _all_error_samples(statuses):
    samples = []
    for i, status in enumerate(statuses):
        sample = _sample(i, loss_mask=[0])
        sample.status = "FAILED"
        sample.metadata["polar"].update(session_status=status, trajectory_status="ERROR")
        samples.append(sample)
    return samples


def test_opt_in_all_error_group_keeps_each_failed_episode_fully_masked() -> None:
    statuses = ["ERROR", "TIMEOUT"]
    config = SimpleNamespace(accept_all_error_groups=True)
    result = _task_result(statuses)
    samples = _all_error_samples(statuses)
    assert rollout_module._accept_masked_all_error_group(config, result, samples)
    # Multiple independent turns per episode do not multiply outcome counts.
    assert rollout_module._accept_masked_all_error_group(config, result, samples + [samples[0]])
    assert not rollout_module._accept_masked_all_error_group(SimpleNamespace(), result, samples)


@pytest.mark.parametrize("mutation", ["trainable", "removed_but_unmasked", "wrong_status", "missing_episode", "completed_result", "metadata_mismatch"])
def test_all_error_admission_fails_closed(mutation) -> None:
    statuses = ["ERROR", "ERROR"]
    result = _task_result(statuses)
    samples = _all_error_samples(statuses)
    if mutation in {"trainable", "removed_but_unmasked"}:
        samples[0].loss_mask = [1]
        samples[0].remove_sample = mutation == "removed_but_unmasked"
    elif mutation == "wrong_status":
        samples[0].status = "COMPLETED"
    elif mutation == "missing_episode":
        samples.pop()
    elif mutation == "completed_result":
        result.results[0].status = "COMPLETED"
    else:
        samples[0].metadata["polar"]["session_status"] = "TIMEOUT"
    assert not rollout_module._accept_masked_all_error_group(
        SimpleNamespace(accept_all_error_groups=True), result, samples
    )


def test_all_masked_batch_cannot_produce_fake_optimizer_progress() -> None:
    bad = _all_error_samples(["ERROR", "ERROR"])
    with pytest.raises(PolarRolloutSchedulerError, match="refusing an empty optimizer step"):
        rollout_module._require_trainable_batch([bad, bad])
    rollout_module._require_trainable_batch([bad, [_sample(0)]])


def test_submit_attempt_admits_error_group_without_retry_but_keeps_default_guard(monkeypatch) -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker.args = SimpleNamespace(seq_length=49152)
    worker.config = SimpleNamespace(
        callback_enabled=False, rollout_server_url="http://unused", poll_interval=0.01,
        allow_mixed_policy_episode=False, accept_all_error_groups=True,
        min_complete_accept_fraction=1.0,
    )
    worker._state_lock = threading.RLock()
    worker._policy_version = 0
    worker._metrics = {}
    worker._terminal_fetch_semaphore = None
    worker._terminal_conversion_semaphore = None
    worker._task_rejection_reason = lambda result, group: None
    statuses = ["ERROR", "TIMEOUT"]
    result = _task_result(statuses)
    samples = _all_error_samples(statuses)
    async def finished(*args, **kwargs):
        return result
    monkeypatch.setattr(rollout_module, "_submit_and_wait_for_task", finished)
    monkeypatch.setattr(rollout_module, "_build_task_payload", lambda **kwargs: {"task_id": "task-1"})
    validations = []
    def validate(*args, **kwargs):
        validations.append(kwargs)
        return SimpleNamespace(mixed_sessions=0)
    monkeypatch.setattr(rollout_module, "_validate_episode_policy_versions", validate)
    monkeypatch.setattr(rollout_module, "_convert_task_result_to_samples", lambda *args, **kwargs: samples)
    pending = rollout_module._PendingGroup(
        group_id=1, group=[_sample(0), _sample(1)], submitted_rollout_id=0,
        policy_version=0, target_rollout_id=0, session_cost=2,
    )
    completed = asyncio.run(worker._submit_attempt(None, pending))
    assert completed.samples is samples
    assert completed.session_count == 2
    assert worker._metrics["polar/accepted_all_error_groups"] == 1
    assert worker._metrics["polar/accepted_all_error_sessions"] == 2
    assert all(s.metadata["polar"]["accepted_all_error_group"] for s in samples)
    assert len(validations) == 1  # Version validation was not bypassed.
    worker.config.accept_all_error_groups = False
    with pytest.raises(PolarRolloutSchedulerError, match="zero trainable tokens"):
        asyncio.run(worker._submit_attempt(None, pending))


def test_complete_accept_fraction_rejects_group_below_threshold() -> None:
    task_result = _task_result(["COMPLETED"] * 12 + ["TIMEOUT"] * 4)
    samples = [_sample(i) for i in range(12)] + [
        _sample(i, loss_mask=[0], remove_sample=True)
        for i in range(12, 16)
    ]

    reason = _low_complete_accept_fraction_rejection_reason(
        _config(0.8),
        task_result,
        samples,
    )

    assert "12/16" in reason
    assert "requires >= 13" in reason


def test_complete_accept_fraction_accepts_group_at_threshold() -> None:
    task_result = _task_result(["COMPLETED"] * 13 + ["TIMEOUT"] * 3)
    samples = [_sample(i) for i in range(13)] + [
        _sample(i, loss_mask=[0], remove_sample=True)
        for i in range(13, 16)
    ]

    assert (
        _low_complete_accept_fraction_rejection_reason(
            _config(0.8),
            task_result,
            samples,
        )
        is None
    )


def test_complete_accept_fraction_requires_trainable_completed_sessions() -> None:
    task_result = _task_result(["COMPLETED"] * 13 + ["TIMEOUT"] * 3)
    samples = [_sample(i) for i in range(12)]
    samples.append(_sample(12, loss_mask=[0]))
    samples.extend(
        _sample(i, loss_mask=[0], remove_sample=True)
        for i in range(13, 16)
    )

    assert _completed_trainable_session_count(task_result, samples) == 12
    assert (
        _low_complete_accept_fraction_rejection_reason(
            _config(0.8),
            task_result,
            samples,
        )
        is not None
    )


def test_quiesce_timeout_uses_request_timeout_fallback() -> None:
    args = SimpleNamespace(
        polar_quiesce_timeout=None,
        polar_request_timeout=123,
    )

    assert _quiesce_timeout_seconds(args) == 123.0


def test_policy_update_hooks_quiesce_only_at_update_boundary(monkeypatch) -> None:
    events: list[object] = []

    class Worker:
        config = SimpleNamespace(allow_mixed_policy_episode=False)

        def pause_admission(self):
            events.append("pause_admission")

        def wait_until_idle(self, *, timeout_seconds):
            events.append(("wait_until_idle", timeout_seconds))

        def record_quiesce_ms(self, duration_ms):
            events.append("record_quiesce_ms")

        def update_policy_version(self, policy_version):
            events.append(("update_policy_version", policy_version))

        def set_rollout_context(self, rollout_id):
            events.append(("set_rollout_context", rollout_id))

        def resume_admission(self):
            events.append("resume_admission")

    worker = Worker()
    monkeypatch.setattr(rollout_module, "_global_async_worker", worker)
    monkeypatch.setattr(
        rollout_module,
        "_pause_gateway_generation",
        lambda _args: events.append("pause_gateway"),
    )
    monkeypatch.setattr(
        rollout_module,
        "_resume_gateway_generation",
        lambda _args: events.append("resume_gateway"),
    )
    args = SimpleNamespace(
        polar_quiesce_timeout=17,
        polar_request_timeout=99,
        num_rollout=10,
    )

    prepare_policy_update(args, 8)
    assert events[:3] == [
        "pause_admission",
        ("wait_until_idle", 17.0),
        "record_quiesce_ms",
    ]
    assert events[3] == "pause_gateway"

    commit_policy_update(args, 8)
    finish_policy_update(args, 8)
    assert events[4:] == [
        ("update_policy_version", 8),
        ("set_rollout_context", 8),
        "resume_gateway",
        "resume_admission",
    ]

    events.clear()
    abort_policy_update(args, 9)
    assert events == ["resume_gateway", "resume_admission"]


def test_final_policy_update_keeps_local_admission_paused(monkeypatch) -> None:
    events: list[object] = []

    class Worker:
        config = SimpleNamespace(allow_mixed_policy_episode=False)

        def update_policy_version(self, policy_version):
            events.append(("update_policy_version", policy_version))

        def set_rollout_context(self, rollout_id):
            events.append(("set_rollout_context", rollout_id))

        def resume_admission(self):
            events.append("resume_admission")

    monkeypatch.setattr(rollout_module, "_global_async_worker", Worker())
    monkeypatch.setattr(
        rollout_module,
        "_resume_gateway_generation",
        lambda _args: events.append("resume_gateway"),
    )

    commit_policy_update(SimpleNamespace(num_rollout=10), 10)
    finish_policy_update(SimpleNamespace(num_rollout=10), 10)

    assert events == [
        ("update_policy_version", 10),
        ("set_rollout_context", 10),
        "resume_gateway",
    ]


def test_gateway_pause_is_optional_after_worker_quiescence(monkeypatch) -> None:
    events = []

    class Worker:
        config = SimpleNamespace(allow_mixed_policy_episode=False)

        def pause_admission(self):
            events.append("pause")

        def wait_until_idle(self, *, timeout_seconds):
            events.append(("wait", timeout_seconds))

        def record_quiesce_ms(self, _duration_ms):
            events.append("timed")

        def resume_admission(self):
            events.append("resume")

    monkeypatch.setattr(rollout_module, "_global_async_worker", Worker())
    monkeypatch.setattr(rollout_module, "_resolve_gateway_url", lambda _args: None)

    args = SimpleNamespace(polar_quiesce_timeout=3, polar_request_timeout=9)
    prepare_policy_update(args, 1)
    assert events == ["pause", ("wait", 3.0), "timed"]

    abort_policy_update(args, 1)
    assert events[-1] == "resume"


def test_mixed_policy_update_waits_for_admission_not_whole_episodes(monkeypatch) -> None:
    events: list[object] = []

    class Worker:
        config = SimpleNamespace(allow_mixed_policy_episode=True)

        def pause_admission(self):
            events.append("pause_admission")

        def wait_until_admission_paused(self, *, timeout_seconds):
            events.append(("wait_admission", timeout_seconds))

        def wait_until_idle(self, **_kwargs):  # pragma: no cover
            raise AssertionError("mixed-policy update must not wait for episodes")

        def record_quiesce_ms(self, _duration_ms):
            events.append("record_wait")

        def resume_admission(self):
            events.append("resume_admission")

    monkeypatch.setattr(rollout_module, "_global_async_worker", Worker())
    monkeypatch.setattr(
        rollout_module,
        "_pause_gateway_generation",
        lambda _args: events.append("pause_gateway"),
    )
    monkeypatch.setattr(
        rollout_module,
        "_resume_gateway_generation",
        lambda _args: events.append("resume_gateway"),
    )
    args = SimpleNamespace(polar_quiesce_timeout=11, polar_request_timeout=99)

    prepare_policy_update(args, 1)
    assert events == [
        "pause_admission",
        ("wait_admission", 11.0),
        "record_wait",
        "pause_gateway",
    ]
    abort_policy_update(args, 1)
    # A multi-chunk update has no rollback. Failure must keep both admission
    # and generation closed until the serving fleet is reloaded. Re-closing is
    # intentional because a late finish/resume failure may have opened them.
    assert events == [
        "pause_admission",
        ("wait_admission", 11.0),
        "record_wait",
        "pause_gateway",
        "pause_admission",
        "pause_gateway",
    ]


def test_generate_returns_ready_batch_without_quiescing(monkeypatch) -> None:
    sample = SimpleNamespace(
        reward={"score": 1.0},
        metadata={},
        rollout_log_probs=None,
    )
    completed = _CompletedGroup(
        group_id=0,
        group=[sample],
        samples=[sample],
        task_id="task-1",
        submitted_rollout_id=0,
        policy_version=0,
        target_rollout_id=0,
        session_count=1,
    )

    class Worker:
        config = SimpleNamespace(reward_key="score")

        def begin_batch_collection(self, rollout_id):
            assert rollout_id == 0

        def set_rollout_context(self, rollout_id):
            assert rollout_id == 0

        def drain_completed(self, *, max_groups, rollout_id):
            assert max_groups == 1 and rollout_id == 0
            return [completed]

        def queue_size(self):
            return 0

        def snapshot_metrics(self):
            return {}

        def pause_admission(self):  # pragma: no cover - regression guard
            raise AssertionError("batch collection must not pause admission")

        def wait_until_idle(self, **_kwargs):  # pragma: no cover - regression guard
            raise AssertionError("batch collection must not wait for in-flight episodes")

        def update_policy_version(self, _version):  # pragma: no cover - regression guard
            raise AssertionError("batch collection must not publish a policy version")

        def resume_admission(self):  # pragma: no cover - regression guard
            raise AssertionError("batch collection must not alter update admission state")

    class Output:
        def __init__(self, *, samples, metrics):
            self.samples = samples
            self.metrics = metrics

    monkeypatch.setattr(rollout_module, "get_global_async_worker", lambda *_args: Worker())
    monkeypatch.setattr(rollout_module, "_load_rollout_train_output_type", lambda: Output)
    monkeypatch.setattr(rollout_module, "_maybe_dump_longest_trace_artifact", lambda *_args: None)

    output = generate_rollout_polar_async(
        SimpleNamespace(rollout_batch_size=1),
        rollout_id=0,
        data_source=object(),
    )
    assert output.samples == [[sample]]
    assert output.metrics["polar/rollout_collect_ms"] >= 0


def test_pause_admission_closes_in_progress_admission_race() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._active_groups = 0
    worker._active_sessions = 0
    worker._fatal_error = None
    worker._metrics = {}
    worker._batch_size = 1
    worker._completed_buffer_size = 0
    worker._completed_by_rollout = {}
    worker._handoff_leased_groups = 0
    worker._policy_admitted_groups = 0
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=2,
        max_session_concurrency=2,
        max_async_level=2,
        rollouts_per_policy=None,
    )

    assert worker._begin_admission({}, 0)
    worker.pause_admission()
    assert not worker._begin_admission({}, 0)

    finished = threading.Event()

    def wait_for_idle():
        worker.wait_until_idle(timeout_seconds=1)
        finished.set()

    waiter = threading.Thread(target=wait_for_idle)
    waiter.start()
    time.sleep(0.05)
    assert not finished.is_set()
    worker._end_admission()
    waiter.join(timeout=1)
    assert finished.is_set()


def test_mixed_policy_boundary_does_not_wait_for_active_sessions() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._fatal_error = None
    worker._admission_in_progress = 1
    worker._active_groups = 7
    worker._active_sessions = 56

    finished = threading.Event()

    def wait_for_admission():
        worker.wait_until_admission_paused(timeout_seconds=1)
        finished.set()

    waiter = threading.Thread(target=wait_for_admission)
    waiter.start()
    time.sleep(0.05)
    assert not finished.is_set()
    with worker._state_lock:
        worker._admission_in_progress = 0
    waiter.join(timeout=1)
    assert finished.is_set()
    assert worker._active_groups == 7
    assert worker._active_sessions == 56


def test_handoff_lease_blocks_next_next_batch_until_successor_is_requested() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._metrics = {}
    worker._batch_size = 2
    worker._completed_buffer_size = 0
    worker._completed_by_rollout = {}
    worker._handoff_leased_groups = 2
    worker._policy_admitted_groups = 0
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=2,
        max_session_concurrency=8,
        max_async_level=1,
        rollouts_per_policy=None,
    )

    # A complete handoff batch still owns both bounded slots, so the worker
    # cannot create speculative rollout N+2 while N+1 is merely waiting at the
    # policy-update boundary.
    assert not worker._begin_admission({}, 0)

    # The async driver's explicit request for the successor releases the lease
    # and restores the normal one-batch lookahead during actor training.
    worker.begin_batch_collection(rollout_id=2)
    assert worker._handoff_leased_groups == 0
    assert worker._begin_admission({}, 0)
    worker._end_admission()
    assert worker._metrics["polar/scheduler/handoff_lease_releases"] == 2.0


def test_resume_initializes_monotonic_group_counter(monkeypatch) -> None:
    monkeypatch.setattr(
        rollout_module,
        "resolve_polar_slime_config",
        lambda _args: SimpleNamespace(max_async_level=1),
    )
    worker = AsyncPolarRolloutWorker(
        SimpleNamespace(start_rollout_id=5, rollout_batch_size=2),
        SimpleNamespace(),
    )
    assert worker._group_counter == 10
    assert worker._current_rollout_id == 5
    assert worker._policy_version == 5
    assert worker._policy_admitted_groups == 0


def test_failed_group_retries_same_frontier_selection(monkeypatch) -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._running = True
    worker._state_lock = threading.RLock()
    worker._metrics = {}
    worker._consecutive_dropped_groups = 0
    worker.config = SimpleNamespace(max_consecutive_dropped_groups=4)
    requeued = []
    worker.deferred_queue = SimpleNamespace(put=requeued.append)

    async def fail(_client, _pending, *, terminal_client=None):
        del terminal_client
        raise RuntimeError("transient rollout failure")

    async def no_sleep(_seconds):
        return None

    worker._submit_attempt = fail
    worker._terminal_conversion_semaphore = None
    monkeypatch.setattr(rollout_module.asyncio, "sleep", no_sleep)
    group = [object()]
    pending = rollout_module._PendingGroup(
        group_id=7,
        group=group,
        submitted_rollout_id=0,
        policy_version=0,
        target_rollout_id=0,
        session_cost=1,
    )

    asyncio.run(worker._submit_and_collect(object(), pending))

    assert len(requeued) == 1
    assert requeued[0].group is group
    assert requeued[0].retry_count == 1
    assert requeued[0].target_rollout_id == 0
    assert requeued[0].policy_version == 0
    assert worker._metrics["polar/retried_groups"] == 1.0


def _macro_completed(target_rollout_id: int, group_id: int, policy_version: int = 0):
    sample = SimpleNamespace(metadata={}, train_metadata=None)
    return _CompletedGroup(
        group_id=group_id,
        group=[sample],
        samples=[sample],
        task_id=f"task-{group_id}",
        submitted_rollout_id=target_rollout_id,
        policy_version=policy_version,
        target_rollout_id=target_rollout_id,
        session_count=1,
    )


def test_macro_policy_handoff_is_ordered_by_logical_rollout() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._fatal_error = None
    worker._completed_buffer = rollout_module.deque()
    worker._completed_by_rollout = {}
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker.output_queue = queue.Queue()
    worker.config = SimpleNamespace(
        rollouts_per_policy=5,
        max_off_policy_steps=4,
    )

    # A later batch can finish first, but rollout 0 must not consume it.
    worker.output_queue.put(_macro_completed(rollout_id := 1, group_id=10))
    worker.output_queue.put(_macro_completed(target_rollout_id=0, group_id=0))
    accepted0 = worker.drain_completed(max_groups=1, rollout_id=0)
    assert [item.group_id for item in accepted0] == [0]
    assert worker._completed_buffer_size == 1

    accepted1 = worker.drain_completed(max_groups=1, rollout_id=rollout_id)
    assert [item.group_id for item in accepted1] == [10]
    assert worker._completed_buffer_size == 0
    assert accepted1[0].samples[0].train_metadata["policy_staleness"] == 1


def test_macro_policy_admission_budget_resets_only_after_weight_sync() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._policy_version = 0
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker._metrics = {}
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=80,
        max_session_concurrency=640,
        max_async_level=5,
        rollouts_per_policy=5,
    )

    assert not worker._begin_admission({}, 0)
    worker.update_policy_version(5)
    assert worker._policy_version == 5
    assert worker._policy_admitted_groups == 0
    assert worker._begin_admission({}, 0)
    worker._end_admission()


def test_mixed_policy_admission_window_slides_one_batch_per_update() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._policy_version = 0
    worker._admission_window_start_rollout = 0
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker._metrics = {}
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=80,
        max_session_concurrency=640,
        max_async_level=5,
        rollouts_per_policy=None,
        rollout_admission_window=5,
        allow_mixed_policy_episode=True,
    )

    assert not worker._begin_admission({}, 0)
    for version in range(1, 5):
        worker.update_policy_version(version)
        assert worker._policy_admitted_groups == 64
        assert worker._admission_window_start_rollout == version

        targets = []
        policies = []
        for _ in range(16):
            assert worker._begin_admission({}, 0)
            with worker._state_lock:
                policies.append(worker._policy_version)
                targets.append(
                    worker._admission_window_start_rollout
                    + worker._policy_admitted_groups // worker._batch_size
                )
                worker._policy_admitted_groups += 1
            worker._end_admission()
        assert targets == [version + 4] * 16
        assert policies == [version] * 16
        assert not worker._begin_admission({}, 0)

    worker.update_policy_version(5)
    assert worker._policy_admitted_groups == 64
    assert worker._admission_window_start_rollout == 5
    # A repeated/regressed notification must not open additional capacity.
    worker.update_policy_version(5)
    worker.update_policy_version(4)
    assert worker._policy_admitted_groups == 64
    assert worker._admission_window_start_rollout == 5


def test_mixed_policy_sliding_window_preserves_partial_target_batch() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._policy_version = 0
    worker._admission_window_start_rollout = 0
    # Targets 0..3 are complete and target 4 has six admitted groups.
    worker._policy_admitted_groups = 70
    worker._batch_size = 16
    worker.config = SimpleNamespace(
        rollout_admission_window=5,
        rollouts_per_policy=None,
        allow_mixed_policy_episode=True,
    )

    worker.update_policy_version(1)

    assert worker._admission_window_start_rollout == 1
    assert worker._policy_admitted_groups == 54
    # Ten more groups finish target 4; only then does target 5 start.
    targets = []
    for _ in range(11):
        targets.append(
            worker._admission_window_start_rollout
            + worker._policy_admitted_groups // worker._batch_size
        )
        worker._policy_admitted_groups += 1
    assert targets == [4] * 10 + [5]


def test_mixed_policy_sliding_window_respects_owned_capacity() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._policy_version = 0
    worker._admission_window_start_rollout = 0
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 80
    worker._metrics = {}
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=80,
        max_session_concurrency=640,
        max_async_level=5,
        rollouts_per_policy=None,
        rollout_admission_window=5,
        allow_mixed_policy_episode=True,
    )

    worker.update_policy_version(1)
    assert worker._policy_admitted_groups == 64
    # Budget opened, but ownership has not yet released the consumed batch.
    assert not worker._begin_admission({}, 0)

    worker._handoff_leased_groups = 64
    active = {}
    for _ in range(16):
        assert worker._begin_admission(active, 0)
        worker._policy_admitted_groups += 1
        worker._end_admission()
        active[object()] = None
    assert len(active) + worker._handoff_leased_groups == 80
    assert not worker._begin_admission(active, 0)


def test_mixed_policy_sliding_window_handles_policy_version_jump() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._policy_version = 0
    worker._admission_window_start_rollout = 0
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker.config = SimpleNamespace(
        rollout_admission_window=5,
        rollouts_per_policy=None,
        allow_mixed_policy_episode=True,
    )

    worker.update_policy_version(3)
    assert worker._policy_version == 3
    assert worker._admission_window_start_rollout == 3
    assert worker._policy_admitted_groups == 32
    assert (
        worker._admission_window_start_rollout
        + worker._policy_admitted_groups // worker._batch_size
    ) == 5

    worker.update_policy_version(10)
    assert worker._policy_version == 10
    assert worker._admission_window_start_rollout == 10
    assert worker._policy_admitted_groups == 0


def test_mixed_policy_sliding_window_shrinks_at_finite_run_end() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker.args = SimpleNamespace(num_rollout=7)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._policy_version = 2
    worker._admission_window_start_rollout = 2
    # Targets 2..6 have already been admitted. The nominal next target 7 is
    # outside range(0, num_rollout) and must never reach the CPU fleet.
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker._metrics = {}
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: True, qsize=lambda: 0)
    worker.config = SimpleNamespace(
        max_concurrency=80,
        max_session_concurrency=640,
        max_async_level=5,
        rollouts_per_policy=None,
        rollout_admission_window=5,
        allow_mixed_policy_episode=True,
    )

    worker.update_policy_version(3)
    assert worker._policy_admitted_groups == 64
    assert not worker._begin_admission({}, 0)

    # A retry of an already-admitted final-range group remains legal.
    worker.deferred_queue = SimpleNamespace(empty=lambda: False, qsize=lambda: 1)
    assert worker._begin_admission({}, 0)
    worker._end_admission()


def test_worker_group_counter_does_not_reuse_discarded_speculation(monkeypatch) -> None:
    monkeypatch.setattr(
        rollout_module,
        "resolve_polar_slime_config",
        lambda _args: SimpleNamespace(max_async_level=5),
    )
    args = SimpleNamespace(rollout_batch_size=16, start_rollout_id=5)
    data_source = SimpleNamespace(sample_group_index=144)

    worker = AsyncPolarRolloutWorker(args, data_source)

    # start_rollout_id*batch would be only 80; persisted data-source counters
    # include discarded targets 5..8 and therefore own the stronger bound.
    assert worker._group_counter == 144


def test_mixed_policy_staleness_is_annotated_per_turn() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._fatal_error = None
    worker._completed_buffer = rollout_module.deque()
    worker._completed_by_rollout = {}
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker.output_queue = queue.Queue()
    worker.config = SimpleNamespace(
        rollouts_per_policy=None,
        rollout_admission_window=5,
        allow_mixed_policy_episode=True,
        max_off_policy_steps=1000,
    )
    old_turn = SimpleNamespace(
        metadata={}, train_metadata=None, weight_versions=["1"], loss_mask=[1]
    )
    new_turn = SimpleNamespace(
        metadata={}, train_metadata=None, weight_versions=["4"], loss_mask=[1]
    )
    completed = _CompletedGroup(
        group_id=1,
        group=[object()],
        samples=[old_turn, new_turn],
        task_id="mixed",
        submitted_rollout_id=0,
        policy_version=0,
        target_rollout_id=3,
        session_count=1,
    )
    worker.output_queue.put(completed)

    accepted = worker.drain_completed(max_groups=1, rollout_id=3)

    assert accepted == [completed]
    assert old_turn.train_metadata["policy_version"] == 0
    assert old_turn.train_metadata["policy_staleness"] == 3
    assert new_turn.train_metadata["policy_version"] == 3
    assert new_turn.train_metadata["policy_staleness"] == 0
    assert old_turn.train_metadata["admission_policy_version"] == 0


def test_macro_policy_retry_bypasses_new_group_budget() -> None:
    worker = AsyncPolarRolloutWorker.__new__(AsyncPolarRolloutWorker)
    worker._state_lock = threading.RLock()
    worker._admission_paused = False
    worker._admission_in_progress = 0
    worker._policy_admitted_groups = 80
    worker._batch_size = 16
    worker._completed_buffer_size = 0
    worker._handoff_leased_groups = 0
    worker.output_queue = SimpleNamespace(qsize=lambda: 0)
    worker.deferred_queue = SimpleNamespace(empty=lambda: False, qsize=lambda: 1)
    worker.config = SimpleNamespace(
        max_concurrency=80,
        max_session_concurrency=640,
        max_async_level=5,
        rollouts_per_policy=5,
    )

    assert worker._begin_admission({}, 0)
    worker._end_admission()


def test_episode_weight_versions_support_explicit_monotonic_mixing() -> None:
    def result(versions):
        traces = [
            SimpleNamespace(metadata={"sglang_meta_info": {"weight_version": version}})
            if version is not None
            else SimpleNamespace(metadata={"sglang_meta_info": {}})
            for version in versions
        ]
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    session_id="session-1",
                    trajectory=SimpleNamespace(traces=traces),
                )
            ]
        )

    summary = _validate_episode_policy_versions(result(["4", 4, "4"]))
    assert summary.mixed_sessions == 0
    _validate_episode_policy_versions(
        result(["4", 4, "4"]), expected_weight_version=4
    )
    _validate_episode_policy_versions(result([None, None]))
    with pytest.raises(PolarRolloutSchedulerError, match="crossed a serving policy"):
        _validate_episode_policy_versions(result(["4", "5"]))
    with pytest.raises(PolarRolloutSchedulerError, match="without a behavior-policy"):
        _validate_episode_policy_versions(result(["4", None]))

    mixed = _validate_episode_policy_versions(
        result(["4", "4", "5", "6"]),
        expected_weight_version=4,
        allow_mixed_policy_episode=True,
        require_weight_versions=True,
    )
    assert mixed.mixed_sessions == 1
    assert mixed.version_transitions == 2
    assert mixed.versions == (4, 5, 6)

    for versions, match in (
        (["5", "4"], "moved backwards"),
        (["4", None], "without a behavior-policy"),
    ):
        with pytest.raises(PolarRolloutSchedulerError, match=match):
            _validate_episode_policy_versions(
                result(versions),
                allow_mixed_policy_episode=True,
                require_weight_versions=True,
            )

    with pytest.raises(PolarRolloutSchedulerError, match="without a behavior-policy"):
        _validate_episode_policy_versions(
            result([None, None]),
            expected_weight_version=4,
            allow_mixed_policy_episode=True,
            require_weight_versions=True,
        )
    with pytest.raises(PolarRolloutSchedulerError, match="unexpected serving policy"):
        _validate_episode_policy_versions(
            result(["3", "3"]), expected_weight_version=4
        )
    with pytest.raises(PolarRolloutSchedulerError, match="future serving policy"):
        _validate_episode_policy_versions(
            result(["4", "5"]),
            expected_weight_version=4,
            maximum_weight_version=4,
            allow_mixed_policy_episode=True,
            require_weight_versions=True,
        )


def test_task_submission_is_always_compact_gzip_for_relay(monkeypatch) -> None:
    import httpx
    from slime_bridge import submission
    from polar.rollout.submission import DIGEST_HEADER, SUBMIT_PATH
    class Response:
        def __init__(self, payload: dict, *, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code
            self.content = json.dumps(payload).encode()
            self.headers = {"content-length": str(len(self.content))}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class Client:
        submitted: dict | None = None
        get_urls: list[str] = []

        async def get(self, url: str, **kwargs) -> Response:
            assert kwargs["timeout"] == 300.0
            self.get_urls.append(url)
            if url.endswith("/rollout/task/relay-task/status"):
                return Response(
                    {
                        "task_id": "relay-task",
                        "status": "completed",
                        "total_sessions": 0,
                        "completed_sessions": 0,
                    }
                )
            assert url.endswith("/rollout/task/relay-task")
            return Response(
                {
                    "task_id": "relay-task",
                    "status": "completed",
                    "total_sessions": 0,
                    "completed_sessions": 0,
                    "results": [],
                    "result_paths": [],
                }
            )

    client = Client()
    async def submit_handler(request):
        assert request.url.path == SUBMIT_PATH
        assert request.headers["Content-Encoding"] == "gzip"
        client.submitted = json.loads(gzip.decompress(request.content))
        ack = {"task_id": "relay-task", "status": "running", "submission_protocol": 1,
               "durable": True, "request_digest": request.headers[DIGEST_HEADER]}
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(ack).encode()))
    monkeypatch.setattr(submission, "_fresh_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(submit_handler)))
    payload = {"task_id": "relay-task", "instruction": "x", "agent": {"harness": "dummy"}}
    result = asyncio.run(
        _submit_and_wait_for_task(client, "http://relay", payload, poll_interval=0)
    )

    assert client.submitted == payload
    assert result.task_id == "relay-task"
    assert client.get_urls == [
        "http://relay/rollout/task/relay-task/status",
        "http://relay/rollout/task/relay-task",
    ]
