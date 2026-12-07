"""CPU-only ordered pre-handoff streak gate; no rollout or Ray execution."""
from types import SimpleNamespace as NS
import copy

import pytest

from slime_bridge.format_safety import EpisodeFormatStreak, episode_format_stop_batch_count
from slime_bridge.rollout import _require_format_quality, FormatErrorThresholdExceeded
from slime_bridge.outcome import OutcomeContractError
from slime_bridge.config import resolve_polar_slime_config
from test_format_failure_policy import args


def cfg(n=8):
    return NS(episode_format_stop_threshold=.2, episode_format_warn_threshold=.05,
              episode_format_stop_consecutive_batches=n, format_stop_threshold=None)


def met(bad=45, count=224):
    return {"polar/outcome/episode_count": count, "polar/outcome/model_format_failure/episodes": bad}


def test_eighth_strictly_over_batch_is_first_stop_and_duplicate_does_not_increment():
    state = EpisodeFormatStreak()
    for i in range(65, 72):
        m = met()
        _require_format_quality(cfg(), m, rollout_id=i, streak_state=state)
        assert m["polar/format/terminal_episode_failure_streak"] == i - 64
        _require_format_quality(cfg(), m, rollout_id=i, streak_state=state)
        assert m["polar/format/terminal_episode_failure_streak"] == i - 64
    m = met()
    for _ in range(2):
        with pytest.raises(FormatErrorThresholdExceeded, match="8/8 consecutive"):
            _require_format_quality(cfg(), m, rollout_id=72, streak_state=state)
        assert m["polar/format/terminal_episode_failure_streak"] == 8


@pytest.mark.parametrize("bad", [0, 19, 20])
def test_at_or_below_threshold_resets(bad):
    state = EpisodeFormatStreak()
    for i in range(7):
        assert not state.observe(cfg(), met(21, 100), i)["stop"]
    reset = state.observe(cfg(), met(bad, 100), 7)
    assert reset["consecutive_over_threshold"] == 0
    for i in range(8, 15):
        assert not state.observe(cfg(), met(21, 100), i)["stop"]
    assert state.observe(cfg(), met(21, 100), 15)["stop"]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "8", None])
def test_invalid_required_count_fails(bad):
    with pytest.raises(OutcomeContractError):
        episode_format_stop_batch_count(cfg(bad))
    with pytest.raises(ValueError):
        resolve_polar_slime_config(args(polar_rollout_url="http://localhost", polar_task_template={"agent": {}},
            frontier_exclude_session_errors=True, polar_episode_format_stop_threshold=.2,
            polar_episode_format_stop_consecutive_batches=bad))


@pytest.mark.parametrize("next_id", [64, 67, True, None, -1])
def test_nonconsecutive_or_invalid_ids_do_not_mutate_state(next_id):
    state = EpisodeFormatStreak()
    state.observe(cfg(), met(), 65)
    with pytest.raises(OutcomeContractError):
        state.observe(cfg(), met(), next_id)
    assert state.observe(cfg(), met(), 66)["consecutive_over_threshold"] == 2


def test_changed_duplicate_counts_and_rule_fail_without_mutation():
    state = EpisodeFormatStreak()
    state.observe(cfg(), met(), 65)
    with pytest.raises(OutcomeContractError, match="different counters"):
        state.observe(cfg(), met(46), 65)
    with pytest.raises(OutcomeContractError, match="rule changed"):
        state.observe(cfg(7), met(), 66)
    assert state.observe(cfg(), met(), 66)["consecutive_over_threshold"] == 2


@pytest.mark.parametrize("bad,count", [(0, 0), (225, 224), (-1, 224), (float('nan'), 224), (1.5, 224)])
def test_invalid_counts_never_clear_or_advance_streak(bad, count):
    state = EpisodeFormatStreak()
    state.observe(cfg(), met(), 65)
    with pytest.raises(OutcomeContractError):
        state.observe(cfg(), met(bad, count), 66)
    assert state.observe(cfg(), met(), 66)["consecutive_over_threshold"] == 2


def test_missing_state_or_threshold_fails_and_legacy_one_batch_still_stops():
    with pytest.raises(OutcomeContractError, match="missing stream state"):
        _require_format_quality(cfg(), met(), rollout_id=65)
    with pytest.raises(OutcomeContractError):
        EpisodeFormatStreak().observe(NS(episode_format_stop_consecutive_batches=8), met(), 65)
    with pytest.raises(FormatErrorThresholdExceeded):
        _require_format_quality(cfg(1), met())


def test_config_propagates_new_count_and_preserves_default():
    a = args(polar_rollout_url="http://localhost", polar_task_template={"agent": {}},
             frontier_exclude_session_errors=True, polar_episode_format_stop_threshold=.2)
    assert resolve_polar_slime_config(a).episode_format_stop_consecutive_batches == 1
    a.polar_episode_format_stop_consecutive_batches = 8
    assert resolve_polar_slime_config(a).episode_format_stop_consecutive_batches == 8


def test_actual_entrypoint_hands_off_seven_then_blocks_eighth(monkeypatch):
    import threading
    import slime_bridge.rollout as r
    import slime.observability.lightweight_debug as debug
    from test_episode_format_safety import sample
    samples = [sample(1, True)]
    c = cfg(); c.reward_key = "score"
    worker = NS(config=c, _episode_format_streak=EpisodeFormatStreak(),
        set_rollout_context=lambda _: None, begin_batch_collection=lambda _: None,
        drain_completed=lambda **_: [NS(samples=samples)], queue_size=lambda: 0,
        snapshot_metrics=lambda: {}, _state_lock=threading.RLock(),
        _running=True, _admission_paused=False, _fatal_error=None)
    monkeypatch.setattr(r, "get_global_async_worker", lambda *a: worker)
    monkeypatch.setattr(r, "_extract_sample_reward", lambda *a: 0.)
    monkeypatch.setattr(r, "_polar_extra_metrics", lambda *a: met())
    monkeypatch.setattr(r, "dump_format_examples", lambda *a: None)
    monkeypatch.setattr(r, "_maybe_dump_longest_trace_artifact", lambda *a: None)
    returned = []
    monkeypatch.setattr(r, "_load_rollout_train_output_type", lambda: lambda **kw: returned.append(kw) or NS(**kw))
    records = []
    monkeypatch.setattr(debug, "build_rollout_group_records", lambda *a: [])
    monkeypatch.setattr(debug, "append_lightweight_debug", records.append)
    for i in range(65, 72):
        out = r.generate_rollout_polar_async(NS(rollout_batch_size=1), i, None)
        assert out.metrics["polar/format/terminal_episode_failure_streak"] == i - 64
    with pytest.raises(FormatErrorThresholdExceeded, match="8/8 consecutive"):
        r.generate_rollout_polar_async(NS(rollout_batch_size=1), 72, None)
    assert len(returned) == 7 and not worker._running and worker._admission_paused
    assert records[-1]["batch_not_handed_to_trainer"]
    assert records[-1]["metrics"]["polar/format/terminal_episode_failure_streak"] == 8


def test_dead_worker_cannot_silently_reset_consecutive_gate(monkeypatch):
    import slime_bridge.rollout as r
    old = NS(config=cfg(), is_alive=lambda: False)
    monkeypatch.setattr(r, "_global_async_worker", old)
    monkeypatch.setattr(r, "AsyncPolarRolloutWorker", lambda *a: pytest.fail("must not reset streak"))
    with pytest.raises(r.PolarRolloutSchedulerError, match="reset its episode-format streak"):
        r.get_global_async_worker(NS(), NS())
    assert r._global_async_worker is old
