from __future__ import annotations

import copy
import json
import threading
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from scripts.polar.build_frontier_initial_pass_rates import build_manifest
from slime_bridge.data_source import FrontierSamplingRolloutDataSourceWithBuffer
from slime_bridge.frontier_sampling import FrontierSampler, task_pool_hash


def _task_ids(count: int) -> list[str]:
    return [f"app:task-{index:03d}" for index in range(count)]


def test_gaussian_frontier_weights_match_released_osworld_parameters() -> None:
    task_ids = _task_ids(3)
    sampler = FrontierSampler(
        task_ids,
        initial_pass_rates={task_ids[0]: 0.0, task_ids[1]: 0.5, task_ids[2]: 1.0},
    )

    weights = sampler.compute_weights().tolist()

    assert weights[0] == pytest.approx(0.13533528)
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.13533528)


def test_sample_batch_uses_12_frontier_and_4_outside_top_3b() -> None:
    task_ids = _task_ids(80)
    # Rates closest to 0.5 rank first, with a unique deterministic ordering.
    rates = {task_id: 0.5 + (index - 40) / 100.0 for index, task_id in enumerate(task_ids)}
    left = FrontierSampler(task_ids, seed=123, initial_pass_rates=rates)
    right = FrontierSampler(task_ids, seed=123, initial_pass_rates=rates)

    batch = left.sample_batch(16)
    replay = right.sample_batch(16)

    assert batch == replay
    assert len(batch.indices) == len(set(batch.indices)) == 16
    assert batch.routes.count("frontier") == 12
    assert batch.routes.count("uniform") == 4
    candidate_set = set(batch.candidate_indices)
    assert len(candidate_set) == 48
    for index, route in zip(batch.indices, batch.routes, strict=True):
        assert (index in candidate_set) is (route == "frontier")


def test_group_rate_updates_ema_once_and_checkpoint_restores_rng() -> None:
    task_ids = _task_ids(20)
    rates = dict.fromkeys(task_ids, 0.5)
    sampler = FrontierSampler(task_ids, seed=7, initial_pass_rates=rates)
    sampler.update_task_success_rates({task_ids[0]: 1.0})
    assert sampler.task_stats[task_ids[0]] == pytest.approx(
        {"ema_success_rate": 0.6, "count": 1}
    )
    state = sampler.state_dict()
    expected = sampler.sample_batch(4)

    restored = FrontierSampler(task_ids, seed=7, initial_pass_rates=rates)
    restored.load_state_dict(copy.deepcopy(state))
    assert restored.sample_batch(4) == expected

    wrong_pool = FrontierSampler(_task_ids(21), initial_pass_rates=dict.fromkeys(_task_ids(21), 0.5))
    with pytest.raises(ValueError, match="task-pool hash mismatch"):
        wrong_pool.load_state_dict(state)


def test_zero_default_fails_closed_without_complete_cold_start() -> None:
    task_ids = _task_ids(10)
    sampler = FrontierSampler(
        task_ids,
        initial_weight=0.0,
        initial_pass_rates=dict.fromkeys(task_ids[:-1], 0.5),
    )
    with pytest.raises(RuntimeError, match="requires pass-rate statistics for every task"):
        sampler.sample_batch(2)


def test_async_frontier_contract_allows_exactly_one_policy_version_lag() -> None:
    valid = SimpleNamespace(
        frontier_async_train_enabled=True,
        ov2_async_train=True,
        polar_max_async_level=1,
        polar_max_off_policy_steps=1,
        update_weights_interval=1,
        num_steps_per_rollout=1,
    )
    FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(valid)

    invalid = SimpleNamespace(**vars(valid))
    invalid.polar_max_off_policy_steps = 0
    with pytest.raises(ValueError, match="polar_max_off_policy_steps=1"):
        FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(invalid)


def test_async_frontier_contract_accepts_ordered_five_step_macro() -> None:
    valid = SimpleNamespace(
        frontier_async_train_enabled=True,
        ov2_async_train=True,
        polar_max_async_level=5,
        polar_rollouts_per_policy=5,
        polar_max_off_policy_steps=4,
        update_weights_interval=5,
        num_steps_per_rollout=1,
    )
    FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(valid)

    for name, value in (
        ("polar_max_async_level", 4),
        ("polar_rollouts_per_policy", 4),
        ("polar_max_off_policy_steps", 5),
    ):
        invalid = SimpleNamespace(**vars(valid))
        setattr(invalid, name, value)
        with pytest.raises(ValueError, match=name):
            FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(
                invalid
            )


def test_async_frontier_contract_accepts_mixed_policy_rolling_lookahead() -> None:
    valid = SimpleNamespace(
        frontier_async_train_enabled=True,
        ov2_async_train=True,
        polar_allow_mixed_policy_episode=True,
        polar_max_async_level=5,
        polar_rollout_admission_window=5,
        polar_rollouts_per_policy=None,
        polar_max_off_policy_steps=4,
        update_weights_interval=1,
        save_interval=5,
        num_steps_per_rollout=1,
    )
    FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(valid)

    # Checkpoint cadence is intentionally independent from rolling admission:
    # speculative selections are discarded by the non-exact resume path.
    different_save_cadence = SimpleNamespace(**vars(valid))
    different_save_cadence.save_interval = 10
    FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(
        different_save_cadence
    )

    for name, value in (
        ("update_weights_interval", 5),
        ("polar_rollout_admission_window", 4),
        ("polar_rollouts_per_policy", 5),
        ("polar_max_off_policy_steps", 3),
        ("polar_max_off_policy_steps", 1000),
        ("polar_task_id_template", "unsafe-{rollout_id}"),
    ):
        invalid = SimpleNamespace(**vars(valid))
        setattr(invalid, name, value)
        with pytest.raises(ValueError):
            FrontierSamplingRolloutDataSourceWithBuffer._validate_pipeline_contract(
                invalid
            )


class _RolloutSample:
    def __init__(self, group: int, trajectory: int, task_id: str, sequence: int) -> None:
        self.group_index = group
        self.index = trajectory
        self.metadata = {
            "frontier_sampling": {
                "task_id": task_id,
                "selection_sequence": sequence,
            }
        }


def test_per_turn_records_update_each_task_group_exactly_once() -> None:
    task_ids = _task_ids(8)
    source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
        FrontierSamplingRolloutDataSourceWithBuffer
    )
    source.args = SimpleNamespace(rollout_batch_size=2, n_samples_per_prompt=2)
    source._success_threshold = 0.8
    source._last_updated_sequence = -1
    source._state_lock = threading.RLock()
    source.frontier_sampler = FrontierSampler(
        task_ids, initial_pass_rates=dict.fromkeys(task_ids, 0.5)
    )
    samples = [
        # Two per-turn training records for every trajectory.
        _RolloutSample(10, 100, task_ids[0], 0),
        _RolloutSample(10, 100, task_ids[0], 0),
        _RolloutSample(10, 101, task_ids[0], 0),
        _RolloutSample(10, 101, task_ids[0], 0),
        _RolloutSample(11, 102, task_ids[1], 0),
        _RolloutSample(11, 102, task_ids[1], 0),
        _RolloutSample(11, 103, task_ids[1], 0),
        _RolloutSample(11, 103, task_ids[1], 0),
    ]
    rewards = [1.0, 1.0, 0.2, 0.2, 0.9, 0.9, 0.85, 0.85]

    source.update_from_rollout(samples, rewards)

    # Task 0 group rate=1/2 => EMA stays 0.5. Task 1 group rate=2/2 => 0.6.
    assert source.frontier_sampler.task_stats[task_ids[0]]["ema_success_rate"] == 0.5
    assert source.frontier_sampler.task_stats[task_ids[1]]["ema_success_rate"] == pytest.approx(0.6)
    assert source.frontier_sampler.task_stats[task_ids[0]]["count"] == 1
    assert source.frontier_sampler.task_stats[task_ids[1]]["count"] == 1

    # Reward conversion retry is idempotent, not a second EMA update.
    source.update_from_rollout(samples, rewards)
    assert source.frontier_sampler.task_stats[task_ids[1]]["ema_success_rate"] == pytest.approx(0.6)
    assert source.frontier_sampler.task_stats[task_ids[1]]["count"] == 1


def test_frontier_data_source_checkpoint_round_trip_is_at_step_boundary(tmp_path) -> None:
    task_ids = _task_ids(20)

    def make_source(*, load: str | None = None, nonexact: bool = False):
        source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
            FrontierSamplingRolloutDataSourceWithBuffer
        )
        source.args = SimpleNamespace(
            rollout_global_dataset=True,
            rollout_batch_size=4,
            n_samples_per_prompt=2,
            save=str(tmp_path),
            load=load,
            polar_allow_mixed_policy_episode=nonexact,
            polar_rollout_admission_window=5 if nonexact else None,
        )
        source._pool_samples = [
            SimpleNamespace(metadata={"task_id": task_id})
            for task_id in task_ids
        ]
        source._task_ids = tuple(task_ids)
        source._success_threshold = 0.8
        source._selected = deque()
        source._selection_sequence = 1
        source._last_updated_sequence = 0
        source._state_lock = threading.RLock()
        source.frontier_sampler = FrontierSampler(
            task_ids, seed=9, initial_pass_rates=dict.fromkeys(task_ids, 0.5)
        )
        source.sample_group_index = 4
        source.sample_index = 16
        source.epoch_id = -1
        source.metadata = {}
        return source

    source = make_source()
    source.frontier_sampler.update_task_success_rates({task_ids[0]: 1.0})
    source.save(0)
    expected = source.frontier_sampler.sample_batch(4)

    restored = make_source(load=str(tmp_path))
    restored.load(0)
    assert restored._selection_sequence == 1
    assert restored._last_updated_sequence == 0
    assert restored.sample_group_index == 4
    assert restored.sample_index == 16
    assert restored.frontier_sampler.task_stats[task_ids[0]]["ema_success_rate"] == pytest.approx(0.6)
    assert restored.frontier_sampler.sample_batch(4) == expected


def test_frontier_nonexact_resume_discards_rolling_speculation(tmp_path) -> None:
    task_ids = _task_ids(20)

    def make_source(*, load: str | None = None, nonexact: bool = True):
        source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
            FrontierSamplingRolloutDataSourceWithBuffer
        )
        source.args = SimpleNamespace(
            rollout_global_dataset=True,
            rollout_batch_size=4,
            n_samples_per_prompt=2,
            save=str(tmp_path),
            load=load,
            polar_allow_mixed_policy_episode=nonexact,
            polar_rollout_admission_window=5 if nonexact else None,
        )
        source._pool_samples = [
            SimpleNamespace(metadata={"task_id": task_id})
            for task_id in task_ids
        ]
        source._task_ids = tuple(task_ids)
        source._success_threshold = 0.8
        source._selected = deque()
        source._selection_sequence = 5
        source._last_updated_sequence = 4
        source._state_lock = threading.RLock()
        source.frontier_sampler = FrontierSampler(
            task_ids, seed=19, initial_pass_rates=dict.fromkeys(task_ids, 0.5)
        )
        source.sample_group_index = 4
        source.sample_index = 16
        source.epoch_id = -1
        source.metadata = {}
        return source

    source = make_source()
    # Model four selected-but-not-trained lookahead batches and a partially
    # drained fifth selection. The RNG/counters have advanced and must stay
    # monotonic, but none of these selections may masquerade as feedback.
    for _ in range(4):
        source.frontier_sampler.sample_batch(4)
    source._selection_sequence = 9
    source._selected.extend([(0, "frontier", 1.0, 8), (1, "uniform", 0.5, 8)])
    source.sample_group_index = 18
    source.sample_index = 72
    source.save(4)
    expected_next = source.frontier_sampler.sample_batch(4)

    checkpoint = torch.load(
        tmp_path / "rollout" / "global_dataset_state_dict_4.pt",
        map_location="cpu",
        weights_only=False,
    )
    frontier_state = checkpoint[FrontierSamplingRolloutDataSourceWithBuffer._STATE_KEY]
    assert frontier_state["nonexact_speculative_sequence_gap"] == 4
    assert frontier_state["nonexact_partial_selected_count"] == 2

    restored = make_source(load=str(tmp_path))
    restored.load(4)
    assert restored._last_updated_sequence == 4
    assert restored._selection_sequence == 5
    assert not restored._selected
    assert restored.sample_group_index == 18
    assert restored.sample_index == 72
    resumed_groups = restored.get_samples(4)
    resumed_task_ids = [
        group[0].metadata["frontier_sampling"]["task_id"]
        for group in resumed_groups
    ]
    assert resumed_task_ids == [task_ids[index] for index in expected_next.indices]
    assert {
        sample.metadata["frontier_sampling"]["selection_sequence"]
        for group in resumed_groups
        for sample in group
    } == {5}
    assert [group[0].group_index for group in resumed_groups] == [18, 19, 20, 21]
    resumed_samples = [sample for group in resumed_groups for sample in group]
    restored.update_from_rollout(resumed_samples, [0.0] * len(resumed_samples))
    assert restored._last_updated_sequence == 5

    strict = make_source(load=str(tmp_path), nonexact=False)
    with pytest.raises(ValueError, match="not at a completed step boundary"):
        strict.load(4)

    # Non-exact recovery may discard future selection only; it must never
    # conceal missing feedback for an already-trained rollout.
    frontier_state["last_updated_sequence"] = 3
    torch.save(
        checkpoint,
        tmp_path / "rollout" / "global_dataset_state_dict_4.pt",
    )
    malformed = make_source(load=str(tmp_path))
    with pytest.raises(ValueError, match="missing committed feedback"):
        malformed.load(4)


def test_frontier_strict_checkpoint_still_rejects_partial_selection(tmp_path) -> None:
    source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
        FrontierSamplingRolloutDataSourceWithBuffer
    )
    source.args = SimpleNamespace(
        rollout_global_dataset=True,
        rollout_batch_size=2,
        save=str(tmp_path),
        polar_allow_mixed_policy_episode=False,
        polar_rollout_admission_window=None,
    )
    source._success_threshold = 0.8
    source._selected = deque([(0, "frontier", 1.0, 0)])
    source._selection_sequence = 1
    source._last_updated_sequence = -1
    source._state_lock = threading.RLock()
    source.frontier_sampler = FrontierSampler(
        _task_ids(4), initial_pass_rates=dict.fromkeys(_task_ids(4), 0.5)
    )
    source.sample_group_index = 0
    source.sample_index = 0
    source.epoch_id = -1
    source.metadata = {}

    with pytest.raises(RuntimeError, match="partially drained selection"):
        source.save(0)


def test_frontier_strict_checkpoint_rejects_full_speculative_gap(tmp_path) -> None:
    source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
        FrontierSamplingRolloutDataSourceWithBuffer
    )
    source.args = SimpleNamespace(
        rollout_global_dataset=True,
        save=str(tmp_path),
        polar_allow_mixed_policy_episode=False,
        polar_rollout_admission_window=None,
    )
    source._success_threshold = 0.8
    source._selected = deque()
    source._selection_sequence = 2
    source._last_updated_sequence = 0
    source._state_lock = threading.RLock()
    source.frontier_sampler = FrontierSampler(
        _task_ids(4), initial_pass_rates=dict.fromkeys(_task_ids(4), 0.5)
    )
    source.sample_group_index = 2
    source.sample_index = 4
    source.epoch_id = -1
    source.metadata = {}

    with pytest.raises(RuntimeError, match="speculative selection"):
        source.save(0)


def test_frontier_checkpoint_snapshot_is_detached_before_torch_save(
    tmp_path, monkeypatch
) -> None:
    task_ids = _task_ids(4)
    source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(
        FrontierSamplingRolloutDataSourceWithBuffer
    )
    source.args = SimpleNamespace(
        rollout_global_dataset=True,
        save=str(tmp_path),
        polar_allow_mixed_policy_episode=True,
        polar_rollout_admission_window=5,
    )
    source._success_threshold = 0.8
    source._selected = deque()
    source._selection_sequence = 1
    source._last_updated_sequence = 0
    source._state_lock = threading.RLock()
    source.frontier_sampler = FrontierSampler(
        task_ids, initial_pass_rates=dict.fromkeys(task_ids, 0.5)
    )
    source.sample_group_index = 4
    source.sample_index = 8
    source.epoch_id = -1
    source.metadata = {"boundary": {"value": 1}}

    real_save = torch.save

    def racing_save(snapshot, path):
        # Simulate generate(N+1) mutating the live sampler/metadata after save
        # releases _state_lock but before serialization consumes the object.
        source.frontier_sampler.task_stats[task_ids[0]]["ema_success_rate"] = 0.9
        source.metadata["boundary"]["value"] = 2
        real_save(snapshot, path)

    monkeypatch.setattr(torch, "save", racing_save)
    source.save(0)
    checkpoint = torch.load(
        tmp_path / "rollout" / "global_dataset_state_dict_0.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["metadata"]["boundary"]["value"] == 1
    assert checkpoint[source._STATE_KEY]["sampler"]["task_stats"][task_ids[0]][
        "ema_success_rate"
    ] == 0.5

def test_cold_start_builder_requires_four_unique_sessions_per_task(tmp_path) -> None:
    prompt = tmp_path / "prompts.jsonl"
    prompt.write_text(
        "".join(
            json.dumps({"metadata": {"domain": "app", "example_id": f"task-{i}"}}) + "\n"
            for i in range(2)
        ),
        encoding="utf-8",
    )
    score_paths = []
    for run in range(2):
        path = tmp_path / f"scores-{run}.jsonl"
        rows = []
        for task in range(2):
            for sample in range(2):
                rows.append(
                    {
                        "domain": "app",
                        "example_id": f"task-{task}",
                        "session_id": f"session-{run}-{task}-{sample}",
                        "task_id": f"eval-{run}-{task}",
                        "status": "COMPLETED",
                        "osworld_score": float((run + sample + task) % 2),
                    }
                )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        score_paths.append(path)

    manifest = build_manifest(
        prompt_data=prompt,
        score_paths=score_paths,
        expected_rollouts_per_task=4,
        success_threshold=0.8,
    )

    assert manifest["task_count"] == 2
    assert manifest["task_pool_hash"] == task_pool_hash(["app:task-0", "app:task-1"])
    assert set(manifest["tasks"]) == {"app:task-0", "app:task-1"}
    assert all(record["success_rate"] == 0.5 for record in manifest["tasks"].values())


def _completed_only_source(task_ids, *, batch_size=2, group_size=4):
    source = FrontierSamplingRolloutDataSourceWithBuffer.__new__(FrontierSamplingRolloutDataSourceWithBuffer)
    source.args = SimpleNamespace(rollout_batch_size=batch_size, n_samples_per_prompt=group_size,
                                 frontier_exclude_session_errors=True)
    source._success_threshold = 0.8
    source._last_updated_sequence = -1
    source._state_lock = threading.RLock()
    source.frontier_sampler = FrontierSampler(task_ids, initial_pass_rates=dict.fromkeys(task_ids, 0.5))
    return source


def _terminal_sample(group, trajectory, task_id, status, sequence=0, **polar_fields):
    sample = _RolloutSample(group, trajectory, task_id, sequence)
    sample.metadata['polar'] = {'session_status': status, 'trajectory_status': status,
                                'result_error': None, 'trajectory_error': None, **polar_fields}
    return sample


def test_completed_only_frontier_deduplicates_turns_and_preserves_all_invalid_task():
    ids = _task_ids(8)
    source = _completed_only_source(ids)
    samples = [_terminal_sample(0, i, ids[0], status) for i, status in enumerate(
        ['COMPLETED', 'COMPLETED', 'COMPLETED', 'ERROR'])]
    samples += [_terminal_sample(1, i + 4, ids[1], status) for i, status in enumerate(
        ['ERROR', 'TIMEOUT', 'CANCELLED', 'ERROR'])]
    rewards = [1., 1., 0., 1., 1., 0., 0., 0.]
    # The invalid episode with reward1 must be excluded from numerator too.
    source.update_from_rollout([x for x in samples for _ in range(3)], [x for x in rewards for _ in range(3)])
    assert source.frontier_sampler.task_stats[ids[0]] == pytest.approx({'ema_success_rate': .5*.8 + (2/3)*.2, 'count': 1})
    assert source.frontier_sampler.task_stats[ids[1]] == pytest.approx({'ema_success_rate': .5, 'count': 0})
    assert source._last_updated_sequence == 0
    source.update_from_rollout(samples, rewards)
    assert source.frontier_sampler.task_stats[ids[0]]['count'] == 1


def test_completed_only_all_invalid_batch_commits_without_dividing_by_zero():
    ids = _task_ids(8)
    source = _completed_only_source(ids, batch_size=1, group_size=2)
    samples = [_terminal_sample(0, i, ids[0], 'ERROR') for i in range(2)]
    before = copy.deepcopy(source.frontier_sampler.task_stats)
    source.update_from_rollout(samples, [0., 0.])
    assert source.frontier_sampler.task_stats == before
    assert source._last_updated_sequence == 0
    for sample in samples: sample.metadata['frontier_sampling']['selection_sequence'] = 1
    source.update_from_rollout(samples, [0., 0.])
    assert source._last_updated_sequence == 1


@pytest.mark.parametrize('status', ['ERROR', 'TIMEOUT', 'CANCELLED', 'CANCELED'])
def test_completed_only_terminal_errors_are_ineligible(status):
    from slime_bridge.data_source import frontier_outcome_eligibility
    assert not frontier_outcome_eligibility(_terminal_sample(0, 0, 't', status))[0]


def test_completed_only_preserves_zero_reward_max_steps_and_completed_placeholder():
    from slime_bridge.data_source import frontier_outcome_eligibility
    sample = _terminal_sample(0, 0, 't', 'COMPLETED', placeholder=True,
                              trajectory_metadata={'end_reason': 'max_steps', 'tool_retry_count': 3})
    assert frontier_outcome_eligibility(sample) == (True, 'completed')
    sample.metadata['polar']['trajectory_metadata']['evaluation_error'] = 'evaluator raised'
    assert not frontier_outcome_eligibility(sample)[0]
    sample.metadata['polar']['trajectory_metadata'] = {}
    sample.metadata['polar']['result_error'] = 'explicit terminal failure'
    assert not frontier_outcome_eligibility(sample)[0]


def test_completed_only_missing_terminal_metadata_fails_closed():
    from slime_bridge.data_source import frontier_outcome_eligibility
    with pytest.raises(ValueError, match='terminal metadata'):
        frontier_outcome_eligibility(_RolloutSample(0, 0, 't', 0))
    with pytest.raises(ValueError, match='terminal session status'):
        frontier_outcome_eligibility(_terminal_sample(0, 0, 't', 'RUNNING'))


def test_completed_only_outcome_policy_migration_is_explicit_and_preserves_ema_rng(tmp_path):
    ids = _task_ids(20)
    def make(exclude, allow=False):
        source = _completed_only_source(ids)
        source.args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=2,
            n_samples_per_prompt=4, save=str(tmp_path), load=str(tmp_path),
            frontier_exclude_session_errors=exclude, frontier_allow_outcome_policy_migration=allow)
        source._selected = deque(); source._selection_sequence = 1; source._last_updated_sequence = 0
        source.sample_group_index = 2; source.sample_index = 8; source.epoch_id = -1; source.metadata = {}
        return source
    original = make(False)
    original.frontier_sampler.update_task_success_rates({ids[0]: 1.})
    original.save(0)
    with pytest.raises(ValueError, match='outcome policy mismatch'):
        make(True).load(0)
    expected = original.frontier_sampler.sample_batch(2)
    resumed = make(True, True); resumed.load(0)
    assert resumed.frontier_sampler.task_stats == original.frontier_sampler.task_stats
    assert resumed.frontier_sampler.sample_batch(2) == expected
    resumed.save(0)
    state = torch.load(tmp_path/'rollout/global_dataset_state_dict_0.pt', weights_only=False)
    assert state['frontier_sampling']['outcome_policy'] == 'completed_only_v1'
    with pytest.raises(ValueError, match='outcome policy mismatch'):
        make(False, True).load(0)
