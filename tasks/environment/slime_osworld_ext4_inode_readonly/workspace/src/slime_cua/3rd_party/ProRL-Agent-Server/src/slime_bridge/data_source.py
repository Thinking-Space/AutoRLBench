"""Slime data-source wrappers used by Polar examples."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import torch

from slime_bridge.frontier_sampling import (
    FrontierSampler,
    load_initial_pass_rate_manifest,
)
from slime_bridge.outcome import BUDGET_SPLIT_POLICY, resolve_budget_stop_reward, restore_budget_reward_contract
from slime_bridge.reward_options import contract as reward_options_contract, restore_contract as restore_reward_options_contract
from slime_bridge.budget_terminal import FROZEN, configured_mode, validate_runtime_options, contract as terminal_contract, restore_contract as restore_terminal_contract

logger = logging.getLogger(__name__)

try:
    from slime.rollout.data_source import RolloutDataSourceWithBuffer
except ImportError as _SLIME_IMPORT_ERROR:
    class RolloutDataSourceWithBuffer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                "Slime is required to use CeilEpochRolloutDataSourceWithBuffer."
            ) from _SLIME_IMPORT_ERROR


def ceil_to_batch_size(size: int, batch_size: int) -> int:
    if size <= 0:
        return 0
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return math.ceil(size / batch_size) * batch_size


class CeilEpochRolloutDataSourceWithBuffer(RolloutDataSourceWithBuffer):
    """Expose a rounded-up epoch length for fixed-size Slime rollout batches.

    Slime computes `num_rollout_per_epoch = len(data_source) // rollout_batch_size`.
    For datasets whose size is not divisible by the rollout batch size, the
    default floor behavior skips the tail prompts. Returning a rounded-up length
    lets the existing data source wrap only the final few prompts while still
    covering every prompt in the dataset once per epoch.
    """

    def __init__(self, args: Any) -> None:
        if configured_mode(args) == FROZEN:
            raise ValueError("frozen task baseline is not supported by the non-Frontier data source")
        super().__init__(args)

    def load(self, rollout_id: int | None = None) -> None:
        # Never silently discard Frontier's objective/EMA/RNG contract, even
        # if a caller disables global-dataset loading to bypass normal restore.
        if self.args.load is not None:
            path = Path(self.args.load) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
            if path.exists():
                state = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "frontier_sampling" in state:
                    raise ValueError("Frontier checkpoint cannot be restored by the non-Frontier data source")
        if configured_mode(self.args) == FROZEN:
            raise ValueError("frozen task baseline requires the Frontier data source")
        super().load(rollout_id)

    def __len__(self) -> int:
        return ceil_to_batch_size(
            super().__len__(),
            int(getattr(self.args, "rollout_batch_size", 1) or 1),
        )


_ACTIVE_FRONTIER_DATA_SOURCE: "FrontierSamplingRolloutDataSourceWithBuffer | None" = None
_ACTIVE_LOCK = threading.RLock()


def frontier_outcome_eligibility(sample: Any) -> tuple[bool, str]:
    """Classify terminal environment outcomes, never token/packing eligibility.

    A successfully evaluated reward of zero (including max_steps) is valid.
    A COMPLETED placeholder can also be valid despite having no trainable
    tokens. Only structured terminal/error metadata is inspected, not text
    from model responses or recoverable intermediate tool failures.
    """
    from slime_bridge.outcome import sample_outcome
    outcome = sample_outcome(sample)
    if outcome is not None:
        return outcome["frontier_eligible"], outcome["reason"]
    metadata = getattr(sample, "metadata", None) or {}
    polar = metadata.get("polar") if isinstance(metadata, dict) else None
    if not isinstance(polar, dict):
        raise ValueError("Frontier completed-only outcomes require Polar terminal metadata")
    status = str(polar.get("session_status") or "").rsplit(".", 1)[-1].upper()
    trajectory_status = str(polar.get("trajectory_status") or "").rsplit(".", 1)[-1].upper()
    invalid = {"ERROR", "TIMEOUT", "CANCELLED", "CANCELED"}
    if status in invalid:
        return False, status.lower()
    if status != "COMPLETED":
        raise ValueError(f"Frontier expected a terminal session status, got {status!r}")
    if trajectory_status in invalid:
        return False, "trajectory_" + trajectory_status.lower()
    if polar.get("result_error") or polar.get("trajectory_error"):
        return False, "terminal_error"
    for key in ("result_metadata", "trajectory_metadata"):
        details = polar.get(key) or {}
        if isinstance(details, dict) and (
            details.get("evaluation_error") or details.get("evaluation_missing_reason")
        ):
            return False, "evaluation_error"
    return True, "completed"


def stable_task_id(sample: Any) -> str:
    """Build the stable OSWorld identity used by sampling and cold start."""

    metadata = getattr(sample, "metadata", None) or {}
    if not isinstance(metadata, dict):
        raise ValueError("Frontier Sampling sample metadata must be a mapping")
    domain = str(metadata.get("domain") or "").strip()
    example_id = str(metadata.get("example_id") or "").strip()
    if domain and example_id:
        return f"{domain}:{example_id}"
    osworld_task_id = str(metadata.get("osworld_task_id") or "").strip()
    if osworld_task_id:
        return f"osworld:{osworld_task_id}"
    raise ValueError(
        "Frontier Sampling requires metadata.domain + metadata.example_id "
        "or metadata.osworld_task_id"
    )


def record_frontier_outcomes(
    args: Any,
    samples: Sequence[Any],
    raw_rewards: Sequence[float],
) -> None:
    """Reward-hook bridge into the active data source in this Ray actor."""

    if not _as_bool(getattr(args, "frontier_sampling_enabled", False)):
        return
    with _ACTIVE_LOCK:
        data_source = _ACTIVE_FRONTIER_DATA_SOURCE
    if data_source is None:
        raise RuntimeError(
            "Frontier Sampling is enabled but no active FrontierSampling data source is registered"
        )
    data_source.update_from_rollout(samples, raw_rewards)


class FrontierSamplingRolloutDataSourceWithBuffer(RolloutDataSourceWithBuffer):
    """Slime data source implementing one SCALE-CUA frontier batch per step.

    The persistent Polar worker asks for one prompt group at a time.  This data
    source samples the entire ``rollout_batch_size`` at the first request, then
    drains that selection so all tasks in the optimizer step are distinct.
    Statistics are fed back by ``reward_post_process.post_process_rewards``
    only after every trajectory group in the batch is complete.
    """

    _STATE_KEY = "frontier_sampling"

    def _outcome_policy(self) -> str:
        from slime_bridge.outcome import DISABLED, POLICY, OUTCOME_POLICIES, validate_policy
        policy = getattr(self.args, "polar_model_failure_policy", DISABLED)
        validate_policy(policy, getattr(self.args, "polar_model_failure_penalty", -0.2))
        resolve_budget_stop_reward(policy, getattr(self.args, "polar_budget_stop_reward", 0.5))
        configured_mode(self.args)
        if policy in OUTCOME_POLICIES:
            if not _as_bool(getattr(self.args, "frontier_exclude_session_errors", False)):
                raise ValueError("format_terminal_v1 requires exclusion of unknown/system outcomes")
            return policy
        return (
            "completed_only_v1"
            if _as_bool(getattr(self.args, "frontier_exclude_session_errors", False))
            else "all_sessions_v1"
        )

    def __init__(self, args: Any) -> None:
        validate_runtime_options(args)
        if not _as_bool(getattr(args, "frontier_sampling_enabled", False)):
            raise ValueError(
                "FrontierSamplingRolloutDataSourceWithBuffer requires "
                "frontier_sampling_enabled=true"
            )
        self._validate_pipeline_contract(args)
        super().__init__(args)
        if self.dataset is None:
            raise ValueError("Frontier Sampling requires --rollout-global-dataset")

        # Dataset.shuffle mutates ``samples``. Frontier Sampling owns ordering
        # and always hashes the original prompt-file order.
        pool_samples = list(getattr(self.dataset, "origin_samples", self.dataset.samples))
        self.dataset.samples = pool_samples
        self.dataset.epoch_id = -1
        self._pool_samples = pool_samples
        self._task_ids = tuple(stable_task_id(sample) for sample in pool_samples)
        if len(set(self._task_ids)) != len(self._task_ids):
            raise ValueError("Frontier Sampling prompt data contains duplicate stable task ids")

        initial_file = str(getattr(args, "frontier_initial_pass_rate_file", "") or "")
        initial_rates = None
        success_threshold = float(getattr(args, "frontier_success_threshold", 0.8))
        if initial_file:
            if not Path(initial_file).is_file():
                raise FileNotFoundError(
                    f"Frontier Sampling initial pass-rate file does not exist: {initial_file}"
                )
            initial_rates = load_initial_pass_rate_manifest(
                initial_file,
                expected_task_ids=self._task_ids,
                expected_success_threshold=success_threshold,
            )

        self.frontier_sampler = FrontierSampler(
            self._task_ids,
            target_success_rate=float(
                getattr(args, "frontier_target_success_rate", 0.5)
            ),
            sigma=float(getattr(args, "frontier_sigma", 0.25)),
            ema_alpha=float(getattr(args, "frontier_ema_alpha", 0.2)),
            random_sample_ratio=float(
                getattr(args, "frontier_random_sample_ratio", 0.2)
            ),
            initial_weight=float(getattr(args, "frontier_initial_weight", 0.0)),
            exploration_bonus=float(
                getattr(args, "frontier_exploration_bonus", 0.0)
            ),
            seed=int(getattr(args, "frontier_seed", getattr(args, "rollout_seed", 42))),
            initial_pass_rates=initial_rates,
        )
        self._success_threshold = success_threshold
        self._selected: deque[tuple[int, str, float, int]] = deque()
        self._selection_sequence = 0
        self._last_updated_sequence = -1
        self._state_lock = threading.RLock()

        with _ACTIVE_LOCK:
            global _ACTIVE_FRONTIER_DATA_SOURCE
            if (
                _ACTIVE_FRONTIER_DATA_SOURCE is not None
                and _ACTIVE_FRONTIER_DATA_SOURCE is not self
            ):
                raise RuntimeError("only one Frontier Sampling data source may be active per process")
            _ACTIVE_FRONTIER_DATA_SOURCE = self

        logger.info(
            "Frontier Sampling initialized: tasks=%d pool_hash=%s batch=%d cold_start=%s",
            len(self._task_ids),
            self.frontier_sampler.pool_hash,
            int(args.rollout_batch_size),
            initial_file or "checkpoint-required",
        )

    @staticmethod
    def _validate_pipeline_contract(args: Any) -> None:
        async_train = _as_bool(
            getattr(args, "frontier_async_train_enabled", False)
        )
        update_interval = int(getattr(args, "update_weights_interval", 1))
        mixed_policy_episode = _as_bool(
            getattr(args, "polar_allow_mixed_policy_episode", False)
        )
        if mixed_policy_episode:
            if not async_train:
                raise ValueError(
                    "mixed-policy episodes require asynchronous training"
                )
            max_async_level = int(
                getattr(args, "polar_max_async_level", 1)
            )
            admission_window = int(
                getattr(args, "polar_rollout_admission_window", 0) or 0
            )
            rollouts_per_policy = getattr(
                args, "polar_rollouts_per_policy", None
            )
            max_off_policy_steps = int(
                getattr(args, "polar_max_off_policy_steps", 0)
            )
            checks = {
                "update_weights_interval": (1, int),
                "num_steps_per_rollout": (1, int),
            }
            if max_async_level <= 1:
                raise ValueError(
                    "mixed-policy episode mode requires polar_max_async_level>1; "
                    "use the established one-batch async contract otherwise"
                )
            if admission_window != max_async_level:
                raise ValueError(
                    "mixed-policy Frontier Sampling requires "
                    "polar_rollout_admission_window=polar_max_async_level "
                    f"for ordered handoff; got window={admission_window} "
                    f"max_async_level={max_async_level}"
                )
            if rollouts_per_policy not in (None, "", "null"):
                raise ValueError(
                    "mixed-policy episodes require polar_rollouts_per_policy=null; "
                    "use polar_rollout_admission_window for rolling lookahead"
                )
            task_id_template = str(
                getattr(
                    args,
                    "polar_task_id_template",
                    "polar-slime-{rollout_id}-{sample.group_index}",
                )
            )
            if not any(
                marker in task_id_template
                for marker in ("{sample.group_index}", "{sample.index}")
            ):
                raise ValueError(
                    "mixed-policy rolling lookahead with non-exact recovery "
                    "requires polar_task_id_template to contain "
                    "{sample.group_index} or {sample.index}; the worker-local "
                    "{rollout_id} counter alone may be reused after resume"
                )
            if max_off_policy_steps != max_async_level - 1:
                raise ValueError(
                    "polar_max_off_policy_steps must equal "
                    "polar_max_async_level-1 in mixed-policy rolling mode; "
                    "a larger value would hide target/version corruption"
                )
        elif update_interval <= 1:
            checks = {
                "polar_max_async_level": (1, int),
                "polar_max_off_policy_steps": (1 if async_train else 0, int),
                "update_weights_interval": (1, int),
                "num_steps_per_rollout": (1, int),
            }
        else:
            if not async_train:
                raise ValueError(
                    "macro-policy Frontier Sampling requires asynchronous training"
                )
            # One serving snapshot produces a complete macro of ordered
            # rollout batches.  The scheduler may execute those batches in
            # parallel, but hands them to Frontier/training in sequence and
            # admits no next-policy work before the weight-sync boundary.
            checks = {
                "polar_max_async_level": (update_interval, int),
                "polar_rollouts_per_policy": (update_interval, int),
                "polar_max_off_policy_steps": (update_interval - 1, int),
                "num_steps_per_rollout": (1, int),
            }
        for name, (expected, cast) in checks.items():
            actual = cast(getattr(args, name, expected))
            if actual != expected:
                raise ValueError(
                    f"Frontier Sampling requires {name}={expected} for ordered "
                    f"reward feedback at the serving-policy boundary; got {actual}"
                )
        ov2_async_train = _as_bool(getattr(args, "ov2_async_train", False))
        if ov2_async_train != async_train:
            raise ValueError(
                "frontier_async_train_enabled must match the selected trainer loop "
                f"(frontier={async_train}, ov2_async_train={ov2_async_train})"
            )

    def __len__(self) -> int:
        return ceil_to_batch_size(len(self._pool_samples), int(self.args.rollout_batch_size))

    def get_samples(self, num_samples: int) -> list[list[Any]]:
        num_samples = int(num_samples)
        if num_samples < 0 or num_samples > int(self.args.rollout_batch_size):
            raise ValueError(
                "Frontier Sampling get_samples must request between zero and one rollout batch"
            )
        if num_samples == 0:
            return []
        with self._state_lock:
            if not self._selected:
                self._select_next_batch()
            if num_samples > len(self._selected):
                raise RuntimeError(
                    "a Frontier Sampling request crossed optimizer-step boundaries"
                )
            groups = [self._make_group(*self._selected.popleft()) for _ in range(num_samples)]
        return groups

    def add_samples(self, samples: list[list[Any]]) -> None:
        # The Polar rollout implementation retries a failed task internally and
        # never calls this hook. Requeueing an arbitrary partial group would
        # violate the one-update-per-distinct-task batch contract.
        if samples:
            raise RuntimeError("Frontier Sampling does not support data-source requeue")

    def _select_next_batch(self) -> None:
        batch_size = int(self.args.rollout_batch_size)
        selection = self.frontier_sampler.sample_batch(batch_size)
        sequence = self._selection_sequence
        self._selection_sequence += 1
        self._selected.extend(
            (index, route, weight, sequence)
            for index, route, weight in zip(
                selection.indices,
                selection.routes,
                selection.weights,
                strict=True,
            )
        )
        logger.info(
            "Frontier Sampling batch=%d tasks=%s routes=%s",
            sequence,
            [self._task_ids[index] for index in selection.indices],
            {route: selection.routes.count(route) for route in set(selection.routes)},
        )

    def _make_group(
        self,
        pool_index: int,
        route: str,
        weight: float,
        sequence: int,
    ) -> list[Any]:
        prompt_sample = self._pool_samples[pool_index]
        group_index = self.sample_group_index
        group: list[Any] = []
        for _ in range(int(self.args.n_samples_per_prompt)):
            sample = copy.deepcopy(prompt_sample)
            sample.group_index = group_index
            sample.index = self.sample_index
            self.sample_index += 1
            metadata = getattr(sample, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
                sample.metadata = metadata
            metadata["frontier_sampling"] = {
                "task_id": self._task_ids[pool_index],
                "pool_index": pool_index,
                "selection_sequence": sequence,
                "route": route,
                "weight_before_rollout": weight,
            }
            group.append(sample)
        self.sample_group_index += 1
        return group

    def update_from_rollout(
        self,
        samples: Sequence[Any],
        raw_rewards: Sequence[float],
    ) -> None:
        """Aggregate per-turn records into trajectories, then task groups."""

        if len(samples) != len(raw_rewards):
            raise ValueError("Frontier Sampling samples/rewards length mismatch")
        trajectories: dict[tuple[int, int], tuple[str, int, float]] = {}
        group_trajectories: dict[int, list[tuple[int, int]]] = {}
        eligible: dict[tuple[int, int], bool] = {}
        excluded_reason: dict[tuple[int, int], str] = {}
        from slime_bridge.outcome import POLICY, OUTCOME_POLICIES, OutcomeContractError, sample_outcome, configured_outcome
        outcome_policy = self._outcome_policy()
        exclude_errors = outcome_policy != "all_sessions_v1"
        for position, (sample, reward) in enumerate(zip(samples, raw_rewards, strict=True)):
            group_index = int(sample.group_index) if sample.group_index is not None else -1
            trajectory_index = int(sample.index) if sample.index is not None else position
            key = (group_index, trajectory_index)
            metadata = getattr(sample, "metadata", None) or {}
            frontier_meta = metadata.get("frontier_sampling") if isinstance(metadata, dict) else None
            if not isinstance(frontier_meta, dict):
                raise ValueError("rollout sample is missing frontier_sampling metadata")
            task_id = str(frontier_meta.get("task_id") or "")
            sequence = int(frontier_meta.get("selection_sequence", -1))
            reward = float(reward)
            if outcome_policy in OUTCOME_POLICIES:
                outcome = configured_outcome(sample, policy=outcome_policy,
                    penalty=getattr(self.args, "polar_model_failure_penalty", -0.2),
                    success_threshold=self._success_threshold,
                    format_failure_train_entire_trajectory=getattr(self.args, "polar_format_failure_train_entire_trajectory", False),
                    budget_stop_reward=getattr(self.args, "polar_budget_stop_reward", 0.5))
                from slime_bridge.reward_options import validate_sample_options
                validate_sample_options(self.args, outcome)
                # Binary task/protocol success is independent of auxiliary final reward.
                reward = outcome["frontier_success"] if outcome["frontier_eligible"] else 0.0
            elif sample_outcome(sample) is not None:
                raise OutcomeContractError("new outcome samples consumed by old Frontier policy")
            else:
                from slime_bridge.reward_options import validate_unversioned_sample_options
                validate_unversioned_sample_options(self.args, sample, reward)
            valid, reason = frontier_outcome_eligibility(sample) if exclude_errors else (True, "legacy")
            eligible[key] = eligible.get(key, True) and valid
            if not valid:
                excluded_reason.setdefault(key, reason)
            if key not in trajectories:
                trajectories[key] = (task_id, sequence, reward)
                group_trajectories.setdefault(group_index, []).append(key)
            else:
                prior_task, prior_sequence, prior_reward = trajectories[key]
                if prior_task != task_id or prior_sequence != sequence:
                    raise ValueError("inconsistent Frontier Sampling metadata within trajectory")
                if not math.isclose(prior_reward, reward, rel_tol=0.0, abs_tol=1e-6):
                    raise ValueError("inconsistent reward across turns of one trajectory")

        expected_groups = int(self.args.rollout_batch_size)
        if len(group_trajectories) != expected_groups:
            raise ValueError(
                f"Frontier Sampling expected {expected_groups} task groups, "
                f"received {len(group_trajectories)}"
            )
        success_rates: dict[str, float] = {}
        seen_task_ids: set[str] = set()
        outcome_groups: list[dict[str, Any]] = []
        observed_sequence: int | None = None
        expected_trajectories = int(self.args.n_samples_per_prompt)
        for keys in group_trajectories.values():
            if len(keys) != expected_trajectories:
                raise ValueError(
                    "Frontier Sampling group trajectory count mismatch: "
                    f"expected={expected_trajectories} observed={len(keys)}"
                )
            task_ids = {trajectories[key][0] for key in keys}
            sequences = {trajectories[key][1] for key in keys}
            if len(task_ids) != 1 or len(sequences) != 1:
                raise ValueError("a Frontier Sampling group mixed tasks or selection sequences")
            task_id = next(iter(task_ids))
            sequence = next(iter(sequences))
            if observed_sequence is None:
                observed_sequence = sequence
            elif sequence != observed_sequence:
                raise ValueError("one optimizer step mixed Frontier Sampling batches")
            if task_id in seen_task_ids:
                raise ValueError("Frontier Sampling selected the same task twice in one step")
            seen_task_ids.add(task_id)
            valid_keys = [key for key in keys if eligible[key]]
            successes = sum(
                trajectories[key][2] if outcome_policy in OUTCOME_POLICIES
                else float(trajectories[key][2] > self._success_threshold)
                for key in valid_keys
            )
            if valid_keys:
                success_rates[task_id] = successes / len(valid_keys)
            # An all-invalid group leaves both EMA and observation count
            # unchanged. Its ordered batch is nevertheless committed below.
            reasons: dict[str, int] = {}
            for key in keys:
                if key in excluded_reason:
                    reason = excluded_reason[key]
                    reasons[reason] = reasons.get(reason, 0) + 1
            outcome_groups.append({
                "task_id": task_id, "episodes": len(keys),
                "valid_episodes": len(valid_keys), "successes": int(successes),
                "success_rate": success_rates.get(task_id), "excluded_reasons": reasons,
            })

        assert observed_sequence is not None
        with self._state_lock:
            if observed_sequence == self._last_updated_sequence:
                logger.warning(
                    "Ignoring duplicate Frontier Sampling reward update for batch=%d",
                    observed_sequence,
                )
                return
            if observed_sequence != self._last_updated_sequence + 1:
                raise RuntimeError(
                    "out-of-order Frontier Sampling reward update: "
                    f"last={self._last_updated_sequence} observed={observed_sequence}"
                )
            self.frontier_sampler.update_task_success_rates(success_rates)
            self._last_updated_sequence = observed_sequence
        logger.info(
            "Frontier Sampling updated batch=%d group_success_mean=%.6f policy=%s updated_tasks=%d skipped_tasks=%d excluded_episodes=%d",
            observed_sequence,
            sum(success_rates.values()) / len(success_rates) if success_rates else 0.0,
            self._outcome_policy(), len(success_rates), len(outcome_groups) - len(success_rates),
            sum(group["episodes"] - group["valid_episodes"] for group in outcome_groups),
        )
        from slime.observability.lightweight_debug import append_lightweight_debug

        append_lightweight_debug({
            "record_type": "frontier_outcome_update", "component": "frontier_sampler",
            "rollout_id": observed_sequence, "outcome_policy": self._outcome_policy(),
            "groups": outcome_groups,
        })

    def save(self, rollout_id: int) -> None:
        validate_runtime_options(self.args)
        if not self.args.rollout_global_dataset:
            return
        with self._state_lock:
            allow_nonexact = self._allows_nonexact_resume()
            if self._selected and not allow_nonexact:
                raise RuntimeError(
                    "refusing to checkpoint Frontier Sampling with a partially drained selection"
                )
            if self._last_updated_sequence != int(rollout_id):
                raise RuntimeError(
                    "refusing to checkpoint Frontier Sampling without committed "
                    "feedback for the trained rollout: "
                    f"rollout_id={int(rollout_id)} "
                    f"last_updated_sequence={self._last_updated_sequence}"
                )
            committed_next_sequence = self._last_updated_sequence + 1
            speculative_sequence_gap = (
                self._selection_sequence - committed_next_sequence
            )
            if speculative_sequence_gap < 0:
                raise RuntimeError(
                    "Frontier Sampling state regressed before checkpoint: "
                    f"selection_sequence={self._selection_sequence} "
                    f"last_updated_sequence={self._last_updated_sequence}"
                )
            if speculative_sequence_gap and not allow_nonexact:
                raise RuntimeError(
                    "refusing to checkpoint Frontier Sampling with "
                    f"{speculative_sequence_gap} speculative selection "
                    "sequence(s) outside non-exact mixed-policy mode"
                )
            state_dict = {
                "sample_offset": 0,
                "epoch_id": self.epoch_id,
                "sample_group_index": self.sample_group_index,
                "sample_index": self.sample_index,
                # Ray's threaded RolloutManager can run generate(N+1) beside
                # save(N). FrontierSampler.state_dict exposes mutable task_stats
                # by reference, so detach the complete checkpoint snapshot
                # while holding the state lock before torch.save releases it.
                "metadata": copy.deepcopy(self.metadata),
                self._STATE_KEY: {
                    "sampler": copy.deepcopy(
                        self.frontier_sampler.state_dict()
                    ),
                    "selection_sequence": self._selection_sequence,
                    "last_updated_sequence": self._last_updated_sequence,
                    "success_threshold": self._success_threshold,
                    "outcome_policy": self._outcome_policy(),
                    "model_failure_penalty": float(getattr(self.args, "polar_model_failure_penalty", -0.2)),
                    "outcome_policy_migrations": copy.deepcopy(getattr(self, "_outcome_policy_migrations", [])),
                    "termination_reward_options_contract": reward_options_contract(self.args),
                    "termination_reward_options_migrations": copy.deepcopy(getattr(self, "_termination_reward_options_migrations", [])),
                    **({"budget_reward_contract": 1,
                        "budget_stop_reward": resolve_budget_stop_reward(BUDGET_SPLIT_POLICY, getattr(self.args, "polar_budget_stop_reward", 0.5)),
                        "budget_reward_migrations": copy.deepcopy(getattr(self, "_budget_reward_migrations", [])),
                        "budget_terminal_advantage_contract": terminal_contract(configured_mode(self.args)),
                        "budget_terminal_advantage_migrations": copy.deepcopy(getattr(self, "_budget_terminal_advantage_migrations", []))}
                       if self._outcome_policy() == BUDGET_SPLIT_POLICY else {}),
                    # Rolling lookahead deliberately advances sampler RNG and
                    # sample ids ahead of the last trained/feedback batch.
                    # These selections are not serialized: on resume they are
                    # discarded, while the advanced RNG and monotonic ids are
                    # retained. This is an explicit non-exact recovery mode.
                    "nonexact_speculative_sequence_gap": speculative_sequence_gap,
                    "nonexact_partial_selected_count": len(self._selected),
                },
            }
        path = Path(self.args.save) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        os.close(fd)
        try:
            torch.save(state_dict, temp_name)
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def load(self, rollout_id: int | None = None) -> None:
        validate_runtime_options(self.args)
        if not self.args.rollout_global_dataset or self.args.load is None:
            return
        path = Path(self.args.load) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
        if not path.exists():
            if rollout_id is not None and int(rollout_id) >= 0:
                raise FileNotFoundError(
                    "Frontier Sampling resume requires its matching data-source checkpoint: "
                    f"{path}"
                )
            # rollout_id=-1 is a fresh run initialized by the four-rollout file.
            self.frontier_sampler.validate_ready()
            return
        state_dict = torch.load(path, map_location="cpu", weights_only=False)
        frontier_state = state_dict.get(self._STATE_KEY)
        if not isinstance(frontier_state, dict):
            raise ValueError(f"checkpoint predates Frontier Sampling state: {path}")
        saved_policy = frontier_state.get("outcome_policy", "all_sessions_v1")
        requested_policy = self._outcome_policy()
        self._outcome_policy_migrations = copy.deepcopy(frontier_state.get("outcome_policy_migrations", []))
        if saved_policy != requested_policy:
            allowed_migration = (
                (saved_policy, requested_policy) in {
                    ("all_sessions_v1", "completed_only_v1"),
                    ("all_sessions_v1", "format_terminal_v1"),
                    ("completed_only_v1", "format_terminal_v1"),
                    ("format_terminal_v1", "terminal_turn_budget_v2"),
                    ("completed_only_v1", "terminal_turn_budget_v2"),
                    ("all_sessions_v1", "terminal_turn_budget_v2"),
                }
                and _as_bool(getattr(self.args, "frontier_allow_outcome_policy_migration", False))
            )
            if not allowed_migration:
                raise ValueError(f"Frontier outcome policy mismatch: {saved_policy} -> {requested_policy}")
            logger.warning(
                "Authorized Frontier outcome policy migration %s -> %s: preserve historical EMA, RNG and committed sequence; filter future outcomes only",
                saved_policy, requested_policy,
            )
            self._outcome_policy_migrations.append({
                "from": saved_policy, "to": requested_policy,
                "checkpoint_rollout_id": rollout_id, "historical_ema_recomputed": False,
            })
        elif requested_policy in {"format_terminal_v1", "terminal_turn_budget_v2", "budget_split_grpo_v3"} and frontier_state.get("model_failure_penalty") != float(getattr(self.args, "polar_model_failure_penalty", -0.2)):
            raise ValueError("model failure training reward contract mismatch")
        budget_reward_migrations = restore_budget_reward_contract(self.args, frontier_state, rollout_id)
        terminal_migrations = restore_terminal_contract(self.args, frontier_state, rollout_id)
        reward_options_migrations = restore_reward_options_contract(self.args, frontier_state, rollout_id)
        if not math.isclose(
            float(frontier_state.get("success_threshold", float("nan"))),
            self._success_threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Frontier Sampling checkpoint success threshold mismatch")
        with self._state_lock:
            self.frontier_sampler.load_state_dict(frontier_state["sampler"])
            self._budget_reward_migrations = copy.deepcopy(budget_reward_migrations)
            self._budget_terminal_advantage_migrations = terminal_migrations
            self._termination_reward_options_migrations = reward_options_migrations
            saved_selection_sequence = int(frontier_state["selection_sequence"])
            self._last_updated_sequence = int(frontier_state["last_updated_sequence"])
            if (
                rollout_id is not None
                and int(rollout_id) >= 0
                and self._last_updated_sequence != int(rollout_id)
            ):
                raise ValueError(
                    "Frontier Sampling checkpoint is missing committed feedback "
                    "for its trained rollout: "
                    f"rollout_id={int(rollout_id)} "
                    f"last_updated_sequence={self._last_updated_sequence}"
                )
            committed_next_sequence = self._last_updated_sequence + 1
            if saved_selection_sequence < committed_next_sequence:
                raise ValueError(
                    "Frontier Sampling checkpoint selection sequence regressed: "
                    f"selection_sequence={saved_selection_sequence} "
                    f"last_updated_sequence={self._last_updated_sequence}"
                )
            speculative_gap = saved_selection_sequence - committed_next_sequence
            if speculative_gap and not self._allows_nonexact_resume():
                raise ValueError(
                    "Frontier Sampling checkpoint is not at a completed step boundary"
                )
            # Speculative selections/results are intentionally not restored.
            # Rebase their ordering labels to the first uncommitted sequence,
            # but retain the checkpoint's already-advanced sampler RNG and
            # sample/group counters. This avoids pretending that discarded
            # batches updated task statistics and avoids reusing task ids.
            self._selection_sequence = committed_next_sequence
            self._selected.clear()
            self.sample_group_index = int(state_dict.get("sample_group_index", 0))
            self.sample_index = int(state_dict.get("sample_index", 0))
            self.metadata = state_dict.get("metadata", {})
        if speculative_gap:
            logger.warning(
                "Non-exact Frontier resume discarded %d speculative selection "
                "sequence(s) [%d, %d); sampler RNG and sample ids remain advanced",
                speculative_gap,
                committed_next_sequence,
                saved_selection_sequence,
            )
        if len(reward_options_migrations) > len(frontier_state.get("termination_reward_options_migrations", [])):
            logger.info("TERMINATION_REWARD_OPTIONS_MIGRATION %s", json.dumps(reward_options_migrations[-1], sort_keys=True))
        logger.info("Loaded Frontier Sampling state from %s", path)

    def _allows_nonexact_resume(self) -> bool:
        """Whether rolling mixed-policy lookahead may discard speculation."""

        return (
            _as_bool(
                getattr(self.args, "polar_allow_mixed_policy_episode", False)
            )
            and int(
                getattr(self.args, "polar_rollout_admission_window", 0) or 0
            )
            > 0
        )


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
