"""Frontier Sampling primitives adapted from THUDM/SCALE-CUA.

The sampling rule follows ``scalecua_rl/trainer/src/agentrl/trainer/agentic/
dynamic_sampler.py`` from THUDM/SCALE-CUA commit
``3929e2fe364623153f2caa94ead71dc1aea50fb0``:

* rank the full task pool by a Gaussian weight around the target pass rate;
* use the top ``3 * batch_size`` tasks as the frontier candidate pool;
* draw ``int((1 - random_ratio) * batch_size)`` tasks from that pool by
  weight, without replacement; and
* draw the rest uniformly from outside the candidate pool.

This module deliberately adds stricter validation and checkpoint metadata than
the upstream implementation.  In particular, an all-zero/cold-start pool is a
hard error rather than a silent sampling failure, and checkpoint restore is
bound to a hash of stable task ids.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch


UPSTREAM_REPOSITORY = "https://github.com/THUDM/SCALE-CUA"
UPSTREAM_COMMIT = "3929e2fe364623153f2caa94ead71dc1aea50fb0"
STATE_SCHEMA_VERSION = 1


def task_pool_hash(task_ids: Sequence[str]) -> str:
    """Return an order-sensitive digest of the stable task-id pool."""

    payload = json.dumps(list(task_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FrontierBatch:
    """One optimizer step's distinct task selection."""

    indices: tuple[int, ...]
    routes: tuple[str, ...]
    weights: tuple[float, ...]
    candidate_indices: tuple[int, ...]


class FrontierSampler:
    """Stateful SCALE-CUA Frontier Sampling over stable task ids."""

    def __init__(
        self,
        task_ids: Sequence[str],
        *,
        target_success_rate: float = 0.5,
        sigma: float = 0.25,
        ema_alpha: float = 0.2,
        random_sample_ratio: float = 0.2,
        initial_weight: float = 0.0,
        exploration_bonus: float = 0.0,
        seed: int = 42,
        initial_pass_rates: Mapping[str, float] | None = None,
    ) -> None:
        self.task_ids = tuple(str(task_id) for task_id in task_ids)
        if not self.task_ids:
            raise ValueError("Frontier Sampling requires a non-empty task pool")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("Frontier Sampling task ids must be unique")
        if not 0.0 <= target_success_rate <= 1.0:
            raise ValueError("target_success_rate must be between 0 and 1")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if not 0.0 <= random_sample_ratio <= 1.0:
            raise ValueError("random_sample_ratio must be between 0 and 1")
        if initial_weight < 0 or exploration_bonus < 0:
            raise ValueError("initial_weight and exploration_bonus must be non-negative")

        self.target_success_rate = float(target_success_rate)
        self.sigma = float(sigma)
        self.ema_alpha = float(ema_alpha)
        self.random_sample_ratio = float(random_sample_ratio)
        self.initial_weight = float(initial_weight)
        self.exploration_bonus = float(exploration_bonus)
        self.seed = int(seed)
        self.pool_hash = task_pool_hash(self.task_ids)
        self.generator = torch.Generator()
        self.generator.manual_seed(self.seed)
        self.task_stats: dict[str, dict[str, float | int]] = {}

        if initial_pass_rates is not None:
            unknown = set(initial_pass_rates).difference(self.task_ids)
            if unknown:
                preview = sorted(unknown)[:3]
                raise ValueError(f"initial pass-rate file has unknown task ids: {preview}")
            for task_id, pass_rate in initial_pass_rates.items():
                rate = float(pass_rate)
                if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
                    raise ValueError(f"invalid initial pass rate for {task_id!r}: {pass_rate!r}")
                self.task_stats[str(task_id)] = {
                    "ema_success_rate": rate,
                    "count": 0,
                }

    def validate_ready(self) -> None:
        """Fail closed when zero-default cold-start statistics are incomplete."""

        if self.initial_weight != 0.0:
            return
        missing = [task_id for task_id in self.task_ids if task_id not in self.task_stats]
        if missing:
            raise RuntimeError(
                "Frontier Sampling initial_weight=0 requires pass-rate statistics for "
                f"every task; missing {len(missing)}/{len(self.task_ids)} (first={missing[0]!r})"
            )

    def task_weight(self, task_id: str) -> float:
        stats = self.task_stats.get(task_id)
        if stats is None:
            return self.initial_weight
        ema_rate = float(stats["ema_success_rate"])
        diff = ema_rate - self.target_success_rate
        base = math.exp(-(diff * diff) / (2.0 * self.sigma * self.sigma))
        count = int(stats["count"])
        bonus = self.exploration_bonus / (1.0 + math.log1p(count))
        return base + bonus

    def compute_weights(self) -> torch.Tensor:
        return torch.tensor(
            [self.task_weight(task_id) for task_id in self.task_ids],
            dtype=torch.float32,
        )

    def sample_batch(self, batch_size: int) -> FrontierBatch:
        """Sample distinct tasks using SCALE-CUA's top-3B plus random rule."""

        self.validate_ready()
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        task_count = len(self.task_ids)
        if batch_size > task_count:
            raise ValueError(
                f"batch_size={batch_size} exceeds task pool size={task_count}; "
                "Frontier Sampling does not duplicate tasks within a step"
            )

        weights = self.compute_weights()
        if not bool(torch.isfinite(weights).all()):
            raise RuntimeError("Frontier Sampling produced a non-finite weight")
        if float(weights.max().item()) <= 0.0:
            raise RuntimeError("Frontier Sampling produced an all-zero task pool")

        ranked = sorted(range(task_count), key=lambda idx: (-float(weights[idx]), idx))
        candidate_size = min(3 * batch_size, task_count)
        candidates = ranked[:candidate_size]
        outside = ranked[candidate_size:]

        weighted_count = int(batch_size * (1.0 - self.random_sample_ratio))
        random_count = batch_size - weighted_count
        if weighted_count > len(candidates):
            raise RuntimeError("frontier candidate pool is too small for weighted selection")
        if random_count > len(outside):
            raise RuntimeError(
                "Frontier Sampling's uniform branch must sample outside the top-3B pool, "
                f"but needs {random_count} tasks and only {len(outside)} are available"
            )

        weighted_indices: list[int] = []
        if weighted_count:
            candidate_weights = weights[candidates]
            if int(torch.count_nonzero(candidate_weights).item()) < weighted_count:
                raise RuntimeError(
                    "not enough non-zero frontier candidates for weighted sampling; "
                    "check cold-start coverage/initial_weight"
                )
            positions = torch.multinomial(
                candidate_weights,
                weighted_count,
                replacement=False,
                generator=self.generator,
            ).tolist()
            weighted_indices = [candidates[position] for position in positions]

        random_indices: list[int] = []
        if random_count:
            positions = torch.randperm(len(outside), generator=self.generator)[:random_count]
            random_indices = [outside[position] for position in positions.tolist()]

        indices = weighted_indices + random_indices
        routes = ["frontier"] * len(weighted_indices) + ["uniform"] * len(random_indices)
        if len(indices) > 1:
            permutation = torch.randperm(len(indices), generator=self.generator).tolist()
            indices = [indices[position] for position in permutation]
            routes = [routes[position] for position in permutation]

        if len(indices) != batch_size or len(set(indices)) != batch_size:
            raise RuntimeError("Frontier Sampling failed to produce a full distinct batch")
        return FrontierBatch(
            indices=tuple(indices),
            routes=tuple(routes),
            weights=tuple(float(weights[index]) for index in indices),
            candidate_indices=tuple(candidates),
        )

    def update_task_success_rates(self, success_rates: Mapping[str, float]) -> None:
        """Apply exactly one EMA update per task group."""

        for task_id, success_rate in success_rates.items():
            if task_id not in self.task_ids:
                raise KeyError(f"cannot update unknown Frontier Sampling task {task_id!r}")
            success_rate = float(success_rate)
            if not math.isfinite(success_rate) or not 0.0 <= success_rate <= 1.0:
                raise ValueError(f"invalid group success rate for {task_id!r}: {success_rate!r}")
            stats = self.task_stats.get(task_id)
            if stats is None:
                # Matches upstream behavior for a newly observed task: its
                # first group establishes the EMA without an artificial prior.
                self.task_stats[task_id] = {
                    "ema_success_rate": success_rate,
                    "count": 1,
                }
                continue
            old_rate = float(stats["ema_success_rate"])
            stats["ema_success_rate"] = (
                (1.0 - self.ema_alpha) * old_rate + self.ema_alpha * success_rate
            )
            stats["count"] = int(stats["count"]) + 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
            "task_pool_hash": self.pool_hash,
            "task_count": len(self.task_ids),
            "task_stats": self.task_stats,
            "generator_state": self.generator.get_state(),
            "config": {
                "target_success_rate": self.target_success_rate,
                "sigma": self.sigma,
                "ema_alpha": self.ema_alpha,
                "random_sample_ratio": self.random_sample_ratio,
                "initial_weight": self.initial_weight,
                "exploration_bonus": self.exploration_bonus,
                "seed": self.seed,
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("schema_version", -1)) != STATE_SCHEMA_VERSION:
            raise ValueError("unsupported Frontier Sampling checkpoint schema")
        if state.get("task_pool_hash") != self.pool_hash:
            raise ValueError(
                "Frontier Sampling checkpoint task-pool hash mismatch: "
                f"checkpoint={state.get('task_pool_hash')} current={self.pool_hash}"
            )
        if int(state.get("task_count", -1)) != len(self.task_ids):
            raise ValueError("Frontier Sampling checkpoint task count mismatch")
        saved_config = state.get("config") or {}
        current_config = self.state_dict()["config"]
        if saved_config != current_config:
            raise ValueError(
                "Frontier Sampling checkpoint configuration mismatch: "
                f"checkpoint={saved_config!r} current={current_config!r}"
            )

        raw_stats = state.get("task_stats")
        if not isinstance(raw_stats, Mapping):
            raise ValueError("Frontier Sampling checkpoint has invalid task_stats")
        restored: dict[str, dict[str, float | int]] = {}
        for task_id, stats in raw_stats.items():
            if task_id not in self.task_ids or not isinstance(stats, Mapping):
                raise ValueError(f"invalid Frontier Sampling checkpoint task {task_id!r}")
            rate = float(stats["ema_success_rate"])
            count = int(stats["count"])
            if not 0.0 <= rate <= 1.0 or count < 0:
                raise ValueError(f"invalid Frontier Sampling stats for {task_id!r}")
            restored[str(task_id)] = {"ema_success_rate": rate, "count": count}
        self.task_stats = restored
        generator_state = state.get("generator_state")
        if not isinstance(generator_state, torch.Tensor):
            raise ValueError("Frontier Sampling checkpoint is missing generator state")
        self.generator.set_state(generator_state)
        self.validate_ready()


def load_initial_pass_rate_manifest(
    path: str,
    *,
    expected_task_ids: Sequence[str],
    expected_success_threshold: float,
) -> dict[str, float]:
    """Load the versioned four-rollout cold-start artifact."""

    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or int(manifest.get("schema_version", -1)) != 1:
        raise ValueError(f"unsupported Frontier Sampling initial-pass-rate file: {path}")
    expected_hash = task_pool_hash(expected_task_ids)
    if manifest.get("task_pool_hash") != expected_hash:
        raise ValueError(
            "Frontier Sampling initial-pass-rate task-pool hash mismatch: "
            f"file={manifest.get('task_pool_hash')} current={expected_hash}"
        )
    if int(manifest.get("task_count", -1)) != len(expected_task_ids):
        raise ValueError("Frontier Sampling initial-pass-rate task count mismatch")
    if int(manifest.get("rollouts_per_task", -1)) != 4:
        raise ValueError(
            "Frontier Sampling cold start requires exactly four rollouts per task"
        )
    threshold = float(manifest.get("success_threshold", float("nan")))
    if not math.isclose(threshold, expected_success_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "Frontier Sampling success threshold mismatch: "
            f"file={threshold} configured={expected_success_threshold}"
        )
    tasks = manifest.get("tasks")
    if not isinstance(tasks, dict):
        raise ValueError("Frontier Sampling initial-pass-rate file has no tasks mapping")
    rates: dict[str, float] = {}
    for task_id, record in tasks.items():
        if isinstance(record, dict):
            rate = record.get("success_rate")
            scores = record.get("scores")
            session_ids = record.get("session_ids")
            if not isinstance(scores, list) or len(scores) != 4:
                raise ValueError(f"cold-start task {task_id!r} does not have four scores")
            if (
                not isinstance(session_ids, list)
                or len(session_ids) != 4
                or len(set(session_ids)) != 4
            ):
                raise ValueError(
                    f"cold-start task {task_id!r} does not have four unique sessions"
                )
            recomputed_rate = sum(
                float(float(score) > expected_success_threshold) for score in scores
            ) / 4.0
            if not math.isclose(
                float(rate), recomputed_rate, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"cold-start task {task_id!r} success_rate does not match its scores"
                )
        else:
            raise ValueError(
                f"cold-start task {task_id!r} must include score/session evidence"
            )
        rates[str(task_id)] = float(rate)
    if set(rates) != set(expected_task_ids):
        missing = set(expected_task_ids).difference(rates)
        extra = set(rates).difference(expected_task_ids)
        raise ValueError(
            "Frontier Sampling initial-pass-rate coverage mismatch: "
            f"missing={len(missing)} extra={len(extra)}"
        )
    return rates
