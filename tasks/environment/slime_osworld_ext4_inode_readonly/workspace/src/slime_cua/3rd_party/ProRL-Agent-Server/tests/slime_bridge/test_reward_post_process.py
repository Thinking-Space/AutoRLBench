from __future__ import annotations

from enum import Enum
from types import SimpleNamespace

import pytest

from slime_bridge.reward_post_process import post_process_rewards


class _Status(str, Enum):
    COMPLETED = "completed"


class _Sample:
    def __init__(self, *, group_index: int, index: int, reward: float) -> None:
        self.group_index = group_index
        self.index = index
        self.reward = {"score": reward}
        self.status = _Status.COMPLETED

    def get_reward_value(self, args) -> float:
        return float(self.reward[args.reward_key])


def test_trajectory_reward_is_broadcast_to_unequal_turn_counts() -> None:
    # One session emitted 25 per-turn training sequences and the other emitted
    # only three.  They must still enter the GRPO baseline exactly once each.
    samples = [
        *[_Sample(group_index=0, index=10, reward=1.0) for _ in range(25)],
        *[_Sample(group_index=0, index=11, reward=0.0) for _ in range(3)],
    ]
    args = SimpleNamespace(
        reward_key="score",
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
    )

    raw, advantages = post_process_rewards(args, samples)

    assert raw == [1.0] * 25 + [0.0] * 3
    assert advantages[:25] == pytest.approx([2**-0.5] * 25, rel=1e-5)
    assert advantages[25:] == pytest.approx([-(2**-0.5)] * 3, rel=1e-5)

