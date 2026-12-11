#!/usr/bin/env python3
"""Author-side arm check (never shipped to the agent-facing workspace).

Asks one question with no learning involved: does a Dict observation returned by
ShmemVectorEnv change after later env.step calls? Prints one JSON line.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import sys
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import numpy as np
import torch

import tianshou
from tianshou.env import ShmemVectorEnv

KEYS = ["observation", "achieved_goal", "desired_goal"]


def make(task: str) -> gym.Env:
    import gymnasium_robotics  # noqa: F401,F811

    return gym.make(task)


def main() -> None:
    task = sys.argv[1]
    envs = ShmemVectorEnv([lambda: make(task) for _ in range(4)])
    envs.seed(0)
    obs, _ = envs.reset()
    first = obs[0]
    snapshot = copy.deepcopy({k: np.array(first[k]) for k in KEYS})
    acts = np.stack([envs.action_space[0].sample() for _ in range(len(envs))])
    for _ in range(3):
        envs.step(acts)
    changed = {k: bool(not np.array_equal(snapshot[k], first[k])) for k in KEYS}
    envs.close()
    subproc = Path(tianshou.__file__).parent / "env" / "worker" / "subproc.py"
    print(
        "ARM_CHECK "
        + json.dumps(
            {
                "task": task,
                "retained_obs_changed_after_step": changed,
                "any_changed": any(changed.values()),
                "subproc_sha256": hashlib.sha256(subproc.read_bytes()).hexdigest(),
                "tianshou_file": str(tianshou.__file__),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "gymnasium": gym.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
