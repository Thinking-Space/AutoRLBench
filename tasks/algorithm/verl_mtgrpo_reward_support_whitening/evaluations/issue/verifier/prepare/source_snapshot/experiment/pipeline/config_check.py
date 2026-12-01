"""Compose real upstream Hydra configs on CPU without importing torch or Ray.

This checks configuration composition only; it cannot validate GPU execution.
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def main() -> None:
    source = Path(os.environ["VERL_SOURCE_DIR"])
    with initialize_config_dir(config_dir=str(source.resolve() / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=sys.argv[1:])
    result = OmegaConf.to_container(config, resolve=True)
    expected = "grpo" if os.environ.get("ARLB_MODE") == "smoke" else "mtgrpo"
    assert config.algorithm.adv_estimator == expected
    assert config.actor_rollout_ref.rollout.mode == "async"
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "neutral_tool"
    assert not config.critic.enable and not config.reward_model.enable
    assert not config.algorithm.use_kl_in_reward
    assert not config.actor_rollout_ref.actor.use_kl_loss
    assert config.actor_rollout_ref.actor.entropy_coeff == 0
    assert config.actor_rollout_ref.actor.use_torch_compile is False
    assert config.actor_rollout_ref.actor.fsdp_config.model_dtype == "fp32"
    assert config.actor_rollout_ref.model.external_lib == (None if expected == "grpo" else "runtime_bootstrap")
    assert config.ray_kwargs.ray_init._temp_dir == os.environ["RAY_TMPDIR"]
    assert config.ray_kwargs.ray_init.object_spilling_directory == str(Path(os.environ["XDG_CACHE_HOME"]) / "ray/spill")
    run_dir = Path(os.environ["ARLB_RUN_DIR"])
    (run_dir / "manifests/composed_config.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "CPU_config_composed_only", "adv_estimator": expected,
                      "gpu_training_validated": False}))


if __name__ == "__main__":
    main()
