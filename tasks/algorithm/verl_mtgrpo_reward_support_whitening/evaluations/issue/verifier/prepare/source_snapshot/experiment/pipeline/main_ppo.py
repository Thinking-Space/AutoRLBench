"""Thin task entry point over the pinned official veRL PPO implementation.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import hydra
import numpy as np
import ray
import torch
from omegaconf import OmegaConf

import verl.trainer.main_ppo as official


class EvidenceTrainer(official.RayPPOTrainer):
    def _get_gen_batch(self, batch):
        # Metadata only: retain the driver's actual step for the actor recorder.
        batch.meta_info["global_steps"] = int(self.global_steps)
        return super()._get_gen_batch(batch)

    def _validate(self):
        from validation_evidence import observe_validation_reward

        # The original reward callable, generation and aggregation all run once.
        # Ragged tool/token evidence is kept outside reward_extra_info metrics.
        with observe_validation_reward(
            self, Path(os.environ["ARLB_RUN_DIR"]), Path(os.environ["ARLB_STORAGE_ROOT"]),
            int(self.global_steps),
        ):
            return super()._validate()


class NeutralTaskRunner(official.TaskRunner):
    def add_critic_worker(self, config):
        if official.need_critic(config):
            return super().add_critic_worker(config)
        return None

    def run(self, config):
        import runtime_bootstrap

        runtime_bootstrap.install()
        from verl.utils.tracking import FileLogger
        from metric_scalars import python_metric_values

        if not getattr(FileLogger.log, "_arlb_flush", False):
            original_log = FileLogger.log

            def flush_log(logger, data, step):
                original_log(logger, python_metric_values(data), python_metric_values(step))
                logger.fp.flush()

            flush_log._arlb_flush = True
            FileLogger.log = flush_log
        seed = int(os.environ.get("SEED", "1729"))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        config_dict = OmegaConf.to_container(config, resolve=True)
        manifest_dir = Path(os.environ["ARLB_RUN_DIR"]) / "manifests"
        (manifest_dir / "resolved_config.json").write_text(
            json.dumps(config_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (manifest_dir / "runner.json").write_text(
            json.dumps({"seed": seed, "mode": os.environ.get("ARLB_MODE", "experiment"),
                        "official_main": official.__file__,
                        "trainer": "official RayPPOTrainer with step and validation observations",
                        "file_logger": "official FileLogger with equal-valued NumPy metric scalars and per-step flush",
                        "status": "worker_initialization_not_yet_complete"}, indent=2) + "\n",
            encoding="utf-8",
        )
        # Keep official construction, worker initialization and the whole fit loop.
        official.RayPPOTrainer = EvidenceTrainer
        return super().run(config)


_CONFIG_DIR = str(Path(official.__file__).resolve().parent / "config")


@hydra.main(config_path=_CONFIG_DIR, config_name="ppo_trainer", version_base=None)
def main(config):
    import runtime_bootstrap

    runtime_bootstrap.install()
    official.run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(NeutralTaskRunner))


if __name__ == "__main__":
    main()
