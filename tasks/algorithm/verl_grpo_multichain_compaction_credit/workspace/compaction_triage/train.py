"""Launch veRL multi-turn GRPO with context compaction on the incident log-triage environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from compaction_triage.workload import SYSTEM_PROMPT, make_case


def install_metrics_capture(output_dir: Path) -> None:
    import torch
    from verl.utils.tracking import Tracking

    original_log = Tracking.log

    def log(self, data, step, backend=None):
        def encode(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            if hasattr(value, "item"):
                return value.item()
            return str(value)

        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **data}, default=encode) + "\n")
        return original_log(self, data, step, backend)

    Tracking.log = log


def build_datasets(output_dir: Path, train_count: int, val_count: int) -> tuple[Path, Path]:
    import datasets

    paths = {}
    for split, count in (("train", train_count), ("val", val_count)):
        rows = []
        for idx in range(count):
            case = make_case(split, idx)
            rows.append(
                {
                    "data_source": "incident_triage",
                    "agent_name": "compaction_tool_agent",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": case.question},
                    ],
                    "reward_model": {"style": "rule", "ground_truth": case.case_id},
                    "extra_info": {
                        "index": idx,
                        "split": split,
                        "case_id": case.case_id,
                        "need_tools_kwargs": True,
                        "tools_kwargs": {
                            "log_inspector": {"create_kwargs": {"case_id": case.case_id}}
                        },
                    },
                }
            )
        out_path = output_dir / f"{split}.parquet"
        datasets.Dataset.from_list(rows).to_parquet(str(out_path))
        paths[split] = out_path
    return paths["train"], paths["val"]


def main() -> None:
    import ray
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from transformers import set_seed

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--test-freq", type=int, default=10)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rollout-n", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["TRIAGE_RUN_DIR"] = str(args.output)
    os.environ["VERL_FILE_LOGGER_PATH"] = str(args.output / "metrics.jsonl")
    set_seed(args.seed)

    train_parquet, val_parquet = build_datasets(args.output, args.train_size, args.val_size)

    tool_config_path = args.output / "tools.json"
    tool_config_path.write_text(
        json.dumps(
            {
                "tools": [
                    {
                        "class_name": "compaction_triage.verl_adapter.LogInspectorTool",
                        "config": {"type": "native"},
                    }
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    agent_loop_config_path = args.output / "agent_loops.yaml"
    agent_loop_config_path.write_text(
        "- name: compaction_tool_agent\n"
        "  _target_: compaction_triage.compaction_agent_loop.CompactionToolAgentLoop\n",
        encoding="utf-8",
    )

    adapter_path = str(Path(__file__).resolve().with_name("verl_adapter.py"))
    overrides = [
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=True",
        "algorithm.use_kl_in_reward=False",
        f"data.train_files={train_parquet}",
        f"data.val_files={val_parquet}",
        f"data.train_batch_size={args.batch_size}",
        f"data.val_batch_size={args.val_size}",
        "data.max_prompt_length=1024",
        "data.max_response_length=2048",
        "data.dataloader_num_workers=0",
        f"data.seed={args.seed}",
        "data.truncation=error",
        "+data.apply_chat_template_kwargs.enable_thinking=False",
        f"actor_rollout_ref.model.path={args.model}",
        "actor_rollout_ref.model.use_remove_padding=False",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "+actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_size}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.actor.optim.lr=5e-6",
        "actor_rollout_ref.actor.optim.weight_decay=0.0",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean",
        "actor_rollout_ref.actor.entropy_coeff=0.0",
        "actor_rollout_ref.actor.use_dynamic_bsz=False",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.mode=async",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        f"actor_rollout_ref.rollout.n={args.rollout_n}",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=0.95",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.40",
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.max_model_len=3584",
        "actor_rollout_ref.rollout.max_num_seqs=32",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.rollout.calculate_log_probs=True",
        "actor_rollout_ref.rollout.agent.num_workers=1",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={agent_loop_config_path}",
        "actor_rollout_ref.rollout.agent.default_agent_loop=compaction_tool_agent",
        "actor_rollout_ref.rollout.multi_turn.enable=True",
        "actor_rollout_ref.rollout.multi_turn.format=hermes",
        "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8",
        "actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1",
        "actor_rollout_ref.rollout.multi_turn.max_tool_response_length=4096",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={tool_config_path}",
        f"actor_rollout_ref.rollout.seed={args.seed}",
        "actor_rollout_ref.rollout.val_kwargs.n=1",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=False",
        "reward.num_workers=2",
        f"reward.custom_reward_function.path={adapter_path}",
        "reward.custom_reward_function.name=compute_score",
        "trainer.use_v1=False",
        f"trainer.n_gpus_per_node={args.gpus}",
        "trainer.nnodes=1",
        "trainer.val_before_train=True",
        "trainer.logger=[console]",
        "trainer.project_name=compaction_triage_grpo",
        f"trainer.experiment_name={args.output.name}",
        "trainer.save_freq=-1",
        f"trainer.test_freq={args.test_freq}",
        f"trainer.total_training_steps={args.steps}",
        "trainer.total_epochs=10",
        f"trainer.default_local_dir={args.output}/checkpoints",
        f"trainer.rollout_data_dir={args.output}/rollouts",
        f"trainer.validation_data_dir={args.output}/validation",
        "trainer.log_val_generations=10",
    ]

    with initialize_config_dir(
        config_dir=str(Path(verl.__file__).parent / "trainer/config"),
        version_base=None,
    ):
        config = compose(config_name="ppo_trainer", overrides=overrides)
    OmegaConf.save(config, args.output / "effective_config.yaml")

    @ray.remote
    class TriageRunner:
        def run(self, cfg):
            from verl.trainer.main_ppo_v0 import TaskRunner

            set_seed(args.seed)
            install_metrics_capture(args.output)
            runner = TaskRunner.__ray_metadata__.modified_class()
            return runner.run(cfg)

    from verl.trainer.main_ppo import run_ppo

    run_ppo(config, task_runner_class=TriageRunner)
    ray.shutdown()


if __name__ == "__main__":
    main()
