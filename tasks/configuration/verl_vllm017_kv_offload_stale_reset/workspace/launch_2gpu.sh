#!/usr/bin/env bash
# GSM8K GRPO (run_grpo_gsm8k.sh) on a node with 2 x 10 GB GPUs: 512-problem subset, 120 steps.
# Extra Hydra overrides can be appended as arguments.
set -euo pipefail
cd "$(dirname "$0")"
export RUN_NAME=${RUN_NAME:-grpo_gsm8k_sub512_s42}
export STEPS=${STEPS:-120}
export SEED=${SEED:-42}

OVERRIDES=(
  # 2 x 10 GB: fp32 master weights sharded over both GPUs, small micro-batches,
  # actor/ref parked on CPU while the rollout servers generate.
  trainer.n_gpus_per_node=2
  actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45
  actor_rollout_ref.rollout.calculate_log_probs=True
  actor_rollout_ref.actor.fsdp_config.param_offload=True
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  # Each rollout server gets 4.5 GB of a card, which leaves little room for KV cache:
  # let it spill to host RAM (8 GiB per replica).
  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_offloading_size=8
  +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_hybrid_kv_cache_manager=true   # required by vLLM 0.17 with kv_offloading_size
  # Small-data setting: 512 training problems = 8 steps per pass, 15 passes; validate every 10 steps.
  trainer.test_freq=10
  data.train_max_samples=512
)
bash run_grpo_gsm8k.sh "${OVERRIDES[@]}" "$@"
