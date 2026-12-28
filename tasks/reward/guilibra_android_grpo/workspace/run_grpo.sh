#!/usr/bin/env bash
set -euo pipefail
workspace=${AUTORLBENCH_WORKSPACE:-$(cd "$(dirname "$0")" && pwd)}
runtime="$workspace/EasyR1"
export RUN_OUTPUT="${AUTORLBENCH_RESULTS:?}/experiment_logs"
mkdir -p "$RUN_OUTPUT"
export PYTHONPATH="$runtime${AUTORLBENCH_PREPARED:+:$AUTORLBENCH_PREPARED/pysite}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=1
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=2
export RAY_USAGE_STATS_ENABLED=0
cd "$runtime"
cmd=(python -u -m verl.trainer.main config="$runtime/examples/config.yaml"
  data.train_files="$workspace/data/train.parquet" data.val_files="$workspace/data/eval.parquet"
  data.format_prompt="$runtime/examples/format_prompt/guir1_r+g_notemplate.jinja" data.prompt_key=context
  data.rollout_batch_size=8 data.val_batch_size=8 data.seed=1 data.shuffle=true
  data.max_prompt_length=8092 data.max_response_length=1500 data.min_pixels=262144 data.max_pixels=2508800
  worker.actor.model.model_path="$workspace/model" worker.actor.global_batch_size=8
  worker.actor.micro_batch_size_per_device_for_update=1 worker.actor.micro_batch_size_per_device_for_experience=1
  worker.actor.padding_free=true worker.actor.dynamic_batching=false worker.actor.use_torch_compile=false
  worker.actor.ulysses_size=1 worker.actor.ppo_epochs=1 worker.actor.model.freeze_vision_tower=false
  worker.actor.loss_avg_mode=token worker.actor.optim.strategy=adamw_bf16
  worker.actor.clip_ratio_low=0.2 worker.actor.clip_ratio_high=0.2
  worker.rollout.n=8 worker.rollout.top_p=0.98 worker.rollout.temperature=1.0 worker.rollout.top_k=-1
  worker.rollout.seed=1 worker.rollout.tensor_parallel_size=1 worker.rollout.enforce_eager=true
  worker.rollout.limit_images=1 worker.rollout.gpu_memory_utilization="${GUI_LIBRA_ROLLOUT_GPU_MEMORY_FRACTION:-0.60}"
  worker.rollout.val_override_config.temperature=0.0 worker.rollout.val_override_config.top_p=1.0
  worker.reward.reward_type=sequential worker.reward.reward_function="$runtime/examples/reward_function/r1gui.py:compute_score"
  algorithm.adv_estimator=grpo_weighted_positive_negative algorithm.weighted_posneg_base=0.5
  algorithm.weighted_posneg_coef=1.5 algorithm.disable_kl=false algorithm.use_kl_loss=true algorithm.kl_coef=0.001
  trainer.project_name=gui_libra trainer.experiment_name=android 'trainer.logger=[file,console]'
  trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_epochs=1 trainer.max_steps=3
  trainer.val_before_train=false trainer.val_freq=-1 trainer.val_generations_to_log=0
  trainer.find_last_checkpoint=false trainer.save_model_only=true trainer.save_freq=3 trainer.save_limit=1
  trainer.save_checkpoint_path="$RUN_OUTPUT/checkpoints")
"${cmd[@]}" 2>&1 | tee "$RUN_OUTPUT/native-trainer.log"
