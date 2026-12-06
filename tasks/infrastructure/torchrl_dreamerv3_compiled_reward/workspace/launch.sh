#!/usr/bin/env bash
set -euo pipefail

: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_RESULTS:?}"

output="$AUTORLBENCH_RESULTS/experiment"
mkdir -p "$output"
export PYTHONPATH="$AUTORLBENCH_WORKSPACE/rl:$AUTORLBENCH_PREPARED/pysite"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export TORCHINDUCTOR_CACHE_DIR="$output/inductor_cache"
export TRITON_CACHE_DIR="$output/triton_cache"
cd "$AUTORLBENCH_WORKSPACE/rl"

exec python3 -B sota-implementations/dreamer_v3/train.py \
  --config-name=config \
  env.backend=gym env.name=Pendulum-v1 env.task=null env.seed=0 \
  env.max_episode_steps=200 \
  collector.num_envs=16 collector.frames_per_batch=16 \
  collector.total_frames=4096 collector.count_reset_records=false \
  replay_buffer.device=cpu replay_buffer.buffer_size=32768 \
  replay_buffer.batch_size=16 replay_buffer.seq_len=64 replay_buffer.warmup_factor=2 \
  networks.rnn_hidden_dim=512 networks.num_categoricals=32 networks.num_classes=4 \
  networks.hidden_dim=64 networks.decoder_event_dims=null \
  networks.num_reward_bins=255 networks.num_value_bins=255 \
  optimization.device=cuda:0 optimization.mixed_precision=true \
  optimization.compile=auto optimization.compile_train_step=null \
  optimization.compile_rssm=null optimization.rssm_scan_unroll=8 \
  optimization.cudagraph_train_step=null optimization.deferred_policy_sync=true \
  optimization.separate_policy_rng=true optimization.train_ratio=1024 \
  logger.backend=null logger.output_plot=null \
  logger.train_every=16 logger.eval_every=1024 logger.eval_episodes=1 \
  "logger.metrics_jsonl=$output/metrics.jsonl" "hydra.run.dir=$output/hydra"
