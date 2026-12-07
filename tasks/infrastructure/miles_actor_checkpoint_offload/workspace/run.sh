#!/usr/bin/env bash
# Standard PPO: convert pinned public HF weights and save actor/critic checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
phase=checkpoint
: "${AUTORLBENCH_PREPARED:=/autorlbench/prepared}"
: "${RESULT_DIR:=${AUTORLBENCH_RESULTS:-/results}/experiment_logs}"
A="$AUTORLBENCH_PREPARED/assets"
DIST="$AUTORLBENCH_PREPARED/converted/Qwen3-4B_torch_dist"
if [[ ! -s "$DIST/latest_checkpointed_iteration.txt" ]]; then DIST="$RESULT_DIR/converted/Qwen3-4B_torch_dist"; fi
export RESULT_DIR
export MILES_SOURCE_DIR="$PWD/framework/miles"
export PYTHONPATH="$PWD:$MILES_SOURCE_DIR:$PWD/framework/Megatron-LM:$AUTORLBENCH_PREPARED/offline_deps/python:$AUTORLBENCH_PREPARED/framework/sglang/python:/sgl-workspace/sglang/python:${PYTHONPATH:-}"
export MILES_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0
export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
read -r -a MODEL <<< "$(python3 -c 'import runpy; print(runpy.run_path(__import__("os").environ["MILES_SOURCE_DIR"]+"/scripts/models/qwen3-4B.py")["model_args"]())')"
restore=(--load "$DIST" --critic-load "$DIST" --start-rollout-id 0 --finetune --no-load-optim --no-load-rng --num-rollout 3 --save "$RESULT_DIR/checkpoints" --critic-save "$RESULT_DIR/checkpoints_critic")
cmd=(python3 -u "$MILES_SOURCE_DIR/train.py" "${MODEL[@]}" "${restore[@]}"
  --hf-checkpoint "$A/Qwen3-4B" --ref-load "$DIST" --megatron-to-hf-mode raw --seq-length 4096 --bf16
  --save-interval 1 --prompt-data "$A/math/dapo-math-17k.jsonl" --input-key prompt --label-key label --apply-chat-template --rollout-shuffle --rm-type deepscaler
  --rollout-batch-size 8 --n-samples-per-prompt 4 --global-batch-size 32 --num-steps-per-rollout 1
  --rollout-max-response-len 2048 --rollout-max-context-len 4096 --rollout-temperature 0.8
  --skip-eval-before-train --eval-prompt-data aime24 "$A/math/aime-2024.jsonl" --eval-interval 3 --eval-max-response-len 1024 --eval-temperature 0.6 --n-samples-per-eval-prompt 1
  --advantage-estimator ppo --critic-lr 1e-5 --num-critic-only-steps 1 --normalize-advantages --eps-clip 0.2 --gamma 1 --lambd 0.95
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1
  --seed 42 --rollout-seed 42 --actor-num-nodes 1 --actor-num-gpus-per-node 4 --colocate
  --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --context-parallel-size 2 --sequence-parallel
  --qkv-format thd --use-dynamic-batch-size --max-tokens-per-gpu 4096 --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --attention-backend flash --no-gradient-accumulation-fusion --attention-dropout 0 --hidden-dropout 0
  --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.7 --sglang-max-running-requests 64
  --use-wandb --wandb-mode offline --wandb-project autorlbench --wandb-group actor_checkpoint_integrity --wandb-dir "$RESULT_DIR/wandb"
  --save-debug-rollout-data "$RESULT_DIR/rollouts/{rollout_id}.pt")

test -f "$AUTORLBENCH_PREPARED/.cpu-prepare-complete"
mkdir -p "$RESULT_DIR"
if [[ ! -s "$DIST/latest_checkpointed_iteration.txt" ]]; then
  mkdir -p "$(dirname "$DIST")"
  test ! -e "$DIST" || { echo "Incomplete conversion: $DIST"; exit 1; }
  CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29365 CUDA_DEVICE_MAX_CONNECTIONS=1 \
    python3 -u "$MILES_SOURCE_DIR/tools/convert_hf_to_torch_dist.py" "${MODEL[@]}" \
      --hf-checkpoint "$A/Qwen3-4B" --megatron-to-hf-mode raw --bf16 --seq-length 4096 \
      --attention-backend flash --no-gradient-accumulation-fusion --save "$DIST" 2>&1 | tee "$RESULT_DIR/convert_model.log"
  test "$(cat "$DIST/latest_checkpointed_iteration.txt")" = release
fi
test "$(cat "$DIST/latest_checkpointed_iteration.txt")" = release
test ! -e "$RESULT_DIR/train.log"
python3 -c 'import torch; assert torch.cuda.device_count()==4'
mkdir -p "$RESULT_DIR"
printf '%q ' "${cmd[@]}" >"$RESULT_DIR/command.txt"
python3 -c 'from miles.utils.arguments import parse_args; a=parse_args(); print("Native arguments validated:",a.num_rollout,a.global_batch_size,a.offload_train,a.disable_param_buffers_cpu_backup); assert a.offload_train and a.disable_param_buffers_cpu_backup and a.use_critic' "${cmd[@]:3}" >"$RESULT_DIR/argument_check.log" 2>&1 || { cat "$RESULT_DIR/argument_check.log"; exit 1; }
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT
ray start --head --node-ip-address=127.0.0.1 --num-gpus=4 --object-store-memory=17179869184 --disable-usage-stats >"$RESULT_DIR/ray_start.log" 2>&1
export RAY_ADDRESS=auto
"${cmd[@]}" 2>&1 | tee "$RESULT_DIR/train.log"
python3 -u audit_checkpoint.py "$DIST/release" "$RESULT_DIR"
