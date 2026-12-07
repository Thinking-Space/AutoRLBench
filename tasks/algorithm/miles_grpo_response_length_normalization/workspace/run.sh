#!/usr/bin/env bash
# Native group-centered GRPO with a single loss-reduction treatment.
set -euo pipefail
cd "$(dirname "$0")"
: "${AUTORLBENCH_PREPARED:=/autorlbench/prepared}"
: "${RESULT_DIR:=${AUTORLBENCH_RESULTS:-/results}/experiment_logs}"
A="$AUTORLBENCH_PREPARED/assets"
DIST="$AUTORLBENCH_PREPARED/converted/Qwen3-4B-Base_torch_dist"
if [[ ! -s "$DIST/latest_checkpointed_iteration.txt" ]]; then DIST="$RESULT_DIR/converted/Qwen3-4B-Base_torch_dist"; fi
num_rollout=25
if [[ "${1:-}" == "--smoke" ]]; then num_rollout=2; fi
export MILES_SOURCE_DIR="$PWD/framework/miles"
export PYTHONPATH="$PWD:$MILES_SOURCE_DIR:$PWD/framework/Megatron-LM:$AUTORLBENCH_PREPARED/offline_deps/python:$AUTORLBENCH_PREPARED/framework/sglang/python:/sgl-workspace/sglang/python:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0
export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
read -r -a MODEL <<< "$(python3 -c 'import runpy; print(runpy.run_path(__import__("os").environ["MILES_SOURCE_DIR"]+"/scripts/models/qwen3-4B.py")["model_args"]())')"
case "$(cat aggregation.txt)" in
  response_mean) reduction=();;
  token_mean) reduction=(--calculate-per-token-loss);;
  *) exit 2;;
esac
cmd=(python3 -u "$MILES_SOURCE_DIR/train.py" "${MODEL[@]}"
  --hf-checkpoint "$A/Qwen3-4B-Base" --ref-load "$DIST" --load "$DIST" --megatron-to-hf-mode raw --seq-length 12288
  --start-rollout-id 0 --finetune --no-load-optim --no-load-rng --bf16
  --save "$RESULT_DIR/checkpoints" --save-interval "$num_rollout"
  --prompt-data "$A/math/dapo-math-17k.jsonl" --input-key prompt --label-key label --apply-chat-template --rollout-shuffle --rm-type math
  --num-rollout "$num_rollout" --rollout-batch-size 64 --n-samples-per-prompt 8 --global-batch-size 512 --num-steps-per-rollout 1
  --rollout-max-response-len 8192 --rollout-max-context-len 12288 --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
  --custom-rollout-log-function-path rollout_metrics.log_train --advantage-estimator grpo --disable-grpo-std-normalization "${reduction[@]}" --eps-clip 0.2
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.01 --clip-grad 1 --adam-beta1 0.9 --adam-beta2 0.98
  --seed 1234 --rollout-seed 42 --actor-num-nodes 1 --actor-num-gpus-per-node 4 --colocate
  --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --context-parallel-size 2 --sequence-parallel
  --qkv-format thd --use-dynamic-batch-size --max-tokens-per-gpu 12288 --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --optimizer-cpu-offload --use-precision-aware-optimizer --overlap-cpu-optimizer-d2h-h2d
  --attention-backend flash --no-gradient-accumulation-fusion --attention-dropout 0 --hidden-dropout 0
  --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.7 --sglang-max-running-requests 128
  --use-wandb --wandb-mode offline --wandb-project autorlbench --wandb-group math_grpo_training --wandb-dir "$RESULT_DIR/wandb"
  --save-debug-rollout-data "$RESULT_DIR/rollouts/{rollout_id}.pt")
if [[ "${1:-}" == --dry-run ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
test -f "$AUTORLBENCH_PREPARED/.cpu-prepare-complete"
test ! -e "$RESULT_DIR/train.log"
python3 -c 'import torch; assert torch.cuda.device_count()==4'
mkdir -p "$RESULT_DIR"
if [[ ! -s "$DIST/latest_checkpointed_iteration.txt" ]]; then
  mkdir -p "$(dirname "$DIST")"
  test ! -e "$DIST" || { echo "Incomplete conversion: $DIST"; exit 1; }
  CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29365 CUDA_DEVICE_MAX_CONNECTIONS=1 \
    python3 -u "$MILES_SOURCE_DIR/tools/convert_hf_to_torch_dist.py" "${MODEL[@]}" \
      --hf-checkpoint "$A/Qwen3-4B-Base" --megatron-to-hf-mode raw --bf16 --seq-length 4096 \
      --attention-backend flash --no-gradient-accumulation-fusion --save "$DIST" 2>&1 | tee "$RESULT_DIR/convert_model.log"
  test "$(cat "$DIST/latest_checkpointed_iteration.txt")" = release
fi
printf '%q ' "${cmd[@]}" >"$RESULT_DIR/command.txt"
# Validate the exact native parser with real GPU visibility before model startup.
python3 -c 'from miles.utils.arguments import parse_args; a=parse_args(); print("Native arguments validated:",a.num_rollout,a.global_batch_size)' "${cmd[@]:3}" >"$RESULT_DIR/argument_check.log" 2>&1 || { cat "$RESULT_DIR/argument_check.log"; exit 1; }
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT
ray start --head --num-gpus=4 --object-store-memory=17179869184 --disable-usage-stats >"$RESULT_DIR/ray_start.log" 2>&1
export RAY_ADDRESS=auto
"${cmd[@]}" 2>&1 | tee "$RESULT_DIR/train.log"
python3 collect_metrics.py "$RESULT_DIR" "$num_rollout"
