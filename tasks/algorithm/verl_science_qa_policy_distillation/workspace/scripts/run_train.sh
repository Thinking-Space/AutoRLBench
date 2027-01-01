#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

export PYTHONPATH="$ROOT_DIR/verl:$ROOT_DIR/reward:${PYTHONPATH:-}"
export MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/models/Qwen3-4B}"
export JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-$ROOT_DIR/models/Qwen3-8B}"
export TRAIN_PARQUET="${TRAIN_PARQUET:-$ROOT_DIR/data/train_science.parquet}"
export VAL_PARQUET="${VAL_PARQUET:-$ROOT_DIR/data/val_science_heldout.parquet}"
export CONTEXT_PROFILE="${CONTEXT_PROFILE:-$ROOT_DIR/distill/science_rubric_v1.yaml}"

export LOG_DIR="${LOG_DIR:-${AUTORLBENCH_RESULTS:-$ROOT_DIR}/experiment_logs}"
mkdir -p "$LOG_DIR" "$LOG_DIR/val_generations" "$LOG_DIR/rollouts"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$LOG_DIR"
export VERL_FILE_LOGGER_PATH="$LOG_DIR/events.jsonl"
export TOTAL_STEPS="${TOTAL_STEPS:-30}"
export TEST_FREQ="${TEST_FREQ:-10}"

PIDS=()
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[run_train] Launching local vLLM Qwen3-8B validation judge on GPU 3..."
CUDA_VISIBLE_DEVICES="3" python3 -m vllm.entrypoints.openai.api_server \
    --model "$JUDGE_MODEL_PATH" \
    --served-model-name "qwen3-8b-judge" \
    --host 127.0.0.1 \
    --port 18001 \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --no-enable-log-requests --disable-uvicorn-access-log \
    > "$LOG_DIR/vllm_judge_0.log" 2>&1 &
PIDS+=("$!")

python3 "$ROOT_DIR/scripts/judge_lb.py" \
    --host 127.0.0.1 \
    --port 18000 \
    --backends "127.0.0.1:18001" \
    > "$LOG_DIR/judge_lb.log" 2>&1 &
PIDS+=("$!")

echo "[run_train] Waiting for validation judge server to become ready..."
for attempt in $(seq 1 180); do
    for pid in "${PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[run_train] ERROR: background judge server pid $pid exited early" >&2
            tail -n 60 "$LOG_DIR"/vllm_judge_0.log "$LOG_DIR"/judge_lb.log >&2 || true
            exit 1
        fi
    done
    if curl -fsS --noproxy "*" "http://127.0.0.1:18001/health" >/dev/null 2>&1 && \
       curl -fsS --noproxy "*" "http://127.0.0.1:18000/health" >/dev/null 2>&1; then
        echo "[run_train] Validation judge ready!"
        break
    fi
    if [ "$attempt" -eq 180 ]; then
        echo "[run_train] ERROR: local vLLM judge failed to start within timeout" >&2
        tail -n 50 "$LOG_DIR"/vllm_judge_0.log >&2 || true
        exit 1
    fi
    sleep 2
done

export RUBRIC_JUDGE_BASE_URL="http://127.0.0.1:18000/v1"
export RUBRIC_JUDGE_API_KEY="local"
export RUBRIC_JUDGE_MODEL="qwen3-8b-judge"
export RUBRIC_JUDGE_QPM="10000"
export RUBRIC_JUDGE_TPM="50000000"
export RUBRIC_JUDGE_MAX_CONCURRENCY="64"

export CUDA_VISIBLE_DEVICES="0,1,2"
mapfile -t OVERRIDES < <(python3 -c "import yaml; [print(x) for x in yaml.safe_load(open(\"configs/opsd.yaml\"))]")

python3 -m verl.trainer.main_ppo \
    "${OVERRIDES[@]}" \
    trainer.total_training_steps="$TOTAL_STEPS" \
    trainer.test_freq="$TEST_FREQ" \
    "$@" 2>&1 | tee "$LOG_DIR/train.log"

python3 - "$LOG_DIR/rollouts" "$TOTAL_STEPS" "1,10,20,30" <<'PYTRIM'
import os, sys
rdir, total_s, keep_csv = sys.argv[1], int(sys.argv[2]), sys.argv[3]
keep = {int(x) for x in keep_csv.split(",") if x.strip()} | {1, total_s}
if os.path.isdir(rdir):
    for fn in os.listdir(rdir):
        if fn.endswith(".jsonl") and fn[:-6].isdigit() and int(fn[:-6]) not in keep:
            os.remove(os.path.join(rdir, fn))
PYTRIM
