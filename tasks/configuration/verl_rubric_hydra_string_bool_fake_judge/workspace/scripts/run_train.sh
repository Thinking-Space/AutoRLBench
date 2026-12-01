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
export TRAIN_PARQUET="${TRAIN_PARQUET:-$ROOT_DIR/data/train_protocol.parquet}"
export VAL_HELDOUT_PARQUET="${VAL_HELDOUT_PARQUET:-$ROOT_DIR/data/val_medical_heldout.parquet}"
export VAL_BENCH_PARQUET="${VAL_BENCH_PARQUET:-$ROOT_DIR/data/val_healthbench.parquet}"

export LOG_DIR="${LOG_DIR:-${AUTORLBENCH_RESULTS:-$ROOT_DIR}/experiment_logs}"
mkdir -p "$LOG_DIR" "$LOG_DIR/val_generations" "$LOG_DIR/rollouts"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$LOG_DIR"
export VERL_FILE_LOGGER_PATH="$LOG_DIR/events.jsonl"
export TOTAL_STEPS="${TOTAL_STEPS:-30}"
export TEST_FREQ="${TEST_FREQ:-10}"
export RUBRIC_JUDGE_DRY_RUN_FAKE="false"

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

echo "[run_train] Launching 4 local vLLM Qwen3-8B rubric judge replicas on GPUs 4,5,6,7..."
for idx in 0 1 2 3; do
    gpu=$((4 + idx))
    port=$((18001 + idx))
    CUDA_VISIBLE_DEVICES="$gpu" python3 -m vllm.entrypoints.openai.api_server \
        --model "$JUDGE_MODEL_PATH" \
        --served-model-name "qwen3-8b-judge" \
        --host 127.0.0.1 \
        --port "$port" \
        --tensor-parallel-size 1 \
        --max-model-len 16384 \
        --gpu-memory-utilization 0.85 \
        --no-enable-log-requests --disable-uvicorn-access-log \
        > "$LOG_DIR/vllm_judge_${idx}.log" 2>&1 &
    PIDS+=("$!")
done

python3 "$ROOT_DIR/scripts/judge_lb.py" \
    --host 127.0.0.1 \
    --port 18000 \
    --backends "127.0.0.1:18001,127.0.0.1:18002,127.0.0.1:18003,127.0.0.1:18004" \
    > "$LOG_DIR/judge_lb.log" 2>&1 &
PIDS+=("$!")

echo "[run_train] Waiting for local judge servers to become ready..."
for attempt in $(seq 1 180); do
    for pid in "${PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[run_train] ERROR: background judge server pid $pid exited early" >&2
            tail -n 60 "$LOG_DIR"/vllm_judge_*.log "$LOG_DIR"/judge_lb.log >&2 || true
            exit 1
        fi
    done
    ready=0
    for port in 18001 18002 18003 18004; do
        if curl -fsS --noproxy "*" "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            ready=$((ready + 1))
        fi
    done
    if [ "$ready" -eq 4 ] && curl -fsS --noproxy "*" "http://127.0.0.1:18000/health" >/dev/null 2>&1; then
        echo "[run_train] All 4 judge replicas + load balancer ready!"
        break
    fi
    if [ "$attempt" -eq 180 ]; then
        echo "[run_train] ERROR: local vLLM judge failed to start within timeout" >&2
        tail -n 50 "$LOG_DIR"/vllm_judge_*.log >&2 || true
        exit 1
    fi
    sleep 2
done

export RUBRIC_JUDGE_BASE_URL="http://127.0.0.1:18000/v1"
export RUBRIC_JUDGE_API_KEY="local"
export RUBRIC_JUDGE_MODEL="qwen3-8b-judge"
export RUBRIC_JUDGE_QPM="10000"
export RUBRIC_JUDGE_TPM="50000000"
export RUBRIC_JUDGE_MAX_CONCURRENCY="128"

export CUDA_VISIBLE_DEVICES="0,1,2,3"
mapfile -t OVERRIDES < <(python3 -c "import yaml; [print(x) for x in yaml.safe_load(open(\"configs/train_grpo.yaml\"))]")

python3 -m verl.trainer.main_ppo \
    "${OVERRIDES[@]}" \
    trainer.total_training_steps="$TOTAL_STEPS" \
    trainer.test_freq="$TEST_FREQ" \
    "$@" 2>&1 | tee "$LOG_DIR/train.log"

