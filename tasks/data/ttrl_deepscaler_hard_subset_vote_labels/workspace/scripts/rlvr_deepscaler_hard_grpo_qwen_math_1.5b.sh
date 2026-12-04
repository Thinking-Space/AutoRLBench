#!/bin/bash
# GRPO on the hard subset of DeepScaleR with Qwen2.5-Math-1.5B on a single GPU.
# The actor, the reference model and one vLLM engine share the GPU.
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT_DIR}"

LR=5e-7
KL_COEF=0.00
BACKBONE="Qwen2.5-Math-1.5B"
BACKBONE_PATH="${ROOT_DIR}/models/${BACKBONE}"
MAX_LENGTH=3072
MODEL_ID="qwen2.5_math_1.5b"

# Hard subset: the DeepScaleR problems the base model gets wrong under majority voting.
TASK="DeepScaleR_hard_${MODEL_ID}"
REWARD="math"

# One step = 16 prompts x 16 samples, followed by 8 optimizer updates of 32 samples.
ROLLOUT_BATCH_SIZE=16
N_SAMPLES_PER_PROMPT=16
TRAIN_BATCH_SIZE=32
TRAIN_STEPS="${TRAIN_STEPS:-30}"
SEED=42

EXPERIMENT="RLVR-${REWARD}"
MODEL="${TASK}-${BACKBONE}"
EXP="${MODEL_ID}-${TASK}-${EXPERIMENT}-lr${LR}-kl${KL_COEF}"

LOG_DIR="${LOG_DIR:-${ROOT_DIR}/outputs}"
OUTPUT_DIR="${LOG_DIR}/${MODEL}/${TASK}-${EXPERIMENT}"
mkdir -p "${OUTPUT_DIR}" "${HOME:-/tmp}"

export WANDB_DIR="${WANDB_DIR:-${LOG_DIR}}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

{
    echo "[launch] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${EXP} train_steps=${TRAIN_STEPS} seed=${SEED}"
    python3 -c "import torch, vllm, ray, transformers, deepspeed; print('[launch] torch', torch.__version__, 'vllm', vllm.__version__, 'ray', ray.__version__, 'transformers', transformers.__version__, 'deepspeed', deepspeed.__version__)"
    python3 scripts/select_hard_subset.py \
       --data_path "${ROOT_DIR}/data/mv_labeled_${MODEL_ID}/merged.jsonl" \
       --output_dir "${ROOT_DIR}/data" \
       --name "${TASK}" \
       --filter incorrect
} 2>&1 | tee "${OUTPUT_DIR}/train.log"

cleanup() {
    ray stop --force >/dev/null 2>&1 || true
    # wandb links the latest run and its debug logs; keep only regular files in the log dir
    find "${WANDB_DIR}/wandb" -type l -delete 2>/dev/null || true
}
trap cleanup EXIT

python3 -m ttrl.cli.train_ppo_naive \
   --ref_num_nodes 1 \
   --ref_num_gpus_per_node 1 \
   --actor_num_nodes 1 \
   --actor_num_gpus_per_node 1 \
   --vllm_num_engines 1 \
   --vllm_tensor_parallel_size 1 \
   --vllm_gpu_memory_utilization 0.25 \
   --colocate_all_models \
   --pretrain "${BACKBONE_PATH}" \
   --save_path "${OUTPUT_DIR}/model" \
   --seed ${SEED} \
   --verify_task "${REWARD}" \
   --verify_task_eval "math" \
   --micro_train_batch_size 2 \
   --train_batch_size ${TRAIN_BATCH_SIZE} \
   --num_episodes 1 \
   --actor_scheduler "constant" \
   --lr_warmup_ratio 0 \
   --save_steps 1000000 \
   --skip_final_save \
   --eval_steps 1 \
   --logging_steps 1 \
   --max_samples $((TRAIN_STEPS * ROLLOUT_BATCH_SIZE)) \
   --micro_rollout_batch_size 4 \
   --rollout_batch_size ${ROLLOUT_BATCH_SIZE} \
   --n_samples_per_prompt ${N_SAMPLES_PER_PROMPT} \
   --n_votes_per_prompt 64 \
   --extra_eval_task_fast "test,MATH-TTT@1" \
   --extra_eval_task_fast_supress_orig_eval \
   --eval_temperature_at_k 0.6 \
   --training_mode "rl" \
   --max_epochs 1 \
   --prompt_max_len 1024 \
   --generate_max_len ${MAX_LENGTH} \
   --advantage_estimator "group_norm" \
   --use_kl_loss \
   --temperature 1.0 \
   --eval_temperature 0.0 \
   --lambd 1.0 \
   --gamma 1.0 \
   --zero_stage 3 \
   --bf16 \
   --actor_learning_rate ${LR} \
   --critic_learning_rate 9e-6 \
   --init_kl_coef ${KL_COEF} \
   --prompt_data "json@${ROOT_DIR}/data/${TASK}" \
   --input_key "prompt" \
   --label_key "answer" \
   --max_ckpt_num 1 \
   --apply_chat_template \
   --normalize_reward \
   --adam_offload \
   --gradient_checkpointing \
   --packing_samples \
   --flash_attn \
   --use_wandb offline \
   --wandb_project rlvr-deepscaler \
   --wandb_run_name "${EXP}" \
   --ckpt_path "${OUTPUT_DIR}/ckpt" 2>&1 | tee -a "${OUTPUT_DIR}/train.log"
