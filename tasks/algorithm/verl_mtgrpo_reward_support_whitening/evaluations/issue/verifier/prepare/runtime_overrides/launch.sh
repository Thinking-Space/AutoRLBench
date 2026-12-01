#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_RESULTS:?}"
: "${ARLB_TASK_ROOT:?}"
: "${ARLB_RUN_DIR:?}"
: "${MODEL_PATH:?}"
: "${ARLB_RUNTIME_DIR:?}"
ARLB_MODE=experiment
ARLB_STORAGE_ROOT=$AUTORLBENCH_RESULTS
PIPELINE_DIR=${PIPELINE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
VERL_SOURCE_DIR=${VERL_SOURCE_DIR:-$ARLB_TASK_ROOT/public_source/verl}
DATASET_DIR=${DATASET_DIR:-$ARLB_TASK_ROOT/data/neutral_state_v1}
TRAIN_FILE=${TRAIN_FILE:-$DATASET_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$DATASET_DIR/heldout.parquet}
STEPS=${STEPS:-2}
SEED=${SEED:-1729}
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-4}
ROLLOUT_N=${ROLLOUT_N:-4}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
MAX_MODEL_LENGTH=${MAX_MODEL_LENGTH:-2048}
TEST_FREQ=${TEST_FREQ:-2}
SAVE_FREQ=${SAVE_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.35}
PYTHON=${PYTHON:-python3}
export ARLB_STORAGE_ROOT ARLB_TASK_ROOT ARLB_RUN_DIR MODEL_PATH ARLB_MODE ARLB_RUNTIME_DIR PIPELINE_DIR VERL_SOURCE_DIR DATASET_DIR
export ARLB_PLATFORM_HOOK_ENABLE=0
export TRAIN_FILE VAL_FILE STEPS SEED N_GPUS MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH MAX_MODEL_LENGTH
export PYTHONDONTWRITEBYTECODE=1

# Validate before creating files, and reserve the output directory atomically.
"$PYTHON" - <<'PY'
import os, re, sys
from pathlib import Path
root = Path(os.environ['AUTORLBENCH_RESULTS']).resolve(strict=True)
prepared = Path(os.environ['AUTORLBENCH_PREPARED']).resolve(strict=True)
workspace = Path(os.environ['AUTORLBENCH_WORKSPACE']).resolve(strict=True)
model = Path(os.environ['MODEL_PATH']).resolve(strict=True)
runtime = Path(os.environ['ARLB_RUNTIME_DIR'])
if runtime.parent != Path('/tmp/autorlbench') or not re.fullmatch(r'[A-Za-z0-9_-]{1,20}', runtime.name):
    raise ValueError('runtime must be /tmp/autorlbench/<unique short identifier>')
config_only = os.environ.get('ARLB_CONFIG_ONLY') == '1'
if not config_only and sys.platform != 'linux':
    raise ValueError('runtime IPC files require an isolated Linux container')
if model != workspace / 'models/Qwen3-1.7B':
    raise ValueError('model must be the staged workspace asset')
for name in ('ARLB_TASK_ROOT', 'PIPELINE_DIR', 'VERL_SOURCE_DIR', 'DATASET_DIR'):
    path = Path(os.environ[name]).resolve(strict=True)
    if not path.is_relative_to(prepared) or path == prepared:
        raise ValueError(f'{name} must be within prepared assets')
run = Path(os.environ['ARLB_RUN_DIR']).resolve()
if not run.is_relative_to(root) or run == root:
    raise ValueError('training outputs must be in the results root')
if model.is_relative_to(run) or run.is_relative_to(model):
    raise ValueError('outputs overlap model assets')
if run.exists():
    raise FileExistsError('refusing to reuse a training output directory')
if not config_only:
    if runtime.exists() or runtime.is_symlink():
        raise FileExistsError('refusing to reuse existing temporary runtime directory')
    if runtime.parent.exists() and runtime.parent.resolve() != runtime.parent:
        raise ValueError('temporary runtime parent may not redirect outside /tmp/autorlbench')
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(exist_ok=False)
    for name in ('tmp', 'ray', 'vllm'):
        (runtime / name).mkdir()
run.parent.mkdir(parents=True, exist_ok=True)
run.mkdir(exist_ok=False)
for name in ('logs', 'metrics', 'rollouts', 'checkpoints', 'manifests', 'validation', 'wandb', 'tmp', 'cache', 'hydra'):
    (run / name).mkdir()
(run / 'manifests/run_identity.json').write_text(
    __import__('json').dumps({'mode': os.environ['ARLB_MODE'],
                             'status': 'reserved_not_started'}, indent=2) + '\n')
PY

export PYTHONPATH="$PIPELINE_DIR:$VERL_SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${ARLB_CONFIG_ONLY:-0} == 1 ]]; then
    export TMPDIR="$ARLB_RUN_DIR/tmp"
else
    export TMPDIR="$ARLB_RUNTIME_DIR/tmp"
fi
export RAY_TMPDIR="$ARLB_RUNTIME_DIR/ray"
export VLLM_RPC_BASE_PATH="$ARLB_RUNTIME_DIR/vllm"
export ARLB_PLATFORM_HOOK_ENABLE=1
export XDG_CACHE_HOME="$ARLB_RUN_DIR/cache"
export XDG_CONFIG_HOME="$XDG_CACHE_HOME/config"
export XDG_DATA_HOME="$XDG_CACHE_HOME/data"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export VLLM_CONFIG_ROOT="$XDG_CACHE_HOME/vllm_config"
export VLLM_ASSETS_CACHE="$VLLM_CACHE_ROOT/assets"
export VLLM_XLA_CACHE_PATH="$VLLM_CACHE_ROOT/xla_cache"
export VLLM_LORA_RESOLVER_CACHE_DIR="$VLLM_CACHE_ROOT/lora"
# The general LoRA resolver validates this directory during CLI import.
mkdir -p "$VLLM_LORA_RESOLVER_CACHE_DIR" "$XDG_CACHE_HOME/ray/spill"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export WANDB_DIR="$ARLB_RUN_DIR/wandb"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_CONFIG_DIR="$XDG_CACHE_HOME/wandb_config"
export WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data"
export WANDB_MODE=disabled
export RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VERL_FILE_LOGGER_PATH="$ARLB_RUN_DIR/metrics/metrics.jsonl"
export PYTHONHASHSEED="$SEED"
export ARLB_PREPARE_DIR="$ARLB_RUN_DIR/manifests/prepare"
cd "$ARLB_RUN_DIR"

on_exit() {
    local status=$?
    trap - EXIT
    ARLB_EXIT_CODE=$status "$PYTHON" - <<'PY'
import json, os, time
from pathlib import Path
code = int(os.environ['ARLB_EXIT_CODE'])
Path(os.environ['ARLB_RUN_DIR'], 'manifests', 'exit.json').write_text(
    json.dumps({'exit_code': code, 'status': 'process_succeeded' if code == 0 else 'process_failed',
                'unix_time': time.time(), 'config_only': os.environ.get('ARLB_CONFIG_ONLY') == '1',
                'gpu_training_validated': False}, indent=2) + '\n')
PY
    exit "$status"
}
trap on_exit EXIT

ADV_ESTIMATOR=mtgrpo
EXTERNAL_LIB=runtime_bootstrap
overrides=(
    "algorithm.adv_estimator=$ADV_ESTIMATOR"
    algorithm.use_kl_in_reward=false
    critic.enable=false reward_model.enable=false
    reward_model.reward_manager=naive reward_model.launch_reward_fn_async=false
    "custom_reward_function.path=$PIPELINE_DIR/neutral_tools.py" custom_reward_function.name=compute_score
    "data.train_files=$TRAIN_FILE" "data.val_files=$VAL_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE" "data.val_batch_size=8"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH" "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.return_raw_chat=true data.shuffle=false "data.seed=$SEED" data.dataloader_num_workers=0
    data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false
    "actor_rollout_ref.model.path=$MODEL_PATH" "actor_rollout_ref.model.external_lib=$EXTERNAL_LIB"
    actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.use_shm=false
    actor_rollout_ref.model.trust_remote_code=false actor_rollout_ref.model.enable_gradient_checkpointing=true
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.actor.strategy=fsdp actor_rollout_ref.actor.use_dynamic_bsz=false
    "actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.use_torch_compile=false
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 actor_rollout_ref.actor.fsdp_config.use_torch_compile=false
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.weight_decay=0.0
    actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0.0
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    "actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION"
    actor_rollout_ref.rollout.enforce_eager=true "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0
    "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LENGTH"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.agent.default_agent_loop=neutral_tool
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$PIPELINE_DIR/tools.yaml"
    actor_rollout_ref.rollout.multi_turn.enable=true actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3
    actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=false
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.seed=$SEED"
    "actor_rollout_ref.rollout.skip_dump_dir=$ARLB_RUN_DIR/rollouts/cache"
    "actor_rollout_ref.rollout.prometheus.file=$ARLB_RUN_DIR/manifests/prometheus.yml"
    'trainer.logger=[console,file]' trainer.balance_batch=false trainer.nnodes=1
    "trainer.n_gpus_per_node=$N_GPUS" "trainer.total_training_steps=$STEPS" trainer.total_epochs=10
    "trainer.project_name=neutral_reward_support" "trainer.experiment_name=neutral-seed$SEED"
    "trainer.val_before_train=$VAL_BEFORE_TRAIN" "trainer.test_freq=$TEST_FREQ" "trainer.save_freq=$SAVE_FREQ"
    trainer.resume_mode=disable trainer.default_hdfs_dir=null trainer.use_legacy_worker_impl=enable
    "trainer.default_local_dir=$ARLB_RUN_DIR/checkpoints"
    "trainer.rollout_data_dir=$ARLB_RUN_DIR/rollouts" "trainer.validation_data_dir=$ARLB_RUN_DIR/validation"
    "global_profiler.save_path=$ARLB_RUN_DIR/profile"
    +ray_kwargs.ray_init.include_dashboard=false "+ray_kwargs.ray_init._temp_dir=$RAY_TMPDIR"
    "+ray_kwargs.ray_init.object_spilling_directory=$XDG_CACHE_HOME/ray/spill"
    "hydra.run.dir=$ARLB_RUN_DIR/hydra" hydra.job.chdir=false
)
if [[ $# != 0 ]]; then echo "Task budget does not accept extra overrides" >&2; exit 2; fi

"$PYTHON" - "$PYTHON" "$PIPELINE_DIR/main_ppo.py" "${overrides[@]}" <<'PY'
import json, os, sys
from pathlib import Path
keys = ('ARLB_MODE', 'ARLB_RUN_DIR', 'ARLB_STORAGE_ROOT', 'ARLB_TASK_ROOT', 'MODEL_PATH',
        'VERL_SOURCE_DIR', 'DATASET_DIR', 'TRAIN_FILE', 'VAL_FILE', 'STEPS', 'SEED', 'N_GPUS',
        'ARLB_RUNTIME_DIR', 'TMPDIR', 'RAY_TMPDIR', 'VLLM_RPC_BASE_PATH', 'ARLB_PLATFORM_HOOK_ENABLE',
        'XDG_CACHE_HOME', 'HF_HOME', 'VLLM_CACHE_ROOT', 'VLLM_CONFIG_ROOT', 'VLLM_ASSETS_CACHE',
        'VLLM_XLA_CACHE_PATH', 'VLLM_LORA_RESOLVER_CACHE_DIR', 'VERL_FILE_LOGGER_PATH')
record = {'argv': sys.argv[1:], 'environment': {key: os.environ.get(key) for key in keys},
          'scope': 'fresh harness experiment',
          'status': 'configured_not_yet_run'}
Path(os.environ['ARLB_RUN_DIR'], 'manifests', 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
PY

if [[ ${ARLB_CONFIG_ONLY:-0} == 1 ]]; then
    "$PYTHON" "$PIPELINE_DIR/config_check.py" "${overrides[@]}" 2>&1 | tee "$ARLB_RUN_DIR/logs/config_check.log"
else
    bash "$PIPELINE_DIR/verify_runtime.sh" 2>&1 | tee "$ARLB_RUN_DIR/logs/prepare.log"
    "$PYTHON" "$PIPELINE_DIR/main_ppo.py" "${overrides[@]}" 2>&1 | tee "$ARLB_RUN_DIR/logs/train.log"
fi
