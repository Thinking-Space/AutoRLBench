#!/usr/bin/env bash
# SC fix-arm launcher for verl_quantized_rollout_drift_collapse.
#
# Keeps the fp8-W quantized-rollout configuration of the defective run (the
# throughput decision under test) and swaps the policy objective to score
# centering (Marek & Ryabinin, arXiv:2609.20807).
#
# Usage:
#   ARM=sc_fp8_s1 MODE=sc SEED=1 STEPS=300 bash run_sc_arm.sh      # main arm
#   ARM=sc_bf16_s1 MODE=sc QUANT= SEED=1 STEPS=30 bash run_sc_arm.sh  # no-op sanity
# Modes:
#   sc    - score-centering loss (policy_loss.loss_mode=score_centering)
#   plain - no objective change (control-class arm)
# The rollout precision comes from run_grpo.sh's QUANT env (fp8 = the defective
# configuration, empty = bf16 control class); it is deliberately NOT overridden
# here, so an arm is defined by (QUANT, MODE).
set -euo pipefail
cd "$(dirname "$0")"
# PYTORCH_CUDA_ALLOC_CONF passes through if the caller sets it; do NOT default
# it to expandable_segments here -- vLLM 0.11's multiproc executor asserts
# against it and the colocated engine workers inherit the environment

ARM=${ARM:?ARM required, e.g. sc_fp8_s1}
SEED=${SEED:-1}
STEPS=${STEPS:-300}
SC_TOPK=${SC_TOPK:-32}
MODE=${MODE:-sc}

OUT=${OUT:-/root/sc-arms/$ARM}
mkdir -p "$OUT"
export OUT LOG_DIR="$OUT" EXP="$ARM"

# Between back-to-back arms: tear down any leftover ray and wait for the GPU to
# drain (the colocated engine holds memory past process exit).
ray stop --force >/dev/null 2>&1 || true
for _ in $(seq 1 60); do
  # awk consumes all lines: `head -1` exits early and SIGPIPEs nvidia-smi on
  # multi-GPU boxes, and set -e + pipefail then kill this script silently
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==1{v=$1} END{print v}')
  if [ "$used" -lt 2000 ]; then
    break
  fi
  sleep 5
done

EXTRA=()
if [ "$MODE" = "sc" ]; then
  EXTRA+=(
    actor_rollout_ref.actor.policy_loss.loss_mode=score_centering
    actor_rollout_ref.rollout.score_centering_topk="$SC_TOPK"
  )
elif [ "$MODE" != "plain" ]; then
  echo "unknown MODE=$MODE" >&2
  exit 2
fi

# optional per-arm override of the engine pool (canonical stays 0.35): a
# healthier SC-trained policy generates longer responses, which can push the
# colocated engine past its pool; trim it instead of the actor packing to keep
# arms comparable
if [ -n "${VLLM_MEM_UTIL:-}" ]; then
  EXTRA+=(actor_rollout_ref.rollout.gpu_memory_utilization="$VLLM_MEM_UTIL")
fi

# optional per-arm override of the pack widths (canonical stays run_grpo.sh's
# RESP+512): the head gather adds a full-vocab logsumexp to the actor forward,
# which can OOM in the post-sync memory valley if responses grow; widening or
# narrowing the pack is math-preserving (dynamic batching)
if [ -n "${LOGPROB_MAX:-}" ]; then
  EXTRA+=(actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$LOGPROB_MAX")
fi
if [ -n "${PPO_MAX:-}" ]; then
  EXTRA+=(actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX")
fi

echo "[$ARM] MODE=$MODE quant=${QUANT-fp8} seed=$SEED steps=$STEPS sc_topk=$SC_TOPK out=$OUT"
SEED="$SEED" STEPS="$STEPS" bash run_grpo.sh "${EXTRA[@]}"
