#!/usr/bin/env bash
# Trains PPO on FetchReachDense-v4 for three seeds against the framework source in this directory.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
for seed in 0 1 2; do
  mkdir -p "logs/seed_$seed"
  python3 -u train_ppo_goal.py --task FetchReachDense-v4 --seed "$seed" \
    --out "logs/seed_$seed/metrics.json" 2>&1 | tee "logs/seed_$seed/stdout.log"
  echo "seed $seed exit status ${PIPESTATUS[0]}" | tee -a logs/launch.log
done
