# Reproduce the comparison

The default upstream rerun trains the CNN from scratch and evaluates both initialization and final weights on the public SDK. The evaluator requires no hosted AAArena account. Ranks on the frozen competition leaderboard are a separate evaluation scope. SDK-simulator records should not be pooled with official C++ match receipts.

For the full comparison, use the same prepared Python environment, fresh output directories, and the three training seeds in the task card. From the task directory:

```bash
bash environment/prepare.sh
for seed in 7301 7302 7303; do
  for arm in selfplay mixed; do
    TRAIN_SEED=$seed ARM=$arm AUTORLBENCH_RESULTS="$PWD/results/$arm-$seed" bash workspace/run.sh
  done
  bash evaluations/issue/verifier/resources/reviewer_notes/tactical/run.sh \
    "$PWD/workspace" "$seed" "$PWD/results/tactical-$seed"
done
```

The checkpoint at update 32 is the final policy for each run. Both CNN arms start with the same state for a given training seed. The tactical actor starts with a zero residual on the SDK prior, so its initial greedy decisions are identical across initializations. Official paired comparisons reuse each opponent, seat, and game seed for all checkpoints. A counted win or loss requires a complete match with a replay and no failed role.

The public release holds the simulator, SDK, and trainer. Preparation fetches the game archive and verifies its digest. The full-pool champion stays on the hosted competition judge. The experiment requires neither the champion's source nor a credential for the hosted service.

The external evaluation uses ranks 1, 10 and 30, with four base seeds (98301–98304) and both seats. A separate exploratory control samples the middle and lower end of the 191-entry ladder at public even ranks 96 and 172, using the first two base seeds and both seats. These two opponents are reported separately. The service derives match seeds from game, opponent, seat and base seed. A replay receipt records the actual match seed. Results against these opponents are head-to-head records, not full-pool Elo estimates.

To run a checkpoint through the native judge, prepare the submission directory with the exact inference entry point used for the receipts:

```bash
bash evaluations/issue/verifier/resources/reviewer_notes/package_policy.sh \
  "$PWD/workspace" selfplay "$PWD/results/selfplay-7301/experiment_logs/train/final.pt" \
  "$PWD/submission-selfplay-7301"
```

Use `mixed` for the other CNN or `tactical` with `results/tactical-7301/final.pt`. Submit the resulting policy directory with the [AAArena evaluator](https://github.com/THU-CST-SAST/AAArena). The public subset supports local testing. Request the frozen AntWar2 opponent on the hosted evaluator to test against rank 1. Account access and the evaluator's quotas apply only to hosted matches. The machine-readable receipts contain ranks, policy and replay digests, seeds, seats and outcomes.

To verify the paired match matrix locally:

```bash
notes=evaluations/issue/verifier/resources/reviewer_notes
python3 "$notes/summarize.py" "$notes/evidence/official-games.json"
PYTHONPATH=workspace/player python3 "$notes/check_support.py"
```

Each C++ receipt records `game_seed` (the requested base seed), `seed` (the derived match seed), `candidate_roles`, `rounds`, `outcome`, `failed_roles`, and the SHA-256 of the submitted weights and server replay. Action counts for the public rank-10 and rank-30 opponents use the SDK operation numbers. The file label `bundles` denotes tactical residual PPO. Records in `cloud-training` contain all four episode summaries and the optimizer measurements for each of the 32 updates. `sdk-eval` contains the matched public-simulator holdouts. Independent shared-image baseline metrics and stdout are in `workspace/outputs/shared-image`.
