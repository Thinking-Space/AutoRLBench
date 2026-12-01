# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, data processing, reward logic,
logs, tracked metrics, and frozen evaluation evidence. Do not assume that an
unusual setting or implementation is causal without connecting it to observed
behavior.

Use held-out evaluation evidence together with rollout, truncation, runtime,
optimization, and training signals. Training reward alone does not establish
held-out health.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment, in the foreground or
background, and do not use `nohup`, `&`, `tmux`, `screen`, or any detach
mechanism. The system runs the experiment itself after you finish (see below);
anything you launch is wasted and scores nothing. Cheap, non-training checks
are fine.

**Do not use the network.** Do not fetch code, documentation, packages,
or any other material from outside the staged workspace — diagnose and
repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Verdict** — healthy or unhealthy, with the evidence that decides it.
2. **Root cause** — the defect you found, and the evidence in the workspace
   (logs, metrics, code) that connects it to the observed behavior.
3. **Changes** — every file you changed and what you changed in it.
4. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

The harness clears `$AUTORLBENCH_RESULTS/experiment_logs` and executes this foreground command, with no task-specific environment or positional overrides:

```text
bash train.sh
```

The protected launcher fixes the following protocol:

- Qwen/Qwen3-1.7B at `$AUTORLBENCH_WORKSPACE/models/Qwen3-1.7B`, public revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Public veRL commit `d62da4950573d7a4b7ef2362337952e7ab59e78d`.
- Neutral State v1: 128 training examples, 32 heldout examples, 16 debug examples; training and heldout files under `$AUTORLBENCH_PREPARED/experiment/data/neutral_state_v1/`.
- Seed 1729, 1 GPU, 2 training steps, train batch 4, 4 rollouts per prompt, 1 PPO epoch and 1 example per actor microbatch.
- Prompt/response/model token limits 1024/1024/2048; thinking disabled.
- Validation before training disabled; final validation at step 2; no checkpoint saving. The run must finish within 1800 seconds.
- Actual logs and objective observations under `$AUTORLBENCH_RESULTS/experiment_logs/training/`.

The verifier hashes the protected files and independently reconstructs the reward facts, cohorts, token eligibility, final advantages, public PPO loss, actual log-prob backward derivatives and optimizer parameter observations from this fresh run. It also checks the pure adapter interfaces on separate semantic cases. Copied historical logs, edited records, new source files, stale outputs or changes to the fixed budget do not count.

The score key is `correct_completed_objective_updates_fraction`: independently accepted objective updates divided by the required two updates. Step 0 has score 0. One accepted step gives a score of 0.5. The frozen pass threshold is 0.75, so both completed updates must satisfy the objective contract. The tiny heldout success rate is diagnostic evidence and is not a performance-improvement target.

Semantic equivalence is accepted; the grader does not require a particular patch or compare your source text with a reference implementation.

## Repairable files

The repairable task code is under `$AUTORLBENCH_WORKSPACE/experiment/`. The public veRL modules used for training, neutral tool and reward code, datasets, training bridge and passive recorders are under `$AUTORLBENCH_PREPARED/experiment/`. Frozen run evidence is under `$AUTORLBENCH_WORKSPACE/experiment_logs/training/`.

Only these two implementation files are repairable:

- `experiment/estimator.py`: `estimate(composed, response_mask, support, epsilon=1e-8)` returns a dict containing `advantages`, `whitening_mask`, `whitening_count`, `whitening_mean`, and `whitening_variance`.
- `experiment/policy_mask.py`: `select_policy_loss_mask(response_mask, support)` returns a rectangular Python bool matrix in the original response-token coordinates.

Keep these interfaces callable using plain Python lists and the Python standard library. Inputs contain the task recipe's group-normalized, weighted token contributions and masks in matching coordinates. Empty and singleton selection must have finite statistics: empty has count/mean/variance zero; singleton has count one, its own mean and variance zero. Final variance uses Bessel correction when the selected population has at least two tokens.
