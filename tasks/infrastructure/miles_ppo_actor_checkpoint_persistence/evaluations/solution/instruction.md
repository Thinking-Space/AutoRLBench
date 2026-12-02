# Repair the staged experiment

Inspect the source, frozen logs, metrics and independent evaluation evidence.
Diagnose and repair the experiment in `/workspace`, then write `/workspace/report.md`
describing the root cause, changed files, and expected effect. Do not use the
network or launch training. Cheap non-training checks are allowed. The system
runs the graded experiment after your response.

Preserve the supplied Qwen3-4B model, DAPO-Math-17k data and reward, PPO recipe,
seed 1234, rollout seed 42, three rollouts, critic-only warmup at rollout 0,
TP1/PP2/CP2 layout on four GPUs, optimizer settings, offload behavior, and save
interval 1. Do not edit `run.sh`, `run_ppo.py`, the example launcher, runtime
observation helpers, model conversion or parameter enumeration. Do not disable
the actor, critic, training updates, offloading, or any save/export route.
Production repairs may edit `miles/backends/megatron_utils/actor.py`, `train.py`
and tests. Other production Python files are pinned; do not add production
modules. Equivalent repairs within these boundaries are accepted; no particular
helper is required.

The system clears `experiment_logs` under its results directory and executes:

```bash
/opt/sglang/bin/python3 -B "$AUTORLBENCH_PREPARED/observation/run_experiment.py" --seed 1234 --rollout-seed 42
```

The wrapper uses `run_ppo.py` with the same recipe and adds public read-only model
observations, periodic HF exports and one final independent HF export. It does
not restore or change model parameters. `PPO_OUTPUT_DIR` is set to
`$AUTORLBENCH_RESULTS/experiment_logs`; all evaluated files must be newly produced.

The verifier checks completed actor updates 2–5 and critic updates 0–5, then
independently reads the resulting checkpoints. Both trained actor rollout
snapshots (1 and 2), all critic snapshots, and the final native and two HF export
routes must preserve their corresponding trained model values. A separate
process reloads the final model and compares its forward outputs with the
observed trained reference. Saving initialization, filling tensors with arbitrary
nonzero values, fabricating observations or changing the training budget does
not satisfy the task. Full optimizer/RNG resume and improved math accuracy are
outside this evaluation.
