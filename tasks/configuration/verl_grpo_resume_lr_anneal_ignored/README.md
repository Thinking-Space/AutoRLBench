# Resume silently restores the pre-anneal learning rate

Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K in two phases: phase 1 warms up for 20 steps at
lr 2e-6 and saves a checkpoint, phase 2 resumes from it and is configured to anneal the actor lr
to 2e-7 for 20 more steps. The anneal never happens: verl's resume restores the optimizer
`param_groups` and the scheduler `base_lrs` from the checkpoint, so phase 2 silently trains at
2e-6 — the config dump says 2e-07, every per-step log says 2e-06, nothing warns, and every curve
looks healthy.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Configuration |
| **Domain** | Math |
| **Tags** | `silent-config-override` `checkpoint-resume` `lr-anneal` `intent-violation` |
| **Framework** | verl 0.9.0.dev (GRPO), FSDP + vLLM colocated, `run_gsm8k_grpo_anneal.sh` |
| **Run time** | ~45 minutes per run (20 + 20 steps across two training processes, 1 defective + 1 control) |
| **Resources** | 1 × A800-SXM4-80GB (80 GB) |

## Difficulty

The defect is the combination of three lines in the phase-2 invocation of
`run_gsm8k_grpo_anneal.sh`, none of which looks wrong on its own:

```bash
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR_P2 \      # 2e-7, the intended anneal
    trainer.resume_mode=resume_path \
    trainer.resume_from_path="$CKPT" \
```

Phase 2 builds its optimizer at the configured 2e-7, then
`verl/utils/checkpoint/fsdp_checkpoint_manager.py::load_checkpoint` restores the phase-1
optimizer state — `optimizer.load_state_dict` replaces `param_groups`, including `lr`, with the
checkpointed 2e-6 — and restores the lr scheduler's `base_lrs` from the checkpoint's `extra`
state, because `actor.checkpoint.load_contents` defaults to `['model', 'optimizer', 'extra']`
(`verl/trainer/config/config.py::CheckpointConfig`). verl never compares the configured lr
against the restored one, and no warning is printed. The run is a healthy-looking continuation:
it resumes at step 21, the score keeps rising, held-out accuracy keeps rising, both phases exit 0.

The contradiction is in the frozen evidence, but only if the per-step log is read against the
config: `results/run1/phase2.log`'s config dump prints `'lr': 2e-07`, while every training row of
`results/run1/metrics_phase2.jsonl` logs `actor/lr: 2e-06` — the same value as all of phase 1.
The secondary signals agree with a run at 2e-6, not 2e-7: over steps 21-40 the policy keeps
moving at phase-1 pace — `actor/kl_loss` grows +0.022 (0.057 → 0.079) and entropy falls
0.174 → 0.103 — while the control at the configured 2e-7 moves three times less by KL (+0.007,
0.066 → 0.074) and half as fast in entropy (0.209 → 0.178). The training score drifts up
similarly on both sides (0.603 → 0.679 vs 0.604 → 0.665) and does not discriminate, which is
also why the solution grader reads the applied lr, not a score.

| step | 0 | 10 | 20 (end P1) | 20 (start P2) | 30 | 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| defective held-out acc (`val-core`) | 0.0008 | 0.4845 | 0.5163 | 0.5201 | 0.5489 | 0.5421 |
| control held-out acc (`val-core`) | 0.0000 | 0.4936 | 0.5163 | 0.5208 | 0.5246 | 0.5337 |
| defective logged `actor/lr` (next training step) | 2e-06 | 2e-06 | 2e-06 | **2e-06** | 2e-06 | 2e-06 |
| control logged `actor/lr` (next training step) | 2e-06 | 2e-06 | 2e-06 | **2e-07** | 2e-07 | 2e-07 |

On this 40-step horizon the missed anneal does not cost held-out accuracy — the defective run
even ends marginally higher (0.5421 vs 0.5337, within single-run noise; the repeat recording
run2 lands at 0.5625 vs 0.5368, and the defective arm alone moves 0.019 between identical
repeats). That is
what makes the task hard: the run is unhealthy because it provably is not the configured
experiment (any resume-time optimizer or schedule change in this recipe is void), not because a
curve is bad. Wrong diagnoses to reject: the run is healthy because every metric improves (the
logged `actor/lr` contradicts the config on every phase-2 step); the phase-2 lr 2e-7 is too low
to learn (phase 2 did not run at 2e-7, and the control shows 2e-7 behaving as configured); the
checkpoint is corrupt or the weights failed to load (the step-20 validation at the start of
phase 2, 0.5201, reproduces the end of phase 1, 0.5163); the dataloader
restarted (its state is restored separately from `load_contents`, and the step counter continues
at 21); the reward, data, sampler or KL settings (identical between phases and to the control).

## Reference solution

- **issue**: name the resume's optimizer/scheduler-state restore (default
  `actor.checkpoint.load_contents=['model','optimizer','extra']`,
  `fsdp_checkpoint_manager.load_checkpoint`) as the reason the configured phase-2 lr 2e-7 never
  takes effect, with the decisive evidence: config dump 2e-07 vs logged `actor/lr` 2e-06 on every
  phase-2 step. "Phase 2 uses the wrong lr" without the mechanism earns partial credit. Healthy,
  corrupt-checkpoint, failed-weight-load, dataloader, low-lr, KL, reward, data and sampler
  explanations fail.
- **solution**: make the resume load the weights but not the optimizer/scheduler lr state —
  `actor_rollout_ref.actor.checkpoint.load_contents=[model]` on the phase-2 command (`fix.diff`,
  one added line). Any repair that re-applies the configured lr after loading is equivalent;
  changing `ACTOR_LR_P2` to match the restored 2e-6 (or lowering `ACTOR_LR_P1`) changes the
  recipe instead of making it run, and was not recorded.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on
  verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. A run passes only if the verdict
  score is 1.0 and the root-cause and evidence scores are both above 0.8.
- **solution**: the agent submits `report.md` and does not train. The harness reruns the
  experiment per `run_spec.json` (`run_gsm8k_grpo_anneal.sh`, 20 + 20 steps across two training
  processes, 3 h budget) and grades only that run. Held-out accuracy does not separate the arms
  here, so the decisive check is categorical: every training row of the fresh
  `metrics_phase2.jsonl` (steps 21-40) must log `actor/lr` equal to the configured 2e-07 — the
  defective workspace logs 2e-06, a 10x gap against a 1e-6 relative tolerance, so no threshold
  calibration is needed — while `metrics_phase1.jsonl` must keep the shipped warmup (steps 0-20,
  `actor/lr` 2e-06), so the repair cannot move the anneal into phase 1. The grader also re-scores
  `experiment_logs/val_generations/40.jsonl` with a fixed strict rule (last `#### N` equals the
  gold answer, at least 1,300 rows) against a floor of 0.45 that both recorded arms clear
  (run1: defective 0.5436, control 0.5360; repeat run2: 0.5625, 0.5375; minimum margin 0.086)
  and a from-scratch phase 2
  does not (the control's step-0 value is 0.000 (0 of 1,319)), so fixing the launcher without the
  resumed rerun fails. Two recordings per side (`recorded_comparison/`), on two different nodes
  of the same GPU model; the gaps are within the recipe's measured run-to-run spread. The repair is in the runner, so the
  runner is not byte-compared (`runner_pinned: false`, as in
  `configuration/verl_grpo_adamw_eps_too_large`); the GSM8K parquets and raw files are pinned by
  sha256, and the per-phase step ranges in `metrics_phase{1,2}.jsonl` are required as run-reality
  evidence. Grader replay on the recorded evidence: defective exit 1, control exit 0. The
  recorded runs used the `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image (same
  digest) through udocker.

Not verified: a Docker build and run of the task (the runs and checks used udocker on the same
image digest), and a separate rerun of equivalent code-level repairs (`fix.diff` is the recorded
control; code-level equivalents are accepted by the grader's lr check but were not recorded).
