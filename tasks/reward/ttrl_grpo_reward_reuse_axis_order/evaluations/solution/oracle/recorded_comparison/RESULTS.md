# Recorded comparison

Four runs execute `scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh` (30 training steps,
16 prompts x 16 samples, seed 42, one held-out evaluation before every training step) on
1 x A100-SXM4 (40 GB, 40,960 MiB), in the task image, offline. Two are archived here:

- `workspace/outputs/` — the shipped defective run (2 h 22 min).
- `control/` — the same workspace with `fix.diff` applied (2 h 13 min). Frozen with the same rule
  as the shipped run (`control_source_manifest.json`): complete `train.log` and `metrics.jsonl`,
  rollout records of steps 1, 15, 30, evaluation records of steps 0, 15, 29.

Both recorded runs ran **without** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, the
setting `run_spec.json` gives the solution-stage rerun; they peaked at 40,402 MiB (shipped) and
40,440 MiB (control) of 40,960 MiB. Two further full-length runs were made **with** the setting:

- second defective run — `python3 -m autorlbench rerun` on the package as shipped
  (`report.json`: `passed=true`, `timed_out=false`, 8,636 s; peak 30,038 MiB).
- second control run — the control workspace again, same environment as the rerun
  (2 h 16 min; peak 29,958 MiB).

Their logs are not archived in the package; `rescore_by_step.json` and `grader_replay/` hold
what was computed from them.

Two runs per side, same seed. The numbers below are margins and do not estimate variance. The
rollout record of step 1 is byte-identical in all four runs. The step-0 evaluation record is
identical within each pair and differs between the pairs (logged `0.348` without the allocator
setting, `0.352` with it).

## Held-out accuracy

`eval/acc_MATH-TTT@1` as logged (workspace grader) and as re-scored by `grade_submission.py`
(last-`\boxed{}` rule) from the same evaluation records; 500 problems, greedy decoding. The
evaluation at step `N` is the policy after `N` training steps. `rescore_by_step.json` has all
30 steps of the four runs.

| run | step 0 | step 10 | step 15 | step 20 | step 25 | step 29 | mean of steps 20-29 | min / max in 20-29 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped, logged | 0.348 | 0.380 | 0.430 | 0.406 | 0.410 | 0.414 | 0.4106 | 0.396 / 0.422 |
| shipped, re-scored | 0.322 | 0.350 | 0.400 | 0.382 | 0.382 | 0.382 | 0.3818 | 0.370 / 0.390 |
| defective second run, logged | 0.352 | 0.358 | 0.380 | 0.366 | 0.402 | 0.414 | 0.4022 | 0.366 / 0.432 |
| defective second run, re-scored | 0.326 | 0.330 | 0.356 | 0.346 | 0.378 | 0.394 | 0.3776 | 0.346 / 0.408 |
| control, logged | 0.348 | 0.496 | 0.596 | 0.620 | 0.640 | 0.640 | 0.6364 | 0.620 / 0.664 |
| control, re-scored | 0.322 | 0.476 | 0.576 | 0.610 | 0.632 | 0.642 | 0.6316 | 0.610 / 0.662 |
| control second run, logged | 0.352 | 0.504 | 0.588 | 0.646 | 0.646 | 0.660 | 0.6480 | 0.634 / 0.660 |
| control second run, re-scored | 0.326 | 0.486 | 0.568 | 0.634 | 0.644 | 0.658 | 0.6438 | 0.632 / 0.658 |

Threshold `0.50` on the re-scored mean of steps 20-29:

- `0.118` above the higher defective mean (`0.3818`) and `0.092` above the best single
  evaluation of either defective run (`0.408`, second run, step 28).
- `0.132` below the lower control mean (`0.6316`) and `0.110` below the worst evaluation in the
  window of either control (`0.610`).
- at least `0.174` above the step-0 value (`0.322` and `0.326`), so repairing the code without
  a completed run cannot pass.

The other bounds in `grader_spec.json` against the four runs: the step-0 re-score must lie in
`0.29..0.36` (observed `0.322`, `0.326`); the mean must not exceed `0.80` (largest single
evaluation `0.662`); at step 0 and at every scored step the logged accuracy must be within
`0.08` of the re-score (largest difference over all 30 steps of the four runs `0.032`).

`grader_replay/` holds `result.json` and `metrics.json` written by the current grader on the
complete logs of each run: `shipped_run` exits 1 (`0.3818`), `shipped_second_run` exits 1
(`0.3776`), `control` exits 0 (`0.6316`), `control_second_run` exits 0 (`0.6438`).

The package ships the evaluation records of steps 0, 15 and 29 of the two recorded runs only,
so the window means cannot be recomputed from the package alone. The complete logs of all four
runs (30 evaluation and 30 rollout records each) are kept by the submitter; `grader_replay/`
and `rescore_by_step.json` record the grader's output on them.

## The re-score rule against the workspace grader

`rule_agreement.json`: 11,000 generations (evaluation steps 0 and 20-29 of the two recorded runs) graded by
both rules. Re-grading with the workspace grader reproduces every logged accuracy exactly. The
stdlib rule is stricter on 270 generations (equivalent forms it does not recognize). It accepts
76 generations the workspace grader rejects; they belong to four problems where the reference
carries a unit, an `x \in` prefix or different spacing (`864` for `864 \mbox{ inches}^2`,
`15` for `15\mbox{ cm}^2`, `[-2, 7]` for `x \in [-2,7]`, `(a + 5)(b + 2)` for `(a+5)(b+2)`), and
all four answers are correct.

## Training-side signals

| | shipped run | defective second run | control | control second run |
| --- | ---: | ---: | ---: | ---: |
| `train/train/avg_reward`, mean of steps 1-10 / 11-20 / 21-30 | 0.175 / 0.182 / 0.193 | 0.176 / 0.157 / 0.196 | 0.167 / 0.235 / 0.354 | 0.175 / 0.226 / 0.327 |
| `train/policy_loss`, mean over 30 steps (min, max) | -0.016 (-0.102, +0.042) | -0.012 (-0.090, +0.075) | -0.126 (-0.221, -0.020) | -0.135 (-0.200, +0.000) |
| distinct micro-batches with `rm=0, ret=0`: implied by the rollout record / logged | 441 / 22 | 378 / 10 | 345 / 343 | 390 / 379 |
| raw occurrences of `rm=0, ret=0,` in `train.log` (each progress postfix is printed twice) | 45 | 20 | 687 | 759 |
| correlation of `rm` with `glen` over 3,840 distinct micro-batches | -0.04 | -0.02 | -0.27 | -0.29 |
| correlation of reward with response length in the rollout records (30 steps pooled) | -0.12 | -0.19 | -0.23 | -0.27 |
| positions whose trainer reward equals their own grade under the transposed hand-off, per step (min / mean / max) | 60.9 / 72.0 / 80.5 % | 60.2 / 73.3 / 85.9 % | — | — |
| peak GPU memory (of 40,960 MiB) | 40,402 MiB | 30,038 MiB | 40,440 MiB | 29,958 MiB |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | no | yes | no | yes |

The 30-step pooled record correlations and the per-step share of unchanged positions need the
30 rollout records of a run, which the package does not ship (steps 1, 15, 30 only).

The first rollout is identical in all four runs (63 of 256 responses rewarded); the update
computed from it differs (step-1 `train/policy_loss` `-0.056` in the shipped run, `-0.182` in
the control): the sides differ only in which reward each response is trained with. Without the
allocator setting a rerun has about 0.5 GiB of GPU memory headroom on a 40 GB card; with it,
about 10.7 GiB.
