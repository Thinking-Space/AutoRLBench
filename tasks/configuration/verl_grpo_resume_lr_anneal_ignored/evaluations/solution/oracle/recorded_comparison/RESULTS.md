# Recorded comparison

Two recordings per side — `run1` and an identical repeat `run2` (same workspace, runner, seed,
image and node assignment; see the repeat section at the end — the tables below are run1) —
seed 42, 20 + 20 steps across two training processes, 1 × A800-SXM4-80GB per
side (two different nodes of the same model), the
`verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image (verlai/verl:vllm017.latest, same
digest) through udocker. The defective side is the shipped workspace (`workspace/results/run1`);
`control/run1/` here is the same workspace with `fix.diff` applied
(`actor_rollout_ref.actor.checkpoint.load_contents=[model]` added to the phase-2 command) and
nothing else changed. Held-out numbers re-score the dumped greedy responses (1,319 GSM8K test
problems) with the grader's rule (last `#### <number>`, compared numerically); training numbers
come from the dumped rollouts and `metrics_phase{1,2}.jsonl`.

## The decisive signal (`actor/lr` per training step)

| side | phase 1 (steps 1-20) | phase 2 (steps 21-40) | phase-2 config |
| --- | ---: | ---: | ---: |
| defective | 2e-06 | **2e-06** | 2e-07 |
| control | 2e-06 | 2e-07 | 2e-07 |

Both sides print `'lr': 2e-07` in the phase-2 config dump (`phase2.log`). Only the control
applies it.

## Held-out (`val-core/openai/gsm8k/acc/mean@1`, as logged)

| side | 0 | 10 | 20 (end P1) | 20 (start P2) | 30 | 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| defective | 0.0008 | 0.4845 | 0.5163 | 0.5201 | 0.5489 | 0.5421 |
| control | 0.0000 | 0.4936 | 0.5163 | 0.5208 | 0.5246 | 0.5337 |

The grader's slightly more lenient re-score of the kept dumps (steps 0/20/40) tracks these
within 0.008: defective 0.0008 / 0.5277 / 0.5436, control 0.000 / 0.5246 / 0.5360. The step-20
value at the start of phase 2 reproduces the end of phase 1 on both sides within greedy-decode
jitter (0.5201 and 0.5208 against 0.5163): the weights were resumed correctly in both arms. At step 40 the two sides are within single-run noise of each other
(0.5421 vs 0.5337); the phase-1 endpoints of the two arms differ by
0.000 at step 20 (0.5163 on both) and 0.009 at step 10 across nodes, which bounds the run-to-run noise of this recipe. Held-out accuracy
is deliberately not the graded outcome — the applied lr is.

## Training signals (`metrics_phase{1,2}.jsonl`)

| side | step | `critic/score/mean` | `actor/kl_loss` | `actor/entropy` | `actor/grad_norm` | `actor/lr` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| defective | 1 | 0.0166 | 0.00066 | 0.575 | 0.312 | 2e-06 |
| defective | 10 | 0.4932 | 0.0410 | 0.329 | 0.781 | 2e-06 |
| defective | 20 | 0.6152 | 0.0592 | 0.172 | 0.794 | 2e-06 |
| defective | 21 | 0.6025 | 0.0567 | 0.174 | 0.698 | **2e-06** |
| defective | 30 | 0.6465 | 0.0713 | 0.139 | 0.824 | **2e-06** |
| defective | 40 | 0.6787 | 0.0791 | 0.103 | 0.684 | **2e-06** |
| control | 1 | 0.0088 | 0.00092 | 0.538 | 0.216 | 2e-06 |
| control | 10 | 0.4883 | 0.0419 | 0.383 | 0.884 | 2e-06 |
| control | 20 | 0.6543 | 0.0660 | 0.196 | 0.964 | 2e-06 |
| control | 21 | 0.6035 | 0.0660 | 0.209 | 0.916 | 2e-07 |
| control | 30 | 0.6328 | 0.0696 | 0.192 | 0.955 | 2e-07 |
| control | 40 | 0.6650 | 0.0741 | 0.178 | 0.911 | 2e-07 |

Phase-2 optimization pace: the defective side keeps changing the policy at phase-1 scale —
`actor/kl_loss` grows +0.022 (0.057 → 0.079) over steps 21-40 and entropy falls 0.174 → 0.103 —
while the control at the configured 2e-7 moves the policy three times less by KL (+0.007,
0.066 → 0.074) and half as fast in entropy (0.209 → 0.178). The training score drifts up
similarly on both sides (+0.076 vs +0.062) and does not discriminate.

## Grader replay

Replaying `evaluations/solution/verifier/test.sh` on each side's recorded evidence: defective
exit 1 (`metrics_phase2.jsonl: actor/lr is ['2e-06'] ... but the configured value for this phase
is 2e-07`), control exit 0. The held-out floor 0.45 is cleared by both sides
(margins 0.094 and 0.086) and rejects a from-scratch
phase 2 (step-0 value 0.000).

## Repeat recording (run2)

`defective/run2/` and `control/run2/` are an identical repeat of each side — same workspace,
runner, seed 42, image and node assignment as run1 — kept lean (`metrics_phase{1,2}.jsonl` and
the scored `val_generations/40.jsonl`; the defective side's run1 lives in the shipped
`workspace/results/run1`, which must stay exactly as the task ships it, so both repeat runs sit
here). The decisive signal reproduces exactly:

| run2 | phase-1 `actor/lr` | phase-2 `actor/lr` | logged val @40 | grader re-score @40 |
| --- | ---: | ---: | ---: | ---: |
| defective | 2e-06 | **2e-06** (config 2e-07) | 0.5625 | 0.5625 |
| control | 2e-06 | 2e-07 | 0.5368 | 0.5375 |

In both recordings the un-annealed defective run ends slightly higher (+0.008 in run1, +0.025 in
run2); the defective arm alone moved 0.019 between identical repeats (0.5436 → 0.5625), so the
gaps are within the recipe's run-to-run spread and held-out accuracy separates the arms in
neither direction reliably — the graded outcome stays the applied lr. All four finals clear the
0.45 floor (minimum margin 0.086, run1 control). Grader replay on run2: defective exit 1 (the
same phase-2 lr error as run1), control exit 0.
