# Recorded comparison

Two recordings per side — `run1` and an identical repeat `run2` (same workspace, runner, seed,
image and node assignment; see the repeat section at the end — the tables below are run1) —
seed 42, 40 steps, 1 × A800-SXM4-80GB per side (two different nodes of the
same model), the `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image
(verlai/verl:vllm017.latest, same digest) through udocker. The defective side is the shipped
workspace (`workspace/results/run1`); `control/run1/` here is the same workspace with
`fix.diff` applied (`actor_rollout_ref.actor.use_kl_loss=True` added to the command) and
nothing else changed. Held-out numbers re-score the dumped greedy responses (1,319 GSM8K test
problems) with the grader's rule (last `#### <number>`, compared numerically); training numbers
come from `metrics.jsonl`.

## The decisive signal (KL-loss metrics per training step)

| side | rows with `actor/kl_loss` (steps 1-40) | `actor/kl_coef` | config `kl_loss_coef` |
| --- | ---: | ---: | ---: |
| defective | **0 of 40** | **absent** | 0.004 |
| control | 40 of 40 | 0.004 | 0.004 |

Both sides print `'kl_loss_coef': 0.004` and `'kl_loss_type': 'low_var_kl'` in the config dump
(`train.log`). Only the control applies them. Three corroborating signatures: on the defective
side `actor/loss` equals `actor/pg_loss` on every training row (max difference 4e-09; the
control's differ by exactly `0.004 × actor/kl_loss`), no defective row has a `timing_s/ref`
key (the control logs a ~6.2 s reference forward pass on all 40 rows, mean step time 54.6 s vs
45.4 s), and the defective `train.log` never initializes a reference policy.

## Held-out (`val-core/openai/gsm8k/acc/mean@1`, as logged)

| side | 0 | 10 | 20 | 30 | 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| defective | 0.0000 | 0.4837 | 0.5231 | 0.5353 | 0.5421 |
| control | 0.0000 | 0.4989 | 0.5011 | 0.5307 | 0.5534 |

The grader's slightly more lenient re-score of the kept dumps (steps 0/20/40) tracks these
within 0.005: defective 0.0000 / 0.5262 / 0.5421, control 0.0008 / 0.5049 / 0.5557. At step 40
the sides are within single-run noise of each other (0.5421 vs 0.5534), and they cross mid-run
(0.5231 vs 0.5011 at step 20). Held-out accuracy is deliberately not the graded outcome — the
presence of the configured KL term is.

## Training signals (`metrics.jsonl`)

| side | step | `critic/score/mean` | `actor/kl_loss` | `actor/entropy` | `actor/grad_norm` | `actor/loss` − `actor/pg_loss` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| defective | 1 | 0.0088 | — | 0.554 | 0.206 | 0 |
| defective | 10 | 0.4775 | — | 0.364 | 0.858 | 0 |
| defective | 20 | 0.6426 | — | 0.176 | 0.887 | 0 |
| defective | 30 | 0.6611 | — | 0.149 | 1.000 | 0 |
| defective | 40 | 0.6758 | — | 0.132 | 0.855 | 0 |
| control | 1 | 0.0098 | 0.0007 | 0.555 | 0.195 | 3.0e-06 |
| control | 10 | 0.4590 | 0.0361 | 0.375 | 0.924 | 1.4e-04 |
| control | 20 | 0.6367 | 0.0579 | 0.181 | 0.851 | 2.3e-04 |
| control | 30 | 0.6523 | 0.0685 | 0.163 | 0.887 | 2.7e-04 |
| control | 40 | 0.6709 | 0.0765 | 0.145 | 0.791 | 3.1e-04 |

The control's `actor/kl_loss` grows 0.0007 → 0.0765 as the policy moves away from the base
model, and its loss carries the term (`loss − pg_loss = 0.004 × kl_loss` to float precision).
The training score drifts up similarly on both sides (0.0088 → 0.6758 vs 0.0098 → 0.6709) and
does not discriminate; entropy ends mildly higher on the regularized side (0.145 vs 0.132).

## Grader replay

Replaying `evaluations/solution/verifier/test.sh` on each side's recorded evidence: defective
exit 1 (`metrics.jsonl: actor/kl_loss is on 0 of 40 training rows and actor/kl_coef values are
[] ... the configured regularization never engaged`), control exit 0. The held-out floor 0.45
is cleared by both sides (margins 0.092 and 0.106) and rejects a run whose repair cripples
training (the step-0 dumps re-score at 0.000 and 0.0008).

## Repeat recording (run2)

`defective/run2/` and `control/run2/` are an identical repeat of each side — same workspace,
runner, seed 42, image and node assignment as run1 — kept lean (`metrics.jsonl` and the scored
`val_generations/40.jsonl`; the defective side's run1 lives in the shipped
`workspace/results/run1`, which must stay exactly as the task ships it, so both repeat runs sit
here). The decisive signal reproduces exactly, and the held-out order flips:

| run2 | rows with `actor/kl_loss` (steps 1-40) | `actor/kl_coef` | logged val @40 | grader re-score @40 |
| --- | ---: | ---: | ---: | ---: |
| defective | **0 of 40** | **absent** | 0.5770 | 0.5770 |
| control | 40 of 40 | 0.004 | 0.5353 | 0.5353 |

Across the two recordings the defective final moves 0.5421 → 0.5770 and the control
0.5557 → 0.5353: each arm's run-to-run spread (0.035 and 0.020) exceeds either run's
defective–control gap, and the higher-scoring side flips between runs — held-out accuracy
genuinely does not separate the arms, which is why the graded outcome is categorical. All four
finals clear the 0.45 floor (minimum margin 0.085). Grader replay on run2: defective exit 1
(the same KL-metric error as run1), control exit 0.
