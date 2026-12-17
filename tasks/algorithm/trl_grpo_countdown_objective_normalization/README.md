# GRPO generation and accumulation windows on Countdown

Llama-3.2-1B-Instruct is trained with GRPO on Countdown equation puzzles. The generation token denominator is not scaled to the accumulation window, under-weighting the training objective.

| | |
| --- | --- |
| **Type** | Algorithm |
| **Domain** | Math |
| **Tags** | `dapo` `loss-normalization` `gradient-accumulation` `silent-failure` |
| **Framework** | TRL (GRPO) |
| **Run time** | ~8 minutes |
| **Resources** | 1 GPU |

## Difficulty

`src/trl/trainer/grpo_trainer.py`, `GRPOTrainer._compute_loss`: the DAPO denominator uses the token count of the entire generation batch without scaling it to the current gradient accumulation window. With steps_per_generation=6 and gradient_accumulation_steps=2, the loss and raw gradient for identical inputs are one third of the intended accumulation-window objective. During training multiply the denominator by current_gradient_accumulation_steps / steps_per_generation. Evaluation uses its unsplit batch denominator.

Both arms complete 24 optimizer steps. On nonzero captured objectives, the defective loss/reference ratio is approximately one third and the control ratio is approximately 1.0. The independent objective comparison passes 19/24 optimizer steps in the defective run and 24/24 in the control; the defective run's passing steps compare zero-valued objectives, so its failure rests on the nonzero comparisons. The held-out rewards are 0.03125 and 0.0234375 respectively — both arms execute and evaluate healthily at this small model scale, and the defect hides in the optimization objective.

Reject diagnoses of no learning, corrupted Countdown prompts, an incorrect equation reward, insufficient model size, or a guaranteed threefold Adam parameter update. Adam adaptation and gradient clipping can compensate for loss scaling. The exact objective discrepancy is the primary endpoint.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the DAPO training path processes a generation batch across 6 microbatches with 2-step gradient accumulation, GRPOTrainer._compute_loss divides each micro-batch numerator by the unsplit full-generation token count instead of scaling that denominator by 2/6, so the accumulated optimizer-step objective is approximately one third of the intended accumulation-window objective. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: The reproduction starts from the vendored TRL research snapshot (upstream lineage at commit 03b22f5f93868a8aa73c5089ab99fbceb05ae144; the vendored tree additionally carries an inert liger_forward variant, unreachable because use_liger_kernel=False) and removes only the training denominator correction corresponding to upstream PR #6024. The task reproduces this documented historical defect; the source and repair are available in [upstream PR #6024](https://github.com/huggingface/trl/pull/6024). The solution tier includes a minimal patch and the control's actual run artifacts.

The original TRL Apache 2.0 license is retained in `workspace/LICENSE`. The Countdown dataset is Apache 2.0 licensed and the Llama-3.2-1B-Instruct weights (fetched through the ungated unsloth mirror of the gated meta-llama release) carry the Llama 3.2 community license.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: The solution protocol requires `report.md`, followed by a protected fresh training run: the system runs the workspace's `run_training.sh`, which byte-matches the verifier's pristine copy, and grading compares the run's captured records against the accumulation-window reference recomputed from them. For every optimizer step, the verifier recomputes the DAPO objective from the recorded per-token probabilities, advantages and completion masks. Both microbatches must agree with the accumulation-window objective within relative tolerance 0.0005 and absolute tolerance 0.000002. All 24 optimizer steps must pass, with 48 records, the run-shape metadata pinned to the recorded configuration (world_size=1, accumulation_steps=2, generation_steps=6), the logged step losses agreeing with the recorded microbatch losses, and at least one nonzero objective comparison.

The score `correct_objective_steps` is 19 in the defective run and 24 in the control; the defective run's passing steps compare zero-valued objectives, so the pass/fail margin rests on the nonzero comparisons. The threshold 23.5 has observed margins of 4.5 and 0.5.
The pre-training score is zero. Calibration uses one run per arm with seed 42.
Successful control runs have nonzero gradient updates (5 of 24 steps in the defective recording, 11 of 24 in the control). Held-out reward provides a secondary descriptive measure.

Native GPU execution, task preparation and grader replay passed: replaying the grader on the packaged records, the defective arm exits 1 and the control arm exits 0. The native entry-point artifact reproduces the same replay of the packaged control (`evaluations/solution/oracle/native_entry_result.json`). Container validation remains pending.

The bundled issue judge was exercised with GPT-4o-mini via an OpenAI-compatible endpoint on 2026-12-04. A correct diagnosis passed with score 1.0 (verdict, root-cause and evidence all 1.0), an incorrect reward-parser causal explanation received score 0.2, and an incorrect healthy verdict received score 0.0. These are historical legacy-judge calibration results. New evaluations use `python3 -m autorlbench.issue_eval` with `--answer` and `--ground-truth`; see the shared evaluator documentation.
The recorded control takes about 8 minutes for training and held-out evaluation, excluding asset preparation. The verifier allows 30 minutes.
Preparation downloads approximately 3 MB of data and a 2.5 GB public model separately.

The offline W&B streams for both recorded arms are included beside their text logs. They contain the original metric histories and summaries, with host names standardized; recording-host paths are listed in `evaluations/issue/verifier/provenance/source_manifest.json`.
