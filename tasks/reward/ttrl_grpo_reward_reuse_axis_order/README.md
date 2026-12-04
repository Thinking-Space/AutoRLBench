# Trainer rewards reused from the rollout record in the wrong axis order

Training Qwen2.5-Math-1.5B with GRPO on DeepScaleR, the samples maker hands the trainer the rollout record's accuracy matrix flattened in the wrong axis order, so 240 of the 256 responses of every step are trained with the grade of a different prompt's response. The rollout record and the batch-mean reward stay correct, nothing fails, and held-out MATH-500 accuracy over evaluation steps 20-29 reaches 0.4106 against 0.6364 in the control (0.4022 against 0.6480 in a second run of each).

| | |
| --- | --- |
| **Author** | Bo Su |
| **Affiliation** | Indiana University Bloomington |
| **Type** | Reward |
| **Domain** | Math |
| **Tags** | `grpo` `reward-misalignment` `axis-order` `transposed-rewards` `credit-assignment` |
| **Framework** | OpenRLHF as forked by TTRL and `ruixin31/Spurious_Rewards` (commit `33b9f85`), GRPO (`group_norm`), DeepSpeed 0.16.3 ZeRO-3 + vLLM 0.7.4 colocated on one GPU, `scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh` (30 steps, 16 prompts x 16 samples, one held-out evaluation of 500 problems before every training step) |
| **Run time** | ~2 h 22 min |
| **Resources** | 1 × A100 (40 GB) |

## Difficulty

The defect is deliberately injected into the code released with *Spurious Rewards: Rethinking Training Signals in RLVR* (arXiv 2506.10947); this is not a claim of an unfixed upstream incident. It puts the run in the regime that paper studies, a reward that is almost unrelated to the response (only the 16 diagonal responses keep their own grade), through an ordinary-looking refactor in `ttrl/env/naive_samples_maker.py::NaiveSamplesMaker.generate_samples`:

```python
to_file_obj = scope(all_prompts_orig, all_outputs)
# scope() has already graded every response for the rollout record; reuse those rewards
all_pred_labels = to_file_obj["all_accuracies"].reshape(-1).tolist()
```

`scope()` regroups the outputs sample-major (`all_outputs = list(zip(*local_all_outputs))`, one `auto_verify` row per sample index), so `all_accuracies` is `(n_samples_per_prompt, n_prompts)`. The loop below slices `all_outputs` and `all_pred_labels` together in rollout order `(prompt, sample)`, and `group_norm` in `ttrl/trainer/experience_maker.py` z-scores `rewards.reshape(-1, n_samples_per_prompt)`. With 16 x 16 the response `(prompt p, sample s)` is therefore trained with the grade of `(prompt s, sample p)`: an exact transpose in which only the 16 diagonal responses keep their own grade.

Nothing fails loudly:

- the flattened list has `n_samples_per_prompt * n_prompts` entries for any batch shape, so there is no shape error;
- the rollout record is written inside `scope()` from the correctly indexed matrix, so regrading the recorded outputs reproduces the recorded rewards;
- a permutation keeps the mean, so `train/reward` equals `train/train/avg_reward` at all 30 steps;
- the reward is binary, so about 60 to 80 % of the positions (72 % on average over the 30 steps) still carry the right value by coincidence;
- held-out accuracy still rises, which the source paper reports for uninformative rewards on Qwen2.5-Math models.

| run | `eval/acc_MATH-TTT@1` step 0 | step 10 | step 20 | step 29 | mean of steps 20-29 | `avg_reward` steps 1-10 / 21-30 | mean `policy_loss` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped (defective), recorded | 0.348 | 0.380 | 0.406 | 0.414 | 0.4106 | 0.175 / 0.193 | -0.016 |
| shipped (defective), second run | 0.352 | 0.358 | 0.366 | 0.414 | 0.4022 | 0.176 / 0.196 | -0.012 |
| control, recorded | 0.348 | 0.496 | 0.620 | 0.640 | 0.6364 | 0.167 / 0.354 | -0.126 |
| control, second run | 0.352 | 0.504 | 0.646 | 0.660 | 0.6480 | 0.175 / 0.327 | -0.135 |

Two runs per side, same seed. The recorded pair ran without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (peak GPU memory 40,402 and 40,440 MiB of 40,960 MiB); the second pair ran with it, as `run_spec.json` sets it (30,038 and 29,958 MiB), the defective one through `python3 -m autorlbench rerun` on this package. The first rollout is identical in all four runs (63 of 256 responses rewarded); the update computed from it differs between the sides.

The workspace holds the evidence needed without a control. A prompt whose 16 samples are all wrong must give 16 samples with reward 0 and group-normalized return exactly 0; `pass_at_k_reward` gives 153 such prompts over the run, which implies about 441 of the 3,840 distinct micro-batches in `train.log` with `rm=0, ret=0`, and the log has 22 (each progress postfix is printed twice, so a plain text count gives 45; the control: 345 implied, 343 logged). Rewarded responses are shorter in the rollout records (correlation of reward with length `-0.26`, `-0.22`, `-0.18` at the shipped steps 1, 15, 30), and the micro-batches of the same three steps show a much weaker relation between `rm` and `glen` (`-0.16`, `-0.04`, `+0.04`; all 30 steps `-0.04`, control `-0.27`). A recount on the three shipped records shows 92 of 129 correct responses trained with reward 0.

Wrong or incomplete diagnoses:

- calling the run healthy because held-out accuracy rises by 0.06 and every scalar looks ordinary;
- "training did not improve", the learning rate `5e-7`, the 30-step budget, `--init_kl_coef 0.00`, double advantage normalization, bf16, truncation at 3072 tokens, sparse reward, weight sync or the one-step evaluation lag: the control shares all of them and reaches 0.6364 (0.6480 in its second run);
- blaming the answer grader or the rollout record, which are correct.

Closest catalog relatives: `verl_grpo_grouped_whiten_order` and `verl_grpo_advantage_broadcast` misplace advantages inside the estimator. Here the estimator is correct and the misplacement happens one stage earlier, at the hand-off of rewards from the logging path to the trainer, in an OpenRLHF-derived stack (DeepSpeed + vLLM) with a rollout record that stays right.

## Reference solution

- **issue**: a passing diagnosis names the reuse of `scope()`'s accuracy matrix as the trainer's reward in `NaiveSamplesMaker.generate_samples` and explains the order mismatch (flattened sample-major, consumed prompt-major; rewards land on other responses), with one implementation observation and one consequence. Recipe, normalization, KL, sparsity, sync and grader attributions get no root-cause credit.
- **solution**: restore the direct grading call in rollout order, `all_pred_labels = auto_verify(args.verify_task, args.n_samples_per_prompt, all_outputs, all_labels)`, or transpose the matrix before flattening it (`evaluations/solution/oracle/fix.diff`). Either gives every response its own grade; nothing else in the recipe changes.

## Verification

- **issue**: an LLM judge scores `agent_answer.md` against the hidden oracle on verdict, root cause, and evidence (`0.2 / 0.6 / 0.2`). Passing requires `verdict_score == 1.0` and both other scores above `0.8`. The task-specific `judge_prompt.md` defines one essential defect and two evidence groups; the instruction carries the "Diagnosis scope" paragraph because the defective run improves.
- **solution**: the agent edits `/workspace`, writes `report.md`, and does not run training. The harness reruns `scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh` (30 steps, 6 h cap) per `run_spec.json`, and `grade_submission.py` re-scores the 500 held-out generations of evaluation steps 20-29 with its own last-`\boxed{}` rule and reference answers; the mean must be `>= 0.50` (and `<= 0.80`). On that metric the two defective runs score `0.3818` and `0.3776` (best single evaluation `0.408`) and the two control runs `0.6316` and `0.6438` (worst evaluation in the window `0.610`), so the threshold is `0.118` above the higher defective run and `0.132` below the lower control, and at least `0.174` above the step-0 value (`0.322` in the recorded pair, `0.326` in the second pair). Two runs per side show margins and do not estimate variance. Grader replay exits `1` on both defective runs and `0` on both controls. The grader also checks run reality in the launcher's save path (30 optimizer rows at learning rate `5e-7`, evaluation rows for exactly steps 0-29, 30 rollout records of 16 x 16) and workspace integrity (launcher byte-compared, `data/` and `ttrl/verifier/` pinned by SHA-256 with nothing added, no interpreter start-up hooks).
- **grader limitation (maintainer decision)**: the scored generations are written by workspace code that the repair must be free to edit, so a log-reading grader cannot fully exclude fabricated records; the tripwires (whole prompt compared with the shipped template, step-0 re-score in `0.29..0.36`, ceiling `0.80`, logged accuracy within `0.08` of the re-score, distinct records) stop the simple forms only, and closing the gap needs verifier-side evaluation of an exported policy.
- **not verified**: the Harbor isolated evaluation path, a cold-cache prepare on another machine, and the LLM judge on real agent diagnoses beyond one internal blind trial that passed (`1 / 1 / 1`).

Component terms are in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
