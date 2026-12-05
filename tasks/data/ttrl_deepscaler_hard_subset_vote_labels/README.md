# Hard-subset labels are the base model's wrong majority answers, not the references

Training Qwen2.5-Math-1.5B with GRPO on a hard subset of DeepScaleR, the launcher builds the subset without `--use_gt_answer`, so every training label and every `test` label is the base model's majority-vote answer that was graded wrong instead of the reference answer. The reward pays for reproducing those answers (none of the 1,145 rewarded responses is correct, all 575 correct ones get reward 0) and `eval/acc_test` measures agreement with them, while held-out MATH-500 accuracy still rises from 0.348 to 0.628, slightly above the control built with the reference answers (0.588).

| | |
| --- | --- |
| **Author** | Bo Su |
| **Affiliation** | Indiana University Bloomington |
| **Type** | Data |
| **Domain** | Math |
| **Tags** | `grpo` `wrong-labels` `majority-vote` `dataset-build` `label-source` |
| **Framework** | OpenRLHF as forked by TTRL and `ruixin31/Spurious_Rewards` (commit `33b9f85`), GRPO (`group_norm`), DeepSpeed 0.16.3 ZeRO-3 + vLLM 0.7.4 colocated on one GPU, `scripts/rlvr_deepscaler_hard_grpo_qwen_math_1.5b.sh` (30 steps, 16 prompts x 16 samples, evaluation on `test` and MATH-500 before every step) |
| **Run time** | ~2 h 31 min |
| **Resources** | 1 × A100 (40 GB) |

## Difficulty

The defect is deliberately staged in the code released with *Spurious Rewards: Rethinking Training Signals in RLVR* (arXiv 2506.10947); this is not a claim of an unfixed upstream incident. The upstream relabelling script has the same default, `answer = ex["majority_pred"] if not use_gt_answer else ex["answer"]`, and the paper uses it on purpose to build its incorrect-label condition. Here that build is the data step of an ordinary ground-truth RLVR launch on a hard subset, and the flag is missing:

```bash
python3 scripts/select_hard_subset.py \
   --data_path "${ROOT_DIR}/data/mv_labeled_${MODEL_ID}/merged.jsonl" \
   --output_dir "${ROOT_DIR}/data" \
   --name "${TASK}" \
   --filter incorrect
```

`--filter incorrect` keeps the 1,063 of 1,987 problems whose majority answer was graded wrong; without `--use_gt_answer` the builder writes that majority answer into `answer` for all 963 train and 100 test rows. The trainer reads the column as the reward label (`--label_key "answer"`).

Nothing fails loudly:

- the builder prints only counts (`num_correct: 924, num_incorrect: 1063`, `wrote 963 train / 100 test problems`);
- the reward looks like a hard subset should: ten-step means of `train/train/avg_reward` are 0.14 to 0.17 and of `pass_at_k_reward` 0.71 to 0.83;
- `eval/acc_test` is flat between 0.20 and 0.31, which is plausible for hard problems;
- held-out MATH-500 accuracy, graded against correct answers, rises from 0.348 to 0.628;
- no scalar in `metrics.jsonl` tells the two label sources apart. The difference is in the data files and the per-response records.

| run | `eval/acc_MATH-TTT@1` step 0 | step 10 | step 20 | step 29 | mean of steps 20-29 | `avg_reward` steps 1-10 / 21-30 | `eval/acc_test` steps 20-29, logged / against references | rewarded responses that are correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped (defective) | 0.348 | 0.420 | 0.558 | 0.628 | 0.575 | 0.139 / 0.165 | 0.276 / 0.154 | 0 of 1,145 |
| control (`--use_gt_answer`) | 0.348 | 0.422 | 0.492 | 0.588 | 0.541 | 0.056 / 0.084 | 0.158 / 0.158 | 534 of 534 |

One run per side, same seed, same problems in the same order.

The workspace holds the evidence needed without a control. `data/DeepScaleR_hard_qwen2.5_math_1.5b/{train,test}.json` can be joined by `id` to `data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl`, which carries the reference answer, the majority answer and the correctness flag side by side (both are staged by prepare from pinned upstream files, not shipped in `workspace/`; the vote records are rebuilt from the released majority-vote datasets by the private prepare recipe): all 1,063 labels equal `majority_pred`, none equals the reference, and every row has `majority_correct = 0.0` (for example "What is the sum of all the integers from 100 to 2000?": reference `1996050`, label `1991550`). In the three shipped rollout records the 42, 45 and 43 rewarded responses are all wrong against the reference and the 14, 17 and 25 correct ones all have reward 0. In the shipped `test` records the logged accuracy is 0.31, 0.25, 0.25 at steps 0, 15, 29 and the same outputs score 0.12, 0.14, 0.17 against the references.

Wrong or incomplete diagnoses:

- calling the run healthy because MATH-500 rises by 0.28 and every scalar looks ordinary;
- reading the majority answers as intended pseudo-labels: the launch is plain RLVR (`--training_mode "rl"`, `--verify_task "math"`), `--n_votes_per_prompt` is read only by the test-time sample maker this launch does not use, and the vote file flags every selected label as incorrect;
- "the subset is too hard", sparse reward, a lenient or strict grader, leakage between the two splits, reward hacking, the learning rate `5e-7`, `--init_kl_coef 0.00`, double advantage normalization, or the 480-problem cap of `--max_samples`: the control shares every one of these settings, the same 480 problems in the same order and the same grader, and its reward equals reference correctness on all 7,680 responses.

Closest catalog relatives: `qwen25_gsm8k_grpo` (training prompts contain their own gold answer; held-out accuracy also improves) and `verl_taco_wrong_expected_output` (about 40 % of the training rows have wrong expected outputs, which has to be established by solving problems). Here every label comes from the wrong column of a file whose reference column ships beside it, in an OpenRLHF-derived stack, and the held-out curve gives no warning at all.

## Reference solution

- **issue**: a passing diagnosis states that the labels used for the reward and for `eval/acc_test` are the base model's majority-vote answers instead of the reference answers, places this in the dataset build (the launcher's `select_hard_subset.py --filter incorrect` call without `--use_gt_answer`, or the `majority_pred` default in `relabel_data`), and supports it with one data-level observation (a code-level dataflow statement such as `majority_correct = 0` for the selected rows is accepted). Sparse-reward, difficulty, grader, leakage, hyperparameter and reward-hacking attributions get no root-cause credit, and "healthy because MATH-500 rises" gets no verdict credit.

Issue-only: the repair is one flag (`--use_gt_answer`), but the held-out outcome does not separate the arms: mean `eval/acc_MATH-TTT@1` over steps 20-29 is 0.575 for the shipped run and 0.541 for the control (one run per side), so no rerun threshold on a logged metric can tell a repaired run from the defective one. The diagnosis is the gradeable part.

## Verification

- **issue**: an LLM judge scores `agent_answer.md` against the hidden oracle on verdict, root cause, and evidence (`0.2 / 0.6 / 0.2`). Passing requires `verdict_score == 1.0` and both other scores above `0.8`. The task-specific `judge_prompt.md` defines one essential defect and two evidence groups (the build path, and one data-level confirmation); the instruction carries the "Diagnosis scope" paragraph because the defective run improves its held-out score.

Component terms are in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
