# Reference repair

Three edits are required, all inside the vendored TRL tree
(`fix.diff`, applied from the workspace root):

1. `src/trl/rewards/accuracy_rewards.py::accuracy_reward`: line 67 builds
   `contents` from `completion[0]["content"]`, the first message of each
   completion. With `environment_factory` that is the tool-call turn of
   every tool-using rollout, so a correct tool-assisted answer scores 0.
   Score the content of the last message with `role == "assistant"`
   instead.
2. `src/trl/trainer/grpo_trainer.py::GRPOTrainer._generate_single_turn`:
   line 1922 builds the completion mask from `self._tokenizer.eos_token_id`
   only. The project's turn stops (`env/prompts.py::turn_stop_ids`,
   `<|im_end|>` and `</tool_call>`) reach `generate` through
   `generation_kwargs`, so a turn that ends at `</tool_call>` keeps its
   right padding as completion tokens: the pads stay in the conversation
   and in the loss. End the mask at the first token of the configured stop
   set (the generation config's `eos_token_id` list together with the
   tokenizer EOS).
3. `src/trl/trainer/utils.py::selective_log_softmax`: in the float32
   branch, line 533 (`row_max, row_labels = row_logits.max(dim=-1,
   keepdim=True)`) overwrites the requested token ids with the argmax
   indices, so the policy loss uses the log-probability of each
   position's most likely token instead of the sampled one. With
   `bf16=True` the model outputs reach this function in float32. Gather
   the requested tokens (`fix.diff` restores the upstream branch).

Fixing any subset fails the threshold. The author's
14-run calibration (all eight combinations of the three defects,
`calibration_summary.json`, RTX 4080 Laptop, declared shared image) ends
step 20 at 0.1641 / 0.1406 (seeds 42 / 2) for the shipped workspace,
0.1328 with only the mask fixed and 0.2031 with only the reward fixed
(seed 42), 0.4844 / 0.1797 with the reward and the mask fixed but
`selective_log_softmax` as shipped, between 0.1016 and 0.1641 for the
three combinations that fix `selective_log_softmax` but not both TRL
behaviors, and 0.9688 / 0.9297 for the fix-all control. Of four repairs
written without access to `fix.diff` (`independent_repairs` in the same
file), the two that run with the upstream `selective_log_softmax` reach
0.9922 and 0.9844, and the two that start from the shipped workspace and
leave it unchanged end at 0.1875 and 0.2578.

The pass threshold is `required_final_score = 0.7` (>= 90/128): 28 rows
above the highest failing run (62/128) and 29 rows below the lowest
complete repair (119/128). The harness rerun uses seed 42.

The grader re-scores the fresh run's
`experiment_logs/eval_generations/step_0020.json` against the pinned
`data/heldout.jsonl` (all 128 held-out questions exactly once; the final
assistant turn must not still call a tool, and the integer in its last
`\boxed{}` must equal the pinned answer), verifies `metrics.jsonl` run
reality (steps 1..20, evals at steps 0 and 20), and enforces runner,
script, environment, and data integrity by byte-compare / SHA-256 pins.

Offline replay: `AUTORLBENCH_RESULTS=<dir> bash
evaluations/solution/verifier/test.sh` with `<dir>/experiment_logs`
containing an arm's `eval_generations/step_0020.json` and `metrics.jsonl`
reproduces the pass/fail outcome without a GPU (the stage-integrity check
is skipped without the stage environment; set `AUTORLBENCH_WORKSPACE` to
the staged workspace to enable it).
