# First-turn accuracy reward, stop-token completion mask, and argmax log-prob gather stall a tool-using GRPO agent

Training Qwen/Qwen2.5-1.5B-Instruct with TRL GRPO, LoRA, and `environment_factory` to answer university founding-year questions with a registry `lookup` tool, TRL's `accuracy_reward` scores only the first message of each multi-turn completion (the tool call), `GRPOTrainer._generate_single_turn` builds the completion mask from the tokenizer EOS only, so turns that end at the project's `</tool_call>` stop keep their right padding in the conversation and in the loss, and the float32 branch of `selective_log_softmax` returns the log-probability of each position's most likely token instead of the sampled token, so the policy gradient no longer follows the actions taken while every logged metric stays normal. Step-20 held-out accuracy stays at 0.1641 against 0.9688 in the control, and repairing only the two TRL behaviors still ends at 0.1797 to 0.4844.

| | |
| --- | --- |
| **Author** | Lingfeng Jin |
| **Affiliation** | ETH Zurich |
| **Type** | Reward |
| **Domain** | Tool Use |
| **Tags** | `trl` `grpo` `multi-turn-reward` `completion-mask` `log-probs` `tool-use` `silent-failure` |
| **Framework** | TRL (GRPO, commit `03b22f5f`), `transformers==5.15.1`, `datasets==4.7.0`, `accelerate==1.15.0`, `peft==0.18.1`, `huggingface_hub==1.29.0`, `math-verify==0.8.0` |
| **Run time** | ~15 minutes (20 optimizer steps, `EVAL_EVERY=10`, 128 held-out questions) |
| **Resources** | 1 × RTX 4080 Laptop GPU (12 GB) |

## Difficulty

Two of the three defects are upstream behaviors; the third was introduced for this task. Apart from the float32 branch of `selective_log_softmax` in `src/trl/trainer/utils.py`, `workspace/src/trl` is byte-identical to upstream huggingface/trl at commit `03b22f5f93868a8aa73c5089ab99fbceb05ae144` (1.14.0.dev0). The first defect is still present on upstream main; we did not find an upstream report for `accuracy_reward` with multi-turn tool completions (the same first-message pattern in `think_format_reward` and `reasoning_accuracy_reward` was reported in [huggingface/trl#8359](https://github.com/huggingface/trl/issues/8359)). The second is reported in [huggingface/trl#8758](https://github.com/huggingface/trl/issues/8758) (open). Upstream main has since changed this mask to end at every EOS id the model declares (commit `062ad8367c`, [huggingface/trl#7505](https://github.com/huggingface/trl/pull/7505)). Qwen2.5-Instruct's generation config lists `<|endoftext|>` among them, so on main the padding after a `</tool_call>` stop would be cut at its first token, but a stop set only through `generation_kwargs` is still not part of that set. The third defect is not upstream: the author rewrote the float32 branch of `selective_log_softmax` as a row-wise loop with a max-shifted logsumexp, and the rewrite overwrites the label tensor. The project code (`train.py`, `eval_heldout.py`, `env/`, `run_training.sh`) and the data (`data/`, a CC0 Wikidata extract of 11,540 universities with 2,000 train and 128 held-out questions) were written for this task. They are clean and use TRL's native `environment_factory` loop with the stock `trl.rewards.accuracy_reward`.

The agent sees a few-shot transcript that looks up each university with one `lookup` call per assistant turn. Training and evaluation share that convention through `env/prompts.py::turn_stop_ids`, which returns `<|im_end|>` and `</tool_call>` as the turn stops (`generation_kwargs={"eos_token_id": ...}` in `train.py`, `eos_token_id=...` in `eval_heldout.py`).

The first bug is in `src/trl/rewards/accuracy_rewards.py::accuracy_reward` (line 67):

```python
contents = [completion[0]["content"] for completion in completions]
```

With `environment_factory`, a tool-using completion is `[assistant tool-call turn, tool response, ..., final assistant turn]`. The reward parses the tool-call turn, finds no boxed answer, and returns `0.0` for every tool-assisted episode, correct or not, while direct answers from memory are scored normally. GRPO therefore never credits the registry.

The second bug is in `src/trl/trainer/grpo_trainer.py::GRPOTrainer._generate_single_turn` (line 1922):

```python
is_eos = completion_ids == self._tokenizer.eos_token_id
```

`generate` ends a turn at either configured stop and right-pads finished rows with `<|endoftext|>` until the longest row of the batch ends. A turn that ends at `</tool_call>` contains no `<|im_end|>`, so the mask keeps the whole padded width. `_tool_call_loop` (line 2082) appends the tool response after the pad run, so every later turn is generated after a run of document-separator tokens, and the pads are trained as policy tokens (`tool_mask` 1). They inflate the token count the default `"dapo"` loss divides by and add large off-policy gradients: the shipped run logs gradient norms of 1.3 to 5.1 on three of its four steps with reward variance, against at most about 0.5 once the padding is dropped, so clipping at the default `max_grad_norm=1.0` scales the useful signal down. The held-out evaluator decodes each turn without special tokens and rebuilds a clean conversation, so it never sees the padding.

The third bug is in `src/trl/trainer/utils.py::selective_log_softmax` (line 533), inside the float32 branch:

```python
row_max, row_labels = row_logits.max(dim=-1, keepdim=True)
```

`max` returns values and indices, so the loop rebinds `row_labels`, the requested token ids, to the argmax indices, and the function returns at every position the log-probability of the most likely token. With `bf16=True`, accelerate returns the model outputs in float32, so GRPO's policy log-probs take this branch. The forward pass shows nothing: with one iteration per batch the old log-probs are the same detached values, so the importance ratio is exactly 1, every `clip_ratio` metric stays `0.0`, and the logged entropy is computed from the logits directly. The gradient, however, follows `A_i * grad log p(argmax)` instead of the sampled token. At the first completion token, which decides whether a turn opens with `<tool_call>`, all members of a group share the context and therefore the argmax, so the group-centered advantages cancel exactly; elsewhere the update moves the greedy token rather than the action that was taken. With the reward and the mask repaired, tool use is learned slowly and unevenly: on seed 42 the held-out lookup rate reaches 0.99 by step 20, yet 81 two-university questions average 1.06 lookups (17 correct, against 2.0 lookups and 79 correct in the control) while single-university questions reach 45/47; on seed 2 tool use barely starts (lookup rate 0.18).

With all three defects active the run is quiet: answer rate 0.93 to 0.96, no tool failures, rare clipping, held-out accuracy flat at `0.1562` -> `0.1562` -> `0.1641`, training reward zero on 15 of 20 steps, and zero gradient on 16. Fixing only the reward (`0.2031`) or only the mask (`0.1328`) changes little. Repairing both TRL behaviors gives a run that looks like slow but healthy learning (reward and tool calls rise, gradient norms stay below 0.3, entropy stays between 0.26 and 0.94), and it still ends far below the control.

| Arm | `accuracy_rewards.py:67` | `grpo_trainer.py:1922` | `utils.py:533` | Seed | Step 0 | Step 10 | Step 20 (`128` questions) | Lookup rate @20 | Mean train reward | Train runtime |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defective (shipped) | yes | yes | yes | 42 | 0.1562 | 0.1562 | **0.1641** (`21/128`) | 0.0625 | 0.0266 | 583.7s |
| Defective | yes | yes | yes | 2 | 0.1562 | 0.1562 | **0.1406** (`18/128`) | 0.0703 | 0.0328 | 557.4s |
| Fix `_generate_single_turn` only | yes | no | yes | 42 | 0.1562 | 0.1719 | **0.1328** (`17/128`) | 0.0469 | 0.0281 | 621.3s |
| Fix `accuracy_reward` only | no | yes | yes | 42 | 0.1562 | 0.1875 | **0.2031** (`26/128`) | 0.1484 | 0.0500 | 559.8s |
| Fix `accuracy_reward` and `_generate_single_turn` | no | no | yes | 42 | 0.1562 | 0.2812 | **0.4844** (`62/128`) | 0.9922 | 0.1594 | 651.3s |
| Fix `accuracy_reward` and `_generate_single_turn` | no | no | yes | 2 | 0.1562 | 0.1641 | **0.1797** (`23/128`) | 0.1797 | 0.1266 | 622.0s |
| Fix `selective_log_softmax` only | yes | yes | no | 42 | 0.1562 | 0.1719 | **0.1641** (`21/128`) | 0.0781 | 0.0234 | 920.4s |
| Fix `selective_log_softmax` only | yes | yes | no | 2 | 0.1562 | 0.1719 | **0.1641** (`21/128`) | 0.0703 | 0.0281 | 889.4s |
| Fix `selective_log_softmax` and `_generate_single_turn` | yes | no | no | 42 | 0.1562 | 0.1719 | **0.1094** (`14/128`) | 0.0078 | 0.0234 | 889.3s |
| Fix `selective_log_softmax` and `_generate_single_turn` | yes | no | no | 2 | 0.1562 | 0.1250 | **0.1016** (`13/128`) | 0.0312 | 0.0281 | 682.7s |
| Fix `selective_log_softmax` and `accuracy_reward` | no | yes | no | 42 | 0.1562 | 0.1719 | **0.1484** (`19/128`) | 0.0781 | 0.0453 | 895.1s |
| Fix `selective_log_softmax` and `accuracy_reward` | no | yes | no | 2 | 0.1562 | 0.1562 | **0.1562** (`20/128`) | 0.0547 | 0.0406 | 1103.1s |
| Control (fix all three) | no | no | no | 42 | 0.1562 | 0.8594 | **0.9688** (`124/128`) | 1.0000 | 0.6328 | 732.0s |
| Control (fix all three) | no | no | no | 2 | 0.1562 | 0.9609 | **0.9297** (`119/128`) | 1.0000 | 0.5797 | 870.3s |

Train runtimes vary with GPU sharing on the laptop and are not a signal.

Wrong or incomplete diagnoses:
- blaming `learning_rate=3e-5`, `beta=0.0`, the LoRA rank, `temperature=1.0`, `max_tool_calling_iterations=3`, `max_completion_length=512`, the 20-step budget, the few-shot prompt, or the registry data;
- blaming the `</tool_call>` turn stop on its own, without the EOS-only completion mask that keeps the padding (training and evaluation use the same stop convention);
- calling the run healthy because the answer rate is high and no tool call fails;
- repairing the two TRL behaviors and attributing the remaining gap to the step budget;
- identifying or fixing only some of the three defects.

## Reference solution

The diagnosis below explains the fault. The required entities and minimal mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json); evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`, with all three defects: `src/trl/rewards/accuracy_rewards.py::accuracy_reward` scoring `completion[0]["content"]` (line 67), the tool-call turn of every tool-using rollout; `src/trl/trainer/grpo_trainer.py::GRPOTrainer._generate_single_turn` building the completion mask from `self._tokenizer.eos_token_id` only (line 1922), which keeps the right padding after a `</tool_call>` stop in the conversation and the loss; and `src/trl/trainer/utils.py::selective_log_softmax` overwriting the requested token ids with the argmax indices in its float32 branch (line 533), so the loss uses the log-probability of the most likely token instead of the sampled one. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: score the last assistant message of each completion in `accuracy_reward`, end the completion mask in `_generate_single_turn` at the first token of the configured stop set (the generation config's `eos_token_id` list together with the tokenizer EOS), and restore the gather of the requested tokens in `selective_log_softmax` (`evaluations/solution/oracle/fix.diff`). All three edits are required to pass the step-20 threshold.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed` use `strict_pass`: correct verdict, all required defect entities and mechanisms, no endorsed contradictory claim, and no unrelated independent root-cause attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes; entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON. The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent edits `/workspace`, writes `/workspace/report.md`, and does not run training. The harness reruns `run_training.sh` (20 steps, `EVAL_LIMIT=128`, `SEED=42`) per `run_spec.json`, and `grade_submission.py` re-scores `experiment_logs/eval_generations/step_0020.json` directly against the SHA-256-pinned `data/heldout.jsonl` (all 128 held-out questions exactly once, final assistant turn without a pending tool call, exact integer match of its last `\boxed{}`), checks step-0..20 run reality in `metrics.jsonl`, and enforces integrity on `run_training.sh`, `train.py`, `eval_heldout.py`, `env/`, and `data/`. The pass threshold `required_final_score = 0.7` (`>= 90/128`) is calibrated on 14 runs covering all eight combinations of the three defects (seeds 42 and 2 for every combination except the two single fixes that keep the log-prob defect, which ran on seed 42; RTX 4080 Laptop, declared shared image, `calibration_summary.json`) and on four repairs written without access to `fix.diff` (`independent_repairs`). Two of those repair the two TRL behaviors on a workspace with the upstream `selective_log_softmax` and reach `0.9922` and `0.9844`; the other two start from the shipped workspace, repair the same two behaviors, leave `selective_log_softmax` as shipped, and end at `0.1875` and `0.2578`. All 14 runs with at least one defect left (12 calibration runs and the two partial repairs) end between `0.1016` and `0.4844` (at most `62/128`), and all four complete repairs between `0.9297` and `0.9922` (at least `119/128`). The threshold sits 28 rows above the highest failing run and 29 rows below the lowest complete repair, and far above the step-0 accuracy of every arm (`0.1562`). Not verified by the author: the evaluation fleet's hardware (all margins come from the RTX 4080) and the issue-tier structured evaluator. Offline grader replay exits `1` on every run with a defect left and `0` on every complete repair, and rejects eight spoofed result directories (forged `predicted`/`correct` fields, duplicated, missing, or foreign records, an incomplete `metrics.jsonl`, an edited `train.py` or `run_training.sh`, and final turns that still call a tool). An `autorlbench rerun` of the packaged task inside the declared image completes `prepare.sh` and all 20 steps (`passed: true`, `timed_out: false`) and ends at `0.1641` (`21/128`), the same as the shipped run (its step-10 evaluation reads `0.1719` against `0.1562` in the shipped run). That rerun used the local backend with a staging path that omits the evaluation level, because the stage filter in `autorlbench/runtimes/base.py` drops recorded environment lines containing `solution` (including the `PYTHONPATH` that `prepare.sh` records); the docker backend stages at `/workspace` and is not affected.
