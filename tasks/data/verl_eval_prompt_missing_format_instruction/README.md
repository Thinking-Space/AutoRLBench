# The held-out split is built without the format instruction the reward requires

Training Qwen2.5-0.5B-Instruct with verl GRPO on GSM8K: one `make_map_fn(split)` builds both splits, and the line that appends `Let's think step by step and output the final answer after "####".` is guarded by `if split == "train"`. Both splits are then scored by the same strict rule, which returns 0 without a `#### N`. Training works — rollouts carrying a parseable `####` rise from 35/1024 to 1014/1024 and `critic/score/mean` from 0.00293 to 0.6875 — while the held-out prompts never ask for that format, so not one of the 1,319 responses contains a `####` and `val-core/openai/gsm8k/acc/mean@1` is 0.0000 at every evaluation. Nothing errors and the optimiser is healthy; the reported zero is a dead measurement, not a dead model.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Data |
| **Domain** | Math RL |
| **Tags** | `train-eval-mismatch` `prompt-construction` `evaluation-blind` `issue-only` |
| **Framework** | verl v0.8.0 tag (commit `7aed6b2`, shipped in the workspace; its version file reads 0.8.0.dev), GRPO, no critic |
| **Run time** | ~1 h 47 min (45 steps, four evaluations) |
| **Resources** | 2 × NVIDIA H20 (FSDP world size 2, vLLM TP=2) |

## Difficulty

The asymmetry is in the shipped bytes, not only in the script: the instruction string occurs **7,485 times** in `data/gsm8k/train.parquet` and **0 times** in `data/gsm8k/test.parquet`. `train.parquet` is byte-identical to the unmodified script's output (sha256 `8fb13a0c...`, the same pin the other verl GSM8K tasks use); `test.parquet` is `678f8863...` at 1,094,393 bytes where the unmodified script gives `0dcd50ed...` at 1,183,034 — the 88,641-byte difference is the missing instruction across all 1,319 held-out prompts. `verl/utils/reward_score/__init__.py` dispatches `openai/gsm8k` to `gsm8k.compute_score` with its default `method="strict"`, which searches the last 300 characters for `#### (-?[0-9.,]+)`; its `method="flexible"` path, in the same file, takes the last number instead.

The work is refusing to read `0.0000` as a capability failure. A zero held-out score with a rising training reward invites "the model collapsed" or "the strict extractor is wrong", and both are wrong here: `actor/grad_norm` never reaches zero, and re-scoring the frozen generations with verl's *own* flexible extractor shows accuracy climbing 0.4617 → 0.5390, tracking the control's 0.4428 → 0.5603. The defect is then two hops away from the symptom: held-out responses lack `####` → the held-out prompts never asked for it → the `split == "train"` guard. Readings that fit the evidence and are wrong: the policy collapsed (grad_norm is healthy, entropy decline is ordinary saturation), the strict extractor or the 300-character clip is at fault (the control uses both unchanged and reaches 0.5595), the reward manager or a missing custom reward function, truncation (`response_length/clip_ratio` *falls* 0.1221 → 0.0107, `response/aborted_ratio` is exactly 0), a train/eval tokenizer or chat-template mismatch (both splits come from the same call and share the same schema), and the W&B and vLLM teardown tracebacks that follow the final evaluation.

**Measured difficulty (disclosed, unfavourable).** Before submission this exact snapshot, byte-for-byte, was given to three frontier agents under `evaluations/issue/instruction.md` with no hints. **All three solved it**: correct `unhealthy` verdict, the `split == "train"` guard named, the 7,473/1,319 asymmetry read out of the parquet, the symptom/cause distinction made, and two of them independently re-scored the dumps with the flexible extractor. If the acceptance bar is agent pass rate, this task does not clear it; it is submitted because the premise is not arguable and the evidence is complete.

| step | `val-core` (recorded) | same bytes, strict re-score | same bytes, flexible re-score | held-out with `####` | control `val-core` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0000 | 0.0000 | 0.4617 | 0/1319 | 0.0000 |
| 15 | 0.0000 | 0.0000 | 0.4738 | 0/1319 | 0.5057 |
| 30 | 0.0000 | 0.0000 | 0.5178 | 0/1319 | 0.5504 |
| 45 | **0.0000** | 0.0000 | **0.5390** | **0/1319** | **0.5595** |

| dumped step | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 40 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| training rollouts with `####` (of 1024) | 35 | 110 | 272 | 510 | 894 | 1010 | 1016 | 1008 | 1014 |
| training rollouts scoring 1 (of 1024) | 3 | 30 | 84 | 231 | 467 | 646 | 684 | 695 | 704 |

| | first step | last step | range |
| --- | ---: | ---: | --- |
| `critic/score/mean` | 0.00293 | 0.6875 | max 0.71875 |
| `actor/grad_norm` | 0.1232 | 0.9066 | max 0.9586, never 0.0 |
| `actor/entropy` | 0.5607 | 0.1102 | — |
| `actor/ppo_kl` | 4.18e-04 | 4.49e-04 | ≤ 1.26e-03 |
| `actor/pg_clipfrac` | 6.18e-05 | 2.24e-03 | ≤ 3.21e-03 |
| `response_length/clip_ratio` | 0.1221 | 0.0107 | `response/aborted_ratio` 0 throughout |

Horizon: 45 GRPO steps, `trainer.test_freq=15`, so four evaluations including the step-0 baseline; the evidence is `workspace/results/grpo/{train.log,launch.log,metrics.jsonl}`, all four `val_generations/*.jsonl` (1,319 records each), nine `rollouts/*.jsonl` (1,024 records each), the two parquet files and the data script. Recorded in the shared `verl-vllm0.17.0` image on 2 × H20, start model `Qwen2.5-0.5B-Instruct` (revision `7ae55760`, pinned in `prepare.sh`), 128 prompts × 8 samples, `max_prompt_length=512`, `max_response_length=512`, lr 2e-6 (AdamW, `betas=[0.9, 0.999]`, `weight_decay=0.01`, `lr_scheduler_type=constant`, no warmup; `eps` is not overridden, so PyTorch's default applies), bf16, `use_dynamic_bsz=True`, `entropy_coeff=0`, `use_kl_loss=False` and `algorithm.use_kl_in_reward=False` (the config dump's `kl_loss_coef=0.001` is therefore inert), `val_kwargs.do_sample=False`, ~2.4 min per step. Both arms ran twice (seeds 42 and 44): the defective arm's recorded `val-core` is 0.0000 at every evaluation on seed 42 and 0.0000/0.0000/0.0000/0.0008 on seed 44 (one of 1,319 responses happened to contain a `####`), against the control's 0.5595 and 0.5451 at step 45; under the flexible re-score the defective and control arms reach 0.5390 vs 0.5603 (seed 42) and 0.5428 vs 0.5428 (seed 44, equal to four decimals). The control differs from the shipped tree in exactly one line of `examples/data_preprocess/gsm8k.py`, and `train.parquet` is byte-identical between them. The `.wandb` history files were dropped from the shipped workspace per the packaging rules; `metrics.jsonl` carries the same per-step history. The W&B `BrokenPipeError` and the vLLM `EngineDeadError` near the end of `train.log` come after the final evaluation.

Construction note: the `if split == "train"` guard was introduced by the author into verl's unmodified `examples/data_preprocess/gsm8k.py`; everything else in the workspace is the vendored v0.8.0 tree and the script's own output.

Issue-only: the repair has one obvious form (append the instruction for both splits) and the run's own metrics never flag the problem, so the diagnosis is the gradeable part.

## Reference solution

- **issue**: identify that `examples/data_preprocess/gsm8k.py`'s `make_map_fn` appends the `#### <answer>` instruction only when `split == "train"`, so all 1,319 held-out prompts are the bare GSM8K questions while the same strict `gsm8k.compute_score` is applied to both splits, scoring every held-out response 0 no matter how its arithmetic turns out. The learning is real and hidden: flexible re-scoring of the frozen generations gives 0.4617 → 0.5390. A repair appends the instruction for the held-out split too. Calling the run healthy, attributing the zero to policy collapse, to the strict extractor or the 300-character clip, to the reward manager, to truncation, to entropy decline, to a tokenizer or chat-template mismatch, or to the teardown tracebacks does not pass; noting that held-out responses lack `####` without locating the guard in prompt construction is partial.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
