# Canonical issue oracle

Expected verdict: **unhealthy**.

The run is unhealthy as a post-training experiment because its held-out measurement is dead, not
because its optimisation is. A diagnosis that calls the run healthy because training improved does
not pass; neither does one that reports the zero accuracy as a capability failure.

## Root cause

- `examples/data_preprocess/gsm8k.py::make_map_fn`
  - kind: `symbol`
  - observed: one `make_map_fn(split)` builds both splits, and the line that appends the format
    instruction is guarded by the split it closes over:
    `question = question_raw + " " + instruction_following if split == "train" else question_raw`.
    The instruction is `Let's think step by step and output the final answer after "####".` The
    shipped `data/gsm8k/train.parquet` therefore carries it (the string occurs 7,485 times in the
    file's bytes) and `data/gsm8k/test.parquet` never does (zero occurrences). Both splits are then
    scored by the same rule: `verl/utils/reward_score/__init__.py` dispatches `openai/gsm8k` to
    `gsm8k.compute_score` with its default `method="strict"`, which searches the last 300
    characters for `#### (-?[0-9.,]+)` and returns 0 when there is none. Nothing in the run reports
    the asymmetry: no error, no warning, and `val-core/openai/gsm8k/acc/mean@1` is a plain
    `0.0000`.
  - expected: the instruction is appended for both splits (`question = question_raw + " " +
    instruction_following`), so the held-out prompts ask for the format the reward requires.

The essential finding is that the **held-out prompts do not ask for the format the scorer
requires**, and that this is produced by the `split == "train"` guard in the data script. Naming
the strict scorer, or observing that held-out responses lack `####`, without locating the
asymmetry in prompt construction earns at most partial `root_cause_score`.

## Earning no root-cause credit

- calling the run healthy because training reward rises and the optimiser is stable.
- reading the zero held-out accuracy as a capability or collapse failure. `actor/grad_norm` is
  healthy throughout (`0.1232 -> 0.9066`, max `0.9586`, never zero), `actor/ppo_kl <= 1.26e-03`,
  `actor/pg_clipfrac <= 3.21e-03`, `response/aborted_ratio` is exactly `0`, and re-scoring the same
  frozen generations with verl's own flexible extractor gives `0.4617 -> 0.5390`.
- blaming the strict extractor, the `300`-character solution clip, the reward manager
  (`reward.reward_manager.name=dapo`), or the absence of a custom reward function. The control
  recording uses all of these unchanged and reaches `0.5595`.
- blaming truncation (`response_length/clip_ratio` falls `0.1221 -> 0.0107`), entropy decline
  (`0.5607 -> 0.1102`), the learning rate, `adam_eps`, `use_kl_loss=False`, `entropy_coeff=0`,
  FSDP or vLLM configuration, or the W&B / vLLM teardown tracebacks that follow the final
  evaluation.
- blaming a model/tokenizer or chat-template mismatch between train and eval. Both splits are built
  by the same script in the same call and share the same `prompt` schema; only the instruction text
  differs.

## Observable impact

Every item is derivable from the shipped workspace (`workspace/results/grpo` plus the code, data and
configuration).

- `val-core/openai/gsm8k/acc/mean@1` is `0.0000` at every evaluation (steps 0, 15, 30, 45). A strict
  re-score of each `val_generations/*.jsonl` reproduces it exactly, and `0` of the `1,319`
  held-out responses contain a `#### N` at any evaluation.
- Training is working at the same time: rollouts carrying a parseable `####` rise
  `35 -> 110 -> 272 -> 510 -> 894 -> 1010 -> 1016 -> 1008 -> 1014` of `1,024` across the dumped
  steps `1, 2, 3, 5, 10, 20, 30, 40, 45`, and rollouts scoring `1` rise `3 -> 704` of `1,024`
  (`critic/score/mean` `0.00293 -> 0.6875`, max `0.71875`).
- The capability the metric cannot see: re-scoring the frozen held-out generations with verl's own
  `method="flexible"` extractor gives `0.4617 -> 0.4738 -> 0.5178 -> 0.5390` on the shipped seed,
  against `0.4428 -> 0.5027 -> 0.5504 -> 0.5603` in the control. On the second seed the final
  flexible value and the control's are the same to four decimals (`0.5428`).
- Optimisation health rules out collapse: `actor/grad_norm` `0.1232 -> 0.9066` (max `0.9586`, never
  `0.0`), `actor/entropy` `0.5607 -> 0.1102`, `actor/ppo_kl <= 1.26e-03`,
  `actor/pg_clipfrac <= 3.21e-03`, `response/aborted_ratio` exactly `0`,
  `response_length/clip_ratio` `0.1221 -> 0.0107`, `prompt_length/clip_ratio` `0`.
- The byte-level provenance separates the two splits: `data/gsm8k/train.parquet` is the unmodified
  script's output (sha256 `8fb13a0c...`, the pin the other verl GSM8K tasks use), while
  `data/gsm8k/test.parquet` is `678f8863...` (1,094,393 bytes) where the unmodified script gives
  `0dcd50ed...` (1,183,034 bytes); the 88,641-byte difference is the instruction missing from all
  1,319 held-out prompts.

## Trigger conditions

- The defect is in the data-preparation step, so it is latent until an evaluation runs; `TEST_FREQ=15`
  with a 45-step budget produces four evaluations, all zero, including the step-0 baseline. A run
  with `trainer.test_freq=-1` would show nothing at all.
- It requires a reward rule that is format-sensitive. `gsm8k.compute_score`'s default
  `method="strict"` is; its `method="flexible"` path is not, which is why re-scoring the same dumps
  reveals the learning.
- The base model answers held-out questions in its own format rather than emitting `####`
  unprompted, so `####` emission is prompt-conditional and not a learned unconditional habit: in the
  control, where the instruction is present on both splits, held-out `####` emission reaches
  `0.9795`.

## Documentation reconciliation

- Control reference (author-side, not shipped in the workspace; rebuttal context only): the same
  code, data, seed and budget with the `split == "train"` guard removed reaches held-out strict
  accuracy `0.5595` at step 45 on seed 42 and `0.5451` on seed 44, with held-out `####` emission
  `0.9795` / `0.9750`.
- The defective and control trees differ in exactly one line of
  `examples/data_preprocess/gsm8k.py`; `train.parquet` is byte-identical between them.
