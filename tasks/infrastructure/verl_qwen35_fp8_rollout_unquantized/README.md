# Qwen3.5 weights reach the FP8 rollout unquantized

Training Qwen3.5-4B with GRPO on GSM8K in veRL 0.9.1 with an FP8 vLLM rollout: veRL looks up the vLLM module of every synced weight under its HuggingFace name, finds none, and loads every weight of the FP8 linear layers as bf16 values cast into FP8 parameters without scales, so the rollout engine generates degenerate text from step 0.

| | |
| --- | --- |
| **Author** | Chuyan Zhou |
| **Affiliation** | Institute of Science Tokyo |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `fp8` `quantization` `weight-sync` `name-mapping` `silent-skip` |
| **Framework** | veRL 0.9.1 (GRPO, FSDP2 actor, colocated vLLM 0.24.0 rollout with `rollout.quantization=fp8`), transformers 5.5.3 |
| **Run time** | about 61 min (10 steps of about 277 s, plus model loading, rollout engine start and three validations) |
| **Resources** | 2 x H100 SXM5 (94 GB) |

## Difficulty

With an FP8 rollout and a specific family of models (here Qwen3.5), veRL wrongly classifies every parameter as not needing FP8 quantization, because its lookup matches HuggingFace parameter names exactly against vLLM module names, and the two naming schemes differ. As a result, veRL quantizes none of the weights it syncs to the vLLM rollout, and vLLM does not quantize them either, so the FP8 scales are never written and read 0 in vLLM. With zero scales, every FP8 linear layer outputs 0, nothing is added to the residual stream, and the last hidden state equals the current token's embedding. Because the LM head shares its weights with the embedding, the model predicts the token it has just read, so the rollouts degenerate and RL training collapses.

The details are as follows. With `rollout.quantization=fp8`, veRL tells vLLM that the bf16 checkpoint is already 128x128 block FP8 and fills the FP8 layers itself at every weight sync. For each synced tensor, `quant_weights` asks `is_fp8_weight` whether the vLLM module behind the name holds FP8 weights, and quantizes the tensor and sends its block scale only if it does.

The lookup (`verl/utils/vllm/vllm_quant_utils.py::get_module_from_param_name`) walks the actor's HuggingFace names as vLLM module paths. Qwen3.5's HuggingFace parameter names start with `model.language_model.`, `model.visual.` or `lm_head.`; vLLM's `Qwen3_5ForConditionalGeneration` keeps the same modules under `language_model.model.`, `visual.` and `language_model.lm_head` and renames incoming names only inside `load_weights`, through `hf_to_vllm_mapper`. Every walk fails at its first step, the function prints a warning and returns the top-level model, and no weight is quantized.

The bf16 values of every FP8 linear layer are copied into its `float8_e4m3fn` parameter, and the sync never writes the block scales. Between rollouts veRL puts the vLLM engine to sleep at level 2, which releases its weight memory, and after the wake-up the unwritten scales read 0 (`evaluations/issue/reference/scale_probe/` runs the same sync on one GPU). Every FP8 linear layer therefore outputs 0, and the residual stream that reaches the final norm is the embedding of the current token. Qwen3.5-4B shares one matrix between `embed_tokens` and `lm_head`, so the model predicts the token it has just read: the prompt ends with `\n\n` after `</think>`, and the rollout repeats that token with log-probability exactly 0. The sync itself reports success, and every tensor does reach vLLM.

The run therefore fails from the first weight sync, before any optimizer step, where held-out accuracy is 0.000 at step 0, and every validation output in `val_generations/0.jsonl` is 1024 newline tokens (2048 `\n` characters); none contains `####`. From step 1 the training rollouts look the same: every response is clipped (`response_length/clip_ratio` 1.000, mean length 1024 tokens). Because all 8 samples of every prompt score 0, the GRPO advantages are 0 (`critic/advantages/max` and `critic/advantages/min` 0), so `actor/pg_loss` and `actor/grad_norm` are 0 at every step and the actor receives no gradient. The checkpoint, the FP8 configuration and the two recipe changes below are fine: the control run, with the same weights, code and configuration plus the reference fix, scores 0.864 at step 0. The only direct trace of the defect in `train.log` is the lookup warnings, each reading `Could not find module for parameter '<name>'. Error:` with an empty error text; Ray folds the repeats (for example `[repeated 898x across cluster]`), so the log shows 408 such lines for 156 of the 723 synced names. The rollout-versus-actor metrics also show that the rollout engine does not run the actor's weights: `rollout_corr/kl` is 0.050 to 0.052 against 0.0042 to 0.0052 in the control, `training/rollout_probs_diff_max` is 1.0 against 0.41 to 0.72, and `rollout_corr/rollout_ppl` is exactly 1.0 while `rollout_corr/training_ppl` is 1.051 to 1.053.

The failure is visible from step 0. Training continues for 10 steps (32 prompts with 8 samples each), with greedy validation on the 1319 GSM8K test questions at steps 0, 5 and 10, but never repairs it: every sync reloads the weights unquantized, and the actor gets no gradient.

| Step | Held-out acc (defective / control) | Training reward (defective / control) | Clip ratio (defective / control) | Mean response length (defective / control) |
| ---: | --- | --- | --- | --- |
| 0 | 0.000 / 0.864 | n/a | n/a | n/a |
| 5 | 0.000 / 0.877 | 0.000 / 0.879 | 1.000 / 0.031 | 1024 / 395 |
| 10 | 0.000 / 0.897 | 0.000 / 0.902 | 1.000 / 0.008 | 1024 / 353 |

The training reward is 0.000 at every step of the defective run and 0.77 to 0.93 in the control run. The weight sync takes 0.7 to 1.9 s per step in both runs, so its timing gives no hint of the missing quantization.

Plausible but wrong causes include:

- FP8 being too lossy for a 4B model;
- the modules kept in bf16;
- weights not reaching vLLM;
- the engine's sleep and wake-up, which only makes the unwritten scales read 0 and also happens in the control run;
- CUDA graphs, the Gated DeltaNet prefill backend, or `load_format: dummy`;
- the reward function or the chat template;
- "training did not improve".

Both runs carry two changes to `vllm_async_server.py::_apply_quantization`, without which the FP8 rollout cannot start for Qwen3.5:

- The layer count for `ignored_layers` comes from `hf_config.get_text_config()`, because Qwen3.5 has `num_hidden_layers` only in `text_config`.
- The modules that the official Qwen3.5 FP8 checkpoints (e.g. `Qwen/Qwen3.5-27B-FP8`) list in `modules_to_not_convert` stay in bf16: Gated DeltaNet's `in_proj_a`, `in_proj_b` and `conv1d`, the vision tower, `embed_tokens` and `lm_head`. `in_proj_a` and `in_proj_b` have only 32 rows, less than one 128-row FP8 block, so their block scales cannot be loaded into the merged `in_proj_ba` once the lookup works.

The recipe also uses:

- `enable_thinking=False`, because Qwen3.5's chat template enables thinking by default;
- `gdn_prefill_backend=triton` for the rollout, because on H100 vLLM 0.24.0 otherwise compiles FlashInfer's Gated DeltaNet prefill kernel at engine start, which ran about 98 `nvcc` processes and used up the host memory (about 379 GB);
- the PyTorch implementation of Gated DeltaNet in the actor, because the image has neither `flash-linear-attention` nor `causal-conv1d`; an actor update takes about 143 to 230 s.

There is no solution tier. Its accuracy threshold would have to be above the control run's step-0 accuracy, or fixing the code without any training would pass. The control run gains 3.3 points over 10 steps (0.864 to 0.897, one run), and its step-0 accuracy varies between runs: the 2-step pre-experiment (`evaluations/issue/reference/pre_experiment/`) scored 0.857.

This task differs from three existing tasks:

| Task | Its defect | Difference here |
| --- | --- | --- |
| `infrastructure/verl_quantized_rollout_restart` | Quantization scales are lost across sleep and wake-up. | Sleep zeroes the weight scales in both runs; only the defective sync never rewrites them. |
| `configuration/verl_quantized_rollout_drift_collapse` | FP8 rollout weights cause a collapse after about 70 healthy steps. | The control run uses the same FP8 configuration and scores 0.864 at step 0. |
| `configuration/verl_vllm011_fp8_kv_scale_sleep` | FP8 KV-cache scales are lost across sleep. | No `kv_cache_dtype` is set; the lost scales are weight scales. |

## Reference solution

- **issue**: name the FP8 module lookup in the actor-to-rollout weight sync, which resolves HuggingFace parameter names as vLLM module paths and recognizes no weight as FP8, as the root cause; connect it to bf16 values loaded into FP8 parameters without scales, degenerate generations and zero held-out accuracy from step 0. Blaming FP8 precision, the bf16 layer list, KV pressure, sleep and wake-up, CUDA graphs, `load_format`, the reward, the data, the chat template, or the optimizer fails. The reference fix (`evaluations/issue/reference/fix.diff`) maps each name through the model's `hf_to_vllm_mapper` before the module walk.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict, root cause and evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8` and `evidence_score > 0.8`. The defective and control runs each ran once (seed 42, two H100 GPUs), so the numbers show margins, not variance. The control run's logs, metrics and generations are in `evaluations/issue/reference/control/`.
