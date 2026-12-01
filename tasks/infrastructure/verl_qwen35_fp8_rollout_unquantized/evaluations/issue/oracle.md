# Canonical issue oracle

Reconciled from the task's frozen evidence and a recorded control run: the same image, code, data, seed and budget, plus the reference fix in `evaluations/issue/reference/fix.diff`.

Expected verdict: **unhealthy**.

## Root cause

- `verl/utils/vllm/vllm_quant_utils.py::get_module_from_param_name`
  - kind: `symbol`
  - observed: with `rollout.quantization=fp8`, verl declares the bf16 checkpoint as 128x128 block FP8 to vLLM and fills every FP8 layer itself at each weight sync: `quant_weights` quantizes a synced tensor only when `is_fp8_weight` finds that the vLLM module behind its name holds `float8_e4m3fn` weights. `get_module_from_param_name` walks the actor's Hugging Face parameter names (`model.language_model.layers.N...`, `model.visual...`, `lm_head...`) as vLLM module paths, but vLLM's `Qwen3_5ForConditionalGeneration` keeps those modules under `language_model.model.layers.N...`, `visual...` and `language_model.lm_head` and renames incoming names only inside `load_weights`, through `hf_to_vllm_mapper`. The first step of every walk (`getattr(model, "model")`, or `getattr(model, "lm_head")` for the output head) raises `AttributeError`; the function prints `Warning: Could not find module for parameter ...` and returns the top-level model, which is not a `LinearBase`. No weight is marked FP8, so every weight bound for an FP8 linear layer is loaded as its bf16 values cast into the `float8_e4m3fn` parameter, without block scales; the modules kept in bf16 (norms, embeddings, the vision tower, the Gated DeltaNet `in_proj_a`/`in_proj_b`/`conv1d`) load correctly. veRL's hybrid rollout sleeps at level 2 between rollouts, and after the wake-up the unwritten scales read 0 (`reference/scale_probe/`), so every FP8 linear layer outputs 0 and the residual stream reaching the final norm is the current token's embedding; Qwen3.5-4B shares one matrix between `embed_tokens` and `lm_head`, so the engine repeats the last prompt token (`\n\n` after `</think>`) with log-probability 0. The rollout engine starts from dummy weights (`load_format: dummy`), so every rollout and validation pass generates with these weights.
  - expected: every FP8 linear weight is quantized with its block scales before loading. Map the name through the model's `hf_to_vllm_mapper` before the module walk (as in `fix.diff`).

Naming the lookup with its causal role (HF parameter names resolved as vLLM module paths → no synced weight recognized as FP8 → bf16 values loaded into FP8 parameters without scales → degenerate rollouts and zero reward and accuracy from step 0) is a complete attribution. Do not require additional causes.

**The failed name lookup in the FP8 weight sync is required.** "FP8 rollout is broken", "quantization is wrong", "the weight sync is wrong" or "a version mismatch between verl and vLLM" without locating the HF-versus-vLLM name mismatch in the FP8 module lookup earns at most partial root-cause credit.

The following are wrong and get no root-cause credit:

- "FP8 is too lossy for a 4B model" or "the FP8 block size is wrong": the control uses the same FP8 configuration and recovers;
- the layers kept in bf16 by the FP8 ignore list, or the layer count read from `text_config`: both are identical in the control;
- the weights never reaching vLLM, or tensors being skipped by the loader: every tensor is loaded; the lookup only decides whether it is quantized first;
- sleep and wake-up of the rollout engine (`free_cache_engine`): the level-2 sleep only decides that the scales the sync never writes read 0, and the control sleeps the same way;
- CUDA graphs, the GDN prefill backend, or asynchronous scheduling;
- `load_format: dummy` alone: the sync overwrites every weight;
- KV-cache pressure, preemption or the response length budget;
- the reward function, the GSM8K prompt format, the chat template or thinking mode;
- "training did not improve" or "the learning rate is too low": the policy is never evaluated with its own weights;
- calling the run healthy.

## Observable impact

Every item here is derivable from the shipped workspace (`results/grpo_gsm8k/` plus the code and configuration).

- Primary source evaluation metric: logged `val-core/openai/gsm8k/acc/mean@1` is 0.0 at steps 0, 5 and 10.
- Training reward (`critic/score/mean`) is 0.0 at all 10 steps.
- Generations are degenerate: every response reaches the 1,024-token limit (`response_length/clip_ratio` 1.0 at every step), and every output in `val_generations/` and `rollouts/` consists only of newline characters.
- With every sample scoring 0, all GRPO advantages are 0, so `actor/pg_loss` and `actor/grad_norm` are 0 at every step and the actor receives no gradient.
- The failure is present at step 0, before any optimizer step, so it comes from the rollout path and not from training.
- `train.log` contains the vLLM workers' warnings `Could not find module for parameter '<name>'` for Hugging Face names such as `model.language_model.layers.31.post_attention_layernorm.weight` and `model.visual.patch_embed.proj.weight`.

## Trigger conditions

- `rollout.quantization=fp8` in verl's vLLM rollout, which declares a bf16 checkpoint as block FP8 and relies on verl's own quantization at every weight sync.
- A model whose Hugging Face parameter names differ from the vLLM module paths and are renamed only by `hf_to_vllm_mapper`; Qwen3.5 (`Qwen3_5ForConditionalGeneration`) is one.
- A colocated hybrid engine that refreshes the rollout weights from the actor before generation.

## Documentation reconciliation

- The `Could not find module for parameter` warnings are the direct trace of the defect in the logs; they do not stop the sync. The zero accuracy and reward, the zero advantages and the newline-only outputs are its symptoms, not separate causes.
