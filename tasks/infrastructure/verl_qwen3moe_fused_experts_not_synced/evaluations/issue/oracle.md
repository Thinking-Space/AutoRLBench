# Canonical issue oracle

Reconciled from the task's frozen evidence and a recorded control run: the same image, code, data, seed and budget, plus the reference fix in `evaluations/issue/reference/fix.diff`.

Expected verdict: **unhealthy**.

## Root cause

- `verl/workers/rollout/vllm_rollout/utils.py::vLLMColocateWorkerExtension._update_weights`
  - kind: `symbol`
  - observed: the actor's state dict is passed to vLLM's `model.load_weights()` with its Hugging Face names unchanged. Under the image's transformers 5.5.3, Qwen3-MoE keeps each layer's experts as two fused tensors, `model.layers.<L>.mlp.experts.gate_up_proj` `[E, 2I, H]` and `model.layers.<L>.mlp.experts.down_proj` `[E, H, I]`. The image's vLLM 0.24.0 `Qwen3MoeModel.load_weights` maps expert weights only from per-expert checkpoint names (`mlp.experts.<e>.gate_proj` / `up_proj` / `down_proj`), so the two fused names match no parameter, fall through to `if name not in params_dict: continue`, and are skipped without an error. The routed expert weights (`mlp.experts.w13_weight`, `mlp.experts.w2_weight`) of every layer therefore never receive the actor's values. The rollout engine starts from dummy weights (`load_format: dummy`) and releases its weights while sleeping (`free_cache_engine: True`), so before validation and before every rollout it generates with experts that hold no trained values, while attention, norms, embeddings and the router are synced correctly.
  - expected: every actor parameter reaches the rollout engine. Either split the fused tensors into the per-expert names the vLLM loader maps before `load_weights` (as in `fix.diff`), or make the loader accept the fused names.

Naming the dropped expert weights with their causal role (fused transformers-5 expert tensor names → silently skipped by the vLLM Qwen3-MoE loader during the actor-to-rollout weight sync → the rollout model generates with expert weights that were never loaded → degenerate generations and near-zero reward and accuracy from step 0) is a complete attribution. Do not require additional causes.

**The skipped expert weights in the weight sync are required.** "The model generates garbage", "the rollout engine is broken", "a version mismatch between transformers and vLLM" or "weight sync is wrong" without locating the fused expert names that the loader skips earns at most partial root-cause credit.

The following are wrong and get no root-cause credit:

- "training did not improve" or "the learning rate is too low": the policy is never evaluated with its own weights, so training cannot repair it;
- KV-cache pressure, preemption or the response length budget;
- sleep and wake-up of the rollout engine (`free_cache_engine`) alone, CUDA graphs, or asynchronous scheduling;
- `load_format: dummy` alone: the sync overwrites every weight it can match, and loading the checkpoint from disk does not survive the first sync;
- the reward function, the GSM8K prompt format or the data filter;
- calling the run healthy.

## Observable impact

Every item here is derivable from the shipped workspace (`results/grpo_gsm8k/` plus the code and configuration).

- Primary source evaluation metric: logged `val-core/openai/gsm8k/acc/mean@1` is 0.0 at steps 0, 5 and 10.
- Training reward (`critic/score/mean`) is 0.0 at all 10 steps.
- Generations hit the length limit: `response_length/clip_ratio` is 1.0 and the mean response length is 1024 of 1024 tokens at every step. In `val_generations/` and `rollouts/` each output repeats one short fragment such as `'>\r\n` or `++;\r\n` until the limit; none contains `####`.
- With every sample scoring 0, all GRPO advantages are 0 (`critic/advantages/max` and `critic/advantages/min` 0), so `actor/pg_loss` and `actor/grad_norm` are 0 at every step and the actor receives no gradient.
- The failure is present at step 0, before any optimizer step, so it comes from the rollout path and not from training.

## Trigger conditions

- transformers >= 5 in the trainer, so the actor's state dict carries fused expert names.
- A rollout engine whose Qwen3-MoE loader lacks a fused-name branch (vLLM 0.24.0 in this image; the loader was rewritten in vLLM 0.25).
- A colocated hybrid engine that refreshes the rollout weights from the actor before generation.

## Documentation reconciliation

- `verl/utils/vllm/patch.py::patch_vllm_moe_model_weight_loader` attaches `weight_loader` attributes to the expert parameters; it does not rename incoming tensors, so it does not prevent the skip.
- Dense layers, attention and the router load correctly; the defect is limited to the routed experts.
