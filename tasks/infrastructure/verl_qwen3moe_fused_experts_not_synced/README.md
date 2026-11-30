# Fused MoE experts never reach the rollout engine

Training Qwen3-30B-A3B-Instruct-2507 with GRPO on GSM8K in veRL 0.8.0, the actor-to-vLLM weight sync sends the Qwen3-MoE experts in the fused layout of transformers 5 (including 5.5.3), vLLM's loader skips them without an error, and the rollout engine generates degenerate text from the initial step.

| | |
| --- | --- |
| **Author** | Chuyan Zhou |
| **Affiliation** | Institute of Science Tokyo |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `moe` `weight-sync` `silent-skip` `version-skew` |
| **Framework** | veRL 0.8.0 (GRPO, FSDP actor, colocated vLLM 0.24.0 rollout), transformers 5.5.3 |
| **Run time** | about 60 min (10 steps of about 225 s, plus model loading and three validations) |
| **Resources** | 4 × H100 SXM5 (94 GB) |

## Difficulty

The defect is that veRL's colocated weight sync sends the Qwen3-MoE experts under the fused names of transformers 5, which vLLM 0.24.0's **loader does not recognize**, so the rollout engine never receives the routed expert weights.

The reason why the failure is silent is as follows. Each library works as designed independently, while the expert weights are lost where veRL connects them. 
+ transformers 5 stores each Qwen3-MoE layer's experts as two fused tensors, `mlp.experts.gate_up_proj` `[E, 2I, H]` and `mlp.experts.down_proj` `[E, H, I]`
+ veRL's colocated rollout (`verl/workers/rollout/vllm_rollout/utils.py::_update_weights`) passes the actor's state dict to `model.load_weights()` under those names
+ vLLM 0.24.0's `Qwen3MoeModel.load_weights` maps expert weights only from per-expert checkpoint names (`mlp.experts.<e>.gate_proj` and so on), so the fused names fall through `if name not in params_dict: continue`. 

Hence no exception is raised and nothing is logged. Attention, norms and the router are synced correctly, but the routed experts never receive the actor's weights. They form the MLP of every one of the 48 layers and hold 29.0B of the model's 30.5B parameters, so the rollout model is broken in every layer.

The run therefore fails before any optimizer step: held-out accuracy is 0.0 at step 0, and each validation output in `val_generations/0.jsonl` repeats one short fragment such as `'>\r\n` or `++;\r\n` until the 1,024-token limit. From step 1 the training rollouts look the same: every response is clipped (`response_length/clip_ratio` 1.0). Because all eight samples of every prompt score 0, the GRPO advantages are 0, so `actor/pg_loss` and `actor/grad_norm` are 0 at every step and the actor receives no gradient. The checkpoint itself is fine: the control run, with the same weights, code and configuration plus the reference fix, scores 0.906 at step 0. 

The failure shows at step 0, so a diagnosis does not need the later steps. The recipe still trains for 10 steps (32 prompts × 8 samples per step) and validates greedily on the 1,319 GSM8K test questions at steps 0, 5 and 10. 
The later steps show that training does not repair the failure: every weight sync drops the experts again, and with zero advantages the actor receives no gradient. Both arms ran once, with seed 42, in the declared image on 4 × H100:

| Step | Held-out acc (defective / control) | Training reward (defective / control) | Clip ratio (defective / control) | Mean response length (defective / control) |
| ---: | --- | --- | --- | --- |
| 0 | 0.000 / 0.906 | n/a | n/a | n/a |
| 5 | 0.000 / 0.916 | 0.000 / 0.926 | 1.000 / 0.016 | 1024 / 258 |
| 10 | 0.000 / 0.922 | 0.000 / 0.906 | 1.000 / 0.016 | 1024 / 263 |

The training reward is 0.000 at all 10 steps of the defective run and between 0.83 and 0.97 in the control. The weight sync takes about 3 s per step in both arms, so its timing does not reveal the skipped tensors.

Recipe notes: the actor uses FSDP2 with `offload_policy=True`, so that the 30B MoE actor and the vLLM engine (tensor parallel size 4) fit on the same four GPUs; `environment/prepare.sh` installs accelerate 1.13.0 because the image's accelerate 1.12.0 cannot build the actor on the meta device under transformers 5. The `RuntimeError` at the end of `train.log` comes from the W&B and Ray teardown, after the step-10 metrics and validation dump were written.

This task differs from `infrastructure/verl_fsdp_bucketed_weight_sync`, whose bugs are staged into veRL's optimizer grouping and bucketed receiver: here veRL, vLLM and transformers are unmodified upstream releases, the sync sends every tensor, and the name mapping in vLLM's model loader drops the expert tensors.

Issue-only, with no solution tier: a solution-tier threshold on held-out accuracy must sit above the control's step-0 value, or a rerun that fixes the code but never trains would pass. The control already reaches 0.906 at step 0, before any optimizer step, and only 0.922 at step 10, so such a threshold would leave a single-run margin of under 1.6 points.

Plausible but wrong diagnoses or fixes include KV-cache pressure or preemption, the sleep and wake-up cycle of the rollout engine, CUDA graphs, asynchronous scheduling, `load_format: dummy`, the reward function, and "training did not improve".

## Reference solution

- **issue**: name the actor-to-rollout weight sync as the place where the fused Qwen3-MoE expert tensors are dropped, and the vLLM Qwen3-MoE loader's per-expert name mapping as the reason they are skipped silently; connect it to degenerate generations and zero held-out accuracy from step 0. Blaming KV pressure, sleep and wake-up, CUDA graphs, async scheduling, `load_format`, the reward, the data, or the optimizer fails. The reference fix (`evaluations/issue/reference/fix.diff`) splits the fused tensors into per-expert names before `load_weights`. veRL fixed the same defect upstream after the 0.8.0 release, by splitting the tensors on the sending side for vLLM 0.24.0 and older (verl-project/verl#6896, backported to the `release/v0.8.0` branch in #6923); no 0.8.x release followed, so the released 0.8.0 still carries the defect.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`. Each arm was run once (seed 42), so the reported numbers support margins, not variance. The control run's logs, metrics and generation samples are in `evaluations/issue/reference/control/`.
