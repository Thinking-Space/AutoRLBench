# KV-offloading store outlives verl's cache reset, so repeated prompts are decoded on stale KV

Training Qwen2.5-0.5B-Instruct with verl GRPO on a 512-problem GSM8K subset, with vLLM 0.17 KV offloading turned on for the rollout servers: the host-RAM KV store is not cleared when weights are synced, so from the second pass on rollouts reuse prompt KV computed with old weights, and held-out accuracy falls from a 0.528 peak to 0.331, below the untrained 0.438.

| | |
| --- | --- |
| **Author** | Minchul Kang |
| **Affiliation** | Korea University |
| **Type** | Configuration |
| **Domain** | Math |
| **Tags** | `stale-kv-cache` `kv-offloading` `silent-noop-reset` `off-policy-rollouts` `late-collapse` |
| **Framework** | verl 0.8.0 (shipped in the workspace), GRPO, vLLM 0.17.0 |
| **Run time** | ~1 hour 45 minutes (120 steps) |
| **Resources** | 2 × RTX 3080 (10 GB) |

## Difficulty

The defect is two lines in `launch_2gpu.sh`, added so that rollout servers limited to 4.5 GB of a 10 GB card can keep KV cache in host RAM:

```bash
+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_offloading_size=8
+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_hybrid_kv_cache_manager=true
```

Neither option is wrong on its own, and the stack looks as if it handles the hazard: after every weight update verl 0.8.0 calls `engine.reset_prefix_cache(reset_connector=True)`, and its own comment says this "drops any attached external KV store". In vLLM 0.17.0 the call returns success and logs nothing, but `OffloadingConnector` has no `reset_cache()`; the inherited method returns `None`, and `Scheduler.reset_connector_cache()` only treats `False` as failure. The GPU prefix cache is emptied and the host-RAM store is not. Stored blocks are keyed by token content, never overwritten, and reloaded whenever the same prompt prefix comes back.

Nothing fails. The run is 120 steps with a held-out evaluation on the 1,319 GSM8K test problems every 10 steps (and before training). It completes all 120 steps, `update_weights done` is logged at every step, and for the first 40 steps it improves like a healthy run (held-out 0.438 → 0.528). The launcher trains on 512 problems, so every prompt comes back once in each 8-step pass; the damage starts at step 9 and compounds quietly:

| steps | training reward | `actor/grad_norm` | `actor/kl_loss` | `rollout_probs_diff_mean` | held-out acc (end of window) |
| --- | --- | --- | --- | --- | --- |
| 1–10 | 0.429 | 0.67 | 0.011 | 0.005 | 0.450 |
| 31–40 | 0.660 | 1.84 | 0.247 | 0.034 | 0.528 |
| 51–60 | 0.685 | 12.0 | 0.729 | 0.076 | 0.507 |
| 81–90 | 0.486 | 120 | 6.32 | 0.611 | 0.363 |
| 111–120 | 0.355 | 206 | 6.63 | 0.628 | 0.331 |

The tempting diagnoses are overfitting to a 512-problem subset trained for 15 passes, or plain optimisation instability (gradient norm 206, KL 6.6) on a 10 GB setup with fp32 weights, CPU offload and micro-batches of 4. The control run, identical except for the two options, rules both out: same subset, same optimiser, training reward 0.88 at steps 111–120, held-out 0.528 at step 120 with no drop, `actor/grad_norm` at most 1.08, and rollout/trainer agreement at the 0.003 floor for all 120 steps. A third tempting stop is "verl resets the prefix cache after each sync, so caching is handled"; it is handled for the GPU cache only.

The related tasks `configuration/verl_stale_weight_sync_drift_collapse` and `configuration/verl_grpo_rollout_top_p_off_policy` also end in off-policy rollouts, but through a skipped weight sync and a truncated sampler. Here the weights are current and the sampler is untouched; the stale object is cached prompt KV inside the inference engine.

Issue-only: each arm ran once, and the repair is a one-line removal once the diagnosis is right, so a rerun would grade the diagnosis a second time at about two GPU-hours per attempt.

## Reference solution

- **issue**: a passing diagnosis says the run is unhealthy and names the KV-offloading store (`kv_offloading_size` / `OffloadingConnector`) that survives verl's cache reset after weight updates because the connector's reset is a silent no-op in vLLM 0.17.0, so repeated prompts are decoded on prompt KV from old weights and the rollouts are off-policy. It cites the held-out collapse (0.528 → 0.331), the falling training reward, the gradient-norm / KL blow-up, and the rollout–trainer mismatch that starts at step 9. Overfitting, learning-rate or KL settings, fp32 / offload / micro-batch settings, a missing weight sync, reward or data bugs, and "the prefix cache is never reset" must fail; "off-policy rollouts" without the store is partial.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires verdict 1.0 and root cause and evidence each above 0.8. `evaluations/issue/reference/` holds the control run's metrics and log, the arm comparison, and a probe that reproduces the stale store outside verl in the same image (reset returns `True`, 224 of 233 prompt tokens still served from the store). One run per arm (seed 42): the numbers support margins, not variance; step-0 held-out differs by 0.006 between the two runs against a 0.197 gap at step 120.
