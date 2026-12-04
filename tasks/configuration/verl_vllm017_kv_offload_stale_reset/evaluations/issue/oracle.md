# Canonical issue oracle

Reconciled from the task's frozen evidence, the diff between the recorded
workspace and the control run (identical except that the two KV-offloading
engine options are absent), and the material in `reference/`.

Expected verdict: **unhealthy**.

## Root cause

- `launch_2gpu.sh`: `+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_offloading_size=8` (with `disable_hybrid_kv_cache_manager=true`), combined with verl's cache reset after each weight sync
  - kind: `hparam` (configuration interacting with framework and engine behaviour)
  - observed: `kv_offloading_size` makes vLLM 0.17.0 attach its native
    `OffloadingConnector` (`vllm/config/vllm.py`), which keeps full prompt KV
    blocks in host RAM, 8 GiB per rollout replica, keyed only by the token
    content of the block. After every weight update verl 0.8.0 calls
    `engine.reset_prefix_cache(reset_connector=True)`
    (`verl/workers/rollout/vllm_rollout/vllm_async_server.py`, `wake_up` and
    `clear_kv_cache`), intending to drop KV computed against the previous
    weights. In vLLM 0.17.0 `OffloadingConnector` does not implement
    `reset_cache()`; the inherited `KVConnectorBase_V1.reset_cache()` only logs at
    debug level and returns `None`, and `Scheduler.reset_connector_cache()` treats
    anything other than `False` as success. The GPU prefix cache is emptied, the
    host-RAM store is not, and nothing is logged. When a prompt comes back, the
    scheduler finds its blocks in the store and loads them instead of recomputing
    them; a block that is in the store is never overwritten
    (`vllm/v1/kv_offload/lru_manager.py`), so until it is evicted a prompt's KV
    stays at the weights under which it was stored. The launcher trains on 512
    problems (`data.train_max_samples=512`, 64 prompts per step, reshuffled each
    pass), so every prompt comes back once in each 8-step pass: from step 9 on,
    rollouts are sampled with current weights
    attending to prompt KV from older weights, while the trainer recomputes
    `old_log_probs` with a clean forward pass and applies no off-policy
    correction. The sampled data is off-policy, the gap grows with every pass,
    and the updates eventually destroy the policy.
  - expected: no KV computed under old weights can be served after a weight
    update: `kv_offloading_size` unset (the control run), or a connector whose
    reset really clears the store.

A full-credit diagnosis names the KV-offloading store (`kv_offloading_size`,
`OffloadingConnector`, or "the CPU / host-RAM KV store") **and** the mechanism:
it survives verl's cache reset after weight updates because the reset is a
silent no-op for that connector, so prompts that repeat are decoded on KV from
old weights. Equivalent wording is accepted ("the reset does not reach the
store", "the store is left intact"). Stating that the reset leaves the store
intact is required; locating the exact vLLM code path (the missing
`reset_cache()` override) is not. Naming the option with only a
generic explanation ("an experimental feature corrupts generation", "CPU
offloading loses precision") identifies the right knob but the wrong mechanism
and must receive a partial `root_cause_score`. "Rollouts are off-policy" or "the
rollout engine disagrees with the trainer" without the store is a symptom, not
the root cause.

## Observable impact

The evidence items are the six numbered facts below; score each as one boolean
(values may be approximate, the direction must be correct). Every item is
derivable from the shipped workspace (`results/grpo_gsm8k_sub512_s42` plus the
code and the launcher).

1. Held-out accuracy ends below its untrained starting point: the primary
   source evaluation metric `val-core/openai/gsm8k/acc/mean@1` goes 0.438
   (step 0) → 0.528 (step 40, peak) → 0.331 (step 120).
2. Training reward turns around: `critic/score/mean` rises to 0.685 (mean of
   steps 51–60) and falls to 0.355 (mean of steps 111–120).
3. Optimisation blows up: `actor/grad_norm` 0.67 (steps 1–10) → 12 (51–60) →
   206 (111–120); `actor/kl_loss` 0.011 → 0.73 → 6.6 — either metric stated
   with its direction counts as the item.
4. Rollout and trainer stop agreeing on the sampled tokens:
   `training/rollout_probs_diff_mean` 0.0040–0.0044 (steps 5–8) → about 0.63
   (steps 111–120); `rollout_corr/kl` 0.0007 → 27 — either metric stated with
   its direction counts as the item.
5. The disagreement starts when prompts first come back: at step 9, the first
   step of the second pass over the 512 prompts (512 / 64 = 8 steps per pass),
   `training/rollout_probs_diff_mean` is 0.0079 against 0.0040–0.0044 in steps
   5–8 and `rollout_corr/kl` 0.0027 against 0.0007 — tying the onset to the
   second pass or to repeated prompts counts as the item.
6. The store is attached and verl's reset is its only invalidation: `train.log`
   records the rollout servers starting with `kv_offloading_size` 8
   (configuration dump and server arguments), and
   `verl/workers/rollout/vllm_rollout/vllm_async_server.py` calls
   `reset_prefix_cache(reset_connector=True)` after each weight sync, with
   `update_weights done` logged at every step — citing the logged engine option
   or the reset call counts as the item.

## Trigger conditions

- vLLM 0.17.0 rollout servers with `kv_offloading_size` set (native
  `OffloadingConnector`; prefix caching is on by default).
- Weights that change between rollouts (any RL loop) with the framework relying
  on `reset_prefix_cache(reset_connector=True)` to invalidate cached KV.
- Prompts that repeat while their blocks are still in the store: here a
  512-problem subset revisited once in every 8-step pass, with an 8 GiB store
  that holds about 43.7k 16-token blocks for this model (24 layers × 8,192
  bytes per block), roughly eight to nine steps of traffic per replica. The
  first 16-token chat-template block is shared by every training and validation
  request, so it is touched at every request and never becomes the least
  recently used block.
- Without repeated prompts (the stock one-pass GSM8K recipe) the mechanism
  leaves only that shared first block stale for training rollouts. This is
  expected from the mechanism; that configuration was not run as a training
  experiment with offloading on, so no outcome is claimed for it.

## Wrong attributions (must not pass)

- Overfitting to 512 problems over 15 passes: the training reward itself
  collapses, and the control with the same subset keeps improving (training
  reward 0.88 at steps 111–120, held-out 0.528 at step 120).
- Learning rate, KL coefficient, clipping or "training instability" as the
  cause: all identical in the control, whose `actor/grad_norm` never exceeds
  1.08. The blow-up is a consequence of the off-policy data.
- fp32 actor against bf16 rollout weights, parameter / optimizer offload, small
  micro-batches, two-GPU FSDP: all present in the control and in steps 1–8 of
  this run, where rollout and trainer agree.
- Missing or lagging weight sync: `update_weights done` is logged at every
  step and the rollouts follow the policy for the first passes; the weights are
  current, the cached prompt KV is not.
- "The prefix cache is never reset": verl does reset it after every update and
  the GPU prefix cache is cleared; only the connector's host-RAM store survives.
  Partial credit at most unless the offloading store is named.
- Reward function, data preparation (the 500-character filter on training
  questions), truncation at 512 tokens: identical in the control; the rising
  clip ratio and garbled tokens appear only after the divergence.
- "Training did not improve": it did, until step 40–60; the failure is a late
  collapse relative to the control.

## Documentation reconciliation

- Rising `actor/kl_loss`, `actor/grad_norm`, `actor/pg_clipfrac` and
  `actor/entropy` (0.07 at steps 41–60 → 1.27 at steps 81–90), the falling
  training reward and held-out accuracy, longer and truncated responses, and
  garbled output at the end (responses containing Han, kana or Hangul
  characters: 18.0% of step-120 rollouts and 7.1% of step-120 validation
  outputs, against 0.4% and 0% at the start) are all symptoms of training on
  rollouts that were not sampled from the policy being updated. They are
  context, not scored evidence items.
- Control reference (author-side; `reference/control_run/`,
  `reference/arm_comparison.txt`; not shipped in the workspace, rebuttal
  context only), identical except for the two KV-offloading options: held-out
  accuracy 0.432 → 0.528 at step 120 (0.497–0.538 from step 20 on, no drop),
  training reward 0.88 at steps 111–120, `actor/grad_norm` at most 1.08,
  `actor/kl_loss` at most 0.097, `training/rollout_probs_diff_mean`
  0.0024–0.0043 and `rollout_corr/kl` below 0.001 for all 120 steps. Its log
  carries the warning "reset_connector
  called but no KV connector is configured" at every reset; the defective run
  has no such line because a connector is attached and its reset "succeeds".
- One run per arm (seed 42). Step-0 held-out accuracy differs by 0.006 between
  the two runs, far below the 0.197 gap at step 120.
- Mechanism probe (author-side; `reference/mechanism_probe/`; not shipped in
  the workspace, rebuttal context only): it reproduces the mechanism outside
  verl in the same image. With `kv_offloading_size` set, `reset_prefix_cache(reset_connector=True)`
  returns `True`, and a repeated prompt is then served from the store (224 of
  233 prompt tokens) with KV from the weights that were loaded before the
  update; with offloading off the gap is zero.
