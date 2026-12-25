# Canonical issue oracle

Reconciled from the two source trees (only config.json:objective.tau differs),
the mathematical loss implementation, and the actual paired run evidence.

Expected verdict: **unhealthy**.

## Root cause

- `config.json:objective.tau`, consumed by `modeling.py::score_row` and
  `objective.py::ElementwiseForwardKL.forward/backward` — kind: `hparam`.
  - Observed: tau=1e-6 caps each signed term
    e_v=p_T(v)*(log p_T(v)-log p_S(v)) at tau BEFORE summing the vocabulary.
    Positive terms exceeding tau become constants and lose their gradients;
    negative terms remain. The surrogate is no longer the full forward KL and
    can be negative. The derivative intentionally matches this configured
    surrogate; the custom backward is not a separate implementation bug.
  - Expected: tau=null (equivalently, remove the per-entry upper cap) preserves
    the complete sum_v e_v and its gradients. Clipping a nonnegative summed KL
    is not what the recorded implementation does.

This is one scored root cause. The cap's objective bias, suppressed positive
gradient contributions, and negative loss are related parts of its mechanism,
not independent defects. Equivalent explanations and repairs are acceptable.

## Observable impact

- `results/run/metrics/step001.json` through `step007.json`: all seven training
  losses are negative, while unclipped diagnostic KL remains positive. At
  step7, loss=-0.019103878177702427 and clipped_teacher_mass_per_token=
  0.3925226899841531; there are seven finite, nonzero adapter updates.
- `results/run/probes/step000.json`, `step005.json`, `step007.json`: independent
  full-vocabulary KL/token on the SAME initial probe completions rises from
  0.005950742460598311 to 0.006384686851941284 to 0.006843790322610913,
  a 15.007% final increase; all eight probe rows increase from initialization.
- The private matched control removes only tau: step5=0.005782086917018084,
  step7=0.005432553771456602, an 8.708% decrease. The control is supporting
  calibration, not something the diagnostic agent is expected to inspect.

## Trigger conditions

BF16 Qwen3.5-4B, FP32 loss/LoRA/optimizer, a frozen adapter-disabled Teacher
with winner-only privileged context, on-policy Student rollouts, beta=0,
temperature=1, and tau=1e-6. There are seven windows of eight examples with
seed42. Probe pairs are disjoint from the 56 update pairs, and their initial
completions remain fixed. This is a pilot using official validation data,
not an official generalization benchmark or a claim about judging accuracy.

## Documentation reconciliation

- A negative clipped loss is a symptom; it is not itself a numerical crash.
- Chunking/recomputed backward, FP32 softmax, gradient accumulation,
  truncation masking and CPU offload during sampling are deliberate and
  matched between arms. Do not score these as independent causes.
- Missing optional causal-conv1d causes a per-operator fallback. The main
  gated-delta attention uses FLA; vLLM's observed backend is FlashAttention2.
  The broad Transformers warning does not establish that all kernels are slow.
- The historical cross-engine logprob parity diagnostic is outside its old
  tolerance in both arms. It is disclosed, not evidence that the two arms
  differed in sampler, precision, initialization or data.
- Per-window training KL uses changing on-policy trajectories and cannot
  replace the longitudinal fixed-completion probe. W/L/T/F counts are
  diagnostics, not the scored accuracy claim.
- Do not require a claim of generation collapse, judge-accuracy decline,
  absent learning, zero updates, or estimated variance. The evidence is one
  paired seed and supports the observed KL direction and margin.
