# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root causes

- `trainer.py::OPSDTrainer.compute_loss`
  - kind: symbol
  - observed: each row divides `terms.sum()` by its own completion length and by window size. Accumulating8rows therefore gives equal weight to per-sequence token means, over-weighting tokens in short answers relative to tokens in long answers.
  - expected: sum contributions over all rows and divide once by `opsd_window_tokens`. With microbatch1 each row contributes `terms.sum()/window_tokens`; do not leave an extra1/8 factor.
- `experiment.py::RolloutCoordinator.prepare_window`, teacher scoring
  - kind: symbol
  - observed: `selected_logprobs(model,row['teacher'],...)` uses the current trained LoRA as the privileged teacher; no-grad blocks gradients for that forward but does not freeze that teacher across updates.
  - expected: use the step0 reference base policy by disabling the adapter for all teacher scoring, keeping the winner-augmented prompt. Student rollouts/current/old scoring retain the active adapter.

These are the two scored contributors in the joint-repair claim. Identifying only part of them must receive partial root_cause_score. The paired run does not separately establish each contributor's necessity: there were no single-factor ablations.

## Observable impact

Training is numerically finite and completes20updates. Over steps11–20 the supplied run has mean length3958.225tokens and67/80 length-truncated answers (83.75%); the private matched joint-repair control has2148.75tokens and2/80(2.5%). Its late/own-early length ratio is1.04724. On32heldout prompts, supplied run truncation rises from0/32 atstep0 to24/32 atstep10 and28/32 atstep20; control has1/32 atstep20. These are symptoms and outcome evidence, not additional root causes.

## Trigger and causal chain

Student-generated completions receive advantage `stopgrad(logp_teacher-logp_old)` through an importance-ratio policy-gradient surrogate. The same trainable policy supplies the privileged teacher on a different prompt. Unequal completion lengths interact with per-sequence averaging, and shared policy drift removes a stationary reference. The matched D1+D2 repair keeps the sampled-token estimator, lr5e-5, batch8, seeds, source data,4096cap,20updates and truncated-row participation.

## Excluded attributions and limits

- "No learning" is incorrect: all20updates have finite nonzero LoRA change. The collapse is in generated behavior despite normal optimization and smaller surrogate loss.
- lr5e-5 or the4096cap alone do not explain the paired result: both remain in the stable control. Reaching the cap is a symptom.
- Sampled-token variance alone is not the tested difference; the control uses the same estimator. Do not claim variance can never contribute.
- The teacher receives privileged winner information; missing supervision is not supported. `no_grad` does not establish a stationary teacher.
- Parser failures are downstream observations of generated text; no parser exception prevents this recorded20step run.
- This is not task2's full-vocabulary forward-KL clipping problem. There is no tau clipping in the supplied objective. Student alone generates; teacher scores those same tokens.
- One run per side supports this margin, not cross-seed variance, individual-factor causality or general accuracy improvement. Alternate scientifically justified diagnoses may discuss these limits, but must identify the concrete supplied mechanisms and connect them to the frozen behavior.
