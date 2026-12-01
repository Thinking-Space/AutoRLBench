# Canonical solution oracle

## Root cause

The reward recipe assigns each generated token explicit support from valid, nonzero-weight reward channels. When some tokens lack support and the batch mean is nonzero, whitening over the entire response mask turns their zero contributions into nonzero advantages. The actor then includes these tokens in its policy loss because it uses the same response mask.

## Required repair

- `experiment/estimator.py` must compute the whitening statistics over explicit support, including eligible contributions that happen to equal zero. It must return zero advantage for every token outside support.
- `experiment/policy_mask.py` must select the same support in the original response-token coordinates for the PPO reduction. Unsupported tokens then have zero actual backward derivative.

The two files under `experiment/` implement the reference repair. The verifier checks the adapters' behavior and accepts equivalent implementations.

## Calibration

The frozen buggy run recorded a sum of 0.008952498097642092 for the absolute backward log-probability derivatives on unsupported tokens. The separate calibration used one two-step run per arm with the same model, data, seed and budget. The control recorded zero unsupported derivative in both updates.

`correct_completed_objective_updates_fraction` is the number of independently accepted optimizer updates divided by two. Both buggy updates failed and both control updates passed. Their final scores of 0 and 1 leave margins of 0.75 below and 0.25 above the 0.75 threshold. Passing also requires all 25 separate adapter cases. These runs establish the mechanism for this seed and budget.

The two metric histories preserve the observations from each training step. [Buggy run](curves/solution-20261130-06/buggy_metrics.jsonl) · [Control run](curves/solution-20261130-06/fixed_metrics.jsonl)

The archived grades record the verifier used during calibration. A later Linux CPU replay used the final grading sandbox and reproduced both scores. [Calibration summary](../../issue/verifier/provenance/calibration/solution-20261130-06/summary.json) · [Final verification](../../issue/verifier/provenance/provenance.json)
