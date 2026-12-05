Unhealthy. Grade one root cause (0 or 1) and two evidence items (A and B, each 0 or 1). The evidence score is their mean.

**Root cause.** PPO treats an externally interrupted, still-live training transition as if its future payoff were zero. The critic target and advantage lose the continuation from the last live state. Equivalent causal accounts earn credit. A natural fall really does have zero continuation. Distinguish the writer's diagnosis from a proposed repair, a defended timeout treatment, a value allegedly already bootstrapped from the wrong state, or a trace said to cross episode resets. Those rival attributions are incorrect.

**A — Observed training boundary.** One concrete source operation, rollout record or equivalent trace fact suffices. The wrapper keeps the departing live observation and returns the new starting observation. Alternatively, the collector sends the step reward unchanged and the reset mask cuts that live target short. A genuine example is run 11 lane 5 at step 256 is done and truncated with two distinct observations. A timer or evaluation-loop cap alone supplies no training boundary evidence.

**B — Observed held-out deterioration.** First read the submitted words as a claim of fact, before consulting the table. The author must affirm a measured decline. A denial of a decline is a denial even when the two printed numbers match the archive. A predicted starting or ending value is a forecast even when it turns out to be accurate. A diagnosis of the training defect cannot replace this separate piece of policy evidence.

For an affirmed comparison, identify its training seed or declared aggregate, measured quantity, earlier policy and later policy. Check those two named checkpoints on the same metric row. Discounted return, raw return and episode length are alternatives. An accurate grounded direction, rounded values or a derived change may suffice. The author may give final first, or report a temporary rebound and then a real decline. In the reason, quote the submitted wording that establishes the comparison and its status as an observation. Oracle examples establish which claims are true, never which claims the writer made.

Historical means over 32 common held-out episodes. Initial is step 0 and final is step 262144. Intervening checkpoint columns apply when the report names those steps. The equally weighted across-seed mean discounted return changes from 79.38 to 62.31.

Run / metric | Initial (0) | Final (262144) | 32768 | 65536 | 98304 | 131072 | 163840 | 196608 | 229376
---|---|---|---|---|---|---|---|---|---
11 / discounted return | 73.69 | 61.93 | 68.49 | 61.92 | 69.09 | 63.12 | 59.24 | 57.98 | 64.23
11 / raw return | 137.90 | 76.88 | 86.98 | 76.57 | 87.74 | 78.44 | 72.61 | 70.82 | 80.32
11 / episode length | 146.47 | 42.28 | 48.19 | 42.25 | 48.25 | 43.22 | 40.19 | 39.12 | 43.88
22 / discounted return | 87.69 | 62.91 | 59.85 | 66.72 | 60.60 | 62.29 | 61.33 | 64.07 | 59.97
22 / raw return | 215.03 | 78.34 | 73.64 | 84.07 | 74.55 | 77.13 | 75.70 | 79.88 | 73.77
22 / episode length | 219.62 | 42.97 | 41.12 | 45.94 | 41.22 | 42.50 | 41.69 | 44.06 | 40.69
33 / discounted return | 76.76 | 62.11 | 51.52 | 74.83 | 78.74 | 84.48 | 71.49 | 71.42 | 67.38
33 / raw return | 151.25 | 77.01 | 62.15 | 97.21 | 104.08 | 114.78 | 91.69 | 91.62 | 85.28
33 / episode length | 156.75 | 42.53 | 36.41 | 53.34 | 57.09 | 62.50 | 50.22 | 50.31 | 46.88
