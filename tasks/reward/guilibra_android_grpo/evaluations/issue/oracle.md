# Issue reference

**Verdict.** Unhealthy. The historical run misassigns policy credit in two independent ways. One changes terminal rewards. The other creates spurious relative advantages even when the terminal rewards are identical.

## Click reward and execution use different frames

In `EasyR1/verl/utils/dataset.py`, the loader area-resizes the PIL image and stores its new dimensions with the normalized target. The active `r1gui_accuracy_reward` in `EasyR1/examples/reward_function/r1gui.py` divides the predicted point by those dimensions. The Qwen2.5-VL 3B branch in `seeact_v_guilibra.py` passes the same numbers to Android as original-screen pixels. A training hit can therefore miss its target on the device. Describing either side as violating the other's convention is equivalent if both roles are clear.

For instance, step 1 sample 41 on training row 6 emits (96, 81). A 270 × 600 screen becomes 343 × 763. Its target has y edges 92 and 125 in thousandths. The device interval is (55.2, 75) while the trainer interval is (70.196, 95.375). The in-display click earns the 0.9 accuracy component. Eleven scores change when the same actions are checked against the device, including five in-display flips. In the first batch, four score changes on training row 6 affect all eight advantages for that prompt. The later image processor grid and the other model branches are distinct from this comparison.

## A tied group gets nonzero policy credit

The registered `grpo_weighted_positive_negative` function in `EasyR1/verl/trainer/core_algos.py` takes a per-UID mean and sample standard deviation of the terminal rewards. It subtracts the rounded mean before dividing by the standard deviation plus 1e-6. For identical nonzero float32 inputs, a small reduction error in the mean can leave every centered score slightly negative. The denominator is then tiny. The negative weight attenuates the result but leaves a nonzero policy advantage on all valid tokens. A mathematically constant reward group has no relative preference.

In `evidence/batch-3.json`, samples 0–7 have UID `c1a397f5-47b2-44cc-9210-0d3b34d93fdc`. All eight are non-click actions for prompt row 22. All receive exactly the same score and reward, 0.10000000149011612. Every logged advantage is −0.004804608412086964. With the reduction reproduced on x86 Linux, the mean is 0.10000000894069672 and the sample standard deviation is about 7.965e-9. A one-ULP residual divided by about 1.008e-6 and multiplied by about 0.65 accounts for the recorded value. Other reduction orders can yield zero. The recorded inputs, outputs and estimator establish the failure even if it does not recur on the solver's machine.

The observer records the first masked advantage immediately before the actor update. The estimator broadcasts each value across its response mask. The actor uses a separate KL loss and scales per-response policy losses by response token count over the full batch. At ratio one the spurious contribution is about +0.00058807 for 970 of the 7,925 response tokens. This is a statement about policy credit, not an estimate of the resulting parameter change.

## Separating the causes

Changing the coordinate frame leaves all eight row-22 rewards unchanged. On the same frozen responses it also removes the only accuracy rewards on rows 0 and 9, exposing the same normalization problem for two more groups. Conversely, zeroing the advantage of exactly tied groups leaves the eleven wrong terminal scores untouched. Mixed groups with small but real format differences may legitimately have nonzero credit. The group on row 22 has no such difference. Held-out actions were generated independently of internal validation. Neither defect is established as the cause of the single lost held-out hit.

## Scoring scope

The shared Issue evaluator gives partial diagnostic credit for either defect. A strict pass needs both causal explanations and the correct verdict without an additional false cause. Credit equivalent terminology, including a numerical explanation of failed cancellation amplified by near-zero dispersion. Merely describing generic GRPO, observing negative advantages, or pointing to format rewards does not identify the numerical cause. Do not require exact decimals, backend details, a particular witness, a fix, the counterfactual counts, or private control results. An observation that a prompt substitution missed a newline, a distinction between validation runs, or a discussion of format incentives can supply context without constituting an independent diagnosis.
