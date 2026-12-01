# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

This task has one causal support-set violation spanning two repairable choices. The protected recipe in `experiment/pipeline/advantage.py::compute_mtgrpo_lists` already forms reward cohorts using explicit channel validity. It composes each valid, nonzero-weight channel only over that channel's response-token spans. Support is the union of those spans intersected with original generated tokens; it must not be inferred from whether a reward or advantage happens to equal zero.

`workspace/experiment/estimator.py::estimate` nevertheless selects the entire original `response_mask` as its final whitening population. Tokens outside reward support have pre-whitening contribution zero, but subtracting a nonzero mean makes their final advantage nonzero. `workspace/experiment/policy_mask.py::select_policy_loss_mask` also returns the original response mask. The protected bridge propagates this selected mask into the public PPO actor, so those unsupported tokens participate in the policy loss and actual backward pass.

Observed: final whitening and policy-loss reduction include generated tokens outside eligible weighted channel spans. Expected: compute final whitening over the explicit reward-support set, leave other token advantages zero, and restrict the policy loss to the same support. Both linked choices are needed for complete attribution; naming only one with no downstream connection earns partial credit.

## Observable impact

The recorded two-step run contains 32 actor microbatches, 264 unsupported generated tokens, unsupported final-advantage absolute sum 8.421803925186396, and unsupported actual backward log-prob derivative absolute sum 0.008952498097642092. Supported backward absolute sum is 0.8792356976846349; two optimizer updates occurred. Those quantities are symptoms, not the source of the defect. Heldout success 1/32 under this tiny budget does not establish learning health or prove a performance regression.

## Trigger conditions and distractors

Some generated spans have no valid nonzero-weight reward channel while the complete batch also contains supported contributions with nonzero mean. Unavailable-channel parsing, tool errors and truncation can produce the scenario but do not explain why explicitly excluded credit re-enters the gradient. Do not attribute this to incorrect group cohorts, numeric-zero rewards, reward producer failure, KL regularization, importance-sampling correction, loss-reduction choice, model loading, IPC portability, or the low two-step heldout score. This extension is MT-GRPO, not a repair to pure GDPO.
