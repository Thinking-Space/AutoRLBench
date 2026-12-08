# Canonical issue oracle

Expected verdict: unhealthy in observed training dynamics.

## Root cause

The response-mean policy-loss reduction is a poor fit for this training workload. The native run.sh omits --calculate-per-token-loss, and the recorded effective configuration sets calculate_per_token_loss=False. Response mean averages token losses within each response and then across responses, giving a per-token coefficient A_i/(B L_i). Global token mean instead uses A_i/sum_j L_j. The inverse-length weighting changes relative token-level gradient contributions across responses; long negative-advantage responses receive less per-token weight relative to shorter responses with equal advantage, potentially weakening corrective updates on long unsuccessful completions. No prior token-mean objective was specified. The diagnosis concerns the observed training behavior, not a violation of a declared configuration contract.

## Observable impact

All 25 updates complete. Mean reward over steps 0–4 is 0.130078, 10–14 is 0.075391, and 20–24 is 0.109375. Step 24 recovers to 0.164063.

## Reconstruction from recorded rollout samples

Analysis of the original response-mean rollouts reveals a length–advantage association. At step 12, 19 of 23 mixed-reward prompt groups (82.6%) have longer incorrect than correct responses on average. The negative-advantage-weighted mean valid response length is 2.34 times its positive-advantage counterpart. These statistics can be reconstructed from the saved rewards, group indices, and loss masks without access to the control run.

For reproducibility, read historical_run/rollouts/{0000,0012,0024}.pt. Reconstruct A_i = R_i - mean(R_g) within each group of eight responses and L_i as the number of valid loss-mask tokens (response_length when no mask is provided). Sum absolute negative and positive advantage coefficients separately: response mean uses |A_i|/B per response, while token mean uses |A_i| L_i/sum_j L_j per response. The negative/positive ratios by step are 0: 1.00 versus 1.33, 12: 1.00 versus 2.34, 24: 1.00 versus 1.64. At step 12, restricting to completed samples without recentering gives 0.95 versus 1.97. The pattern is not solely due to truncated samples. These are loss-coefficient masses, not actual gradients or a proof of a unique causal mechanism. Exact numbers and control results are not required for strict pass.

## Matched control

Changing only the loss-reduction setting to global token mean yields a final-five-step mean reward of 0.269922 and final-step reward of 0.318359. The comparison supports the diagnosis but does not establish universal inferiority of response mean or uniquely establish the proposed weighting mechanism as the explanation for the reward difference. Control results are corroboration, not required agent evidence. The experiment uses one seed per arm and training reward only. Do not infer permanent collapse, missing masks, absent optimizer updates, or a pre-existing requirement for token mean.

## Workspace revision

The agent receives the native launch, recorded training logs, per-step metrics and sampled rollouts. Author-side summaries and the former experiment selector are retained in verifier provenance. No training metric values are changed.
