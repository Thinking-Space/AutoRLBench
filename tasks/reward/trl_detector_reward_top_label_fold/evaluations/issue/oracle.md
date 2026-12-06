# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `rewards/scorers.py`, `ClassifierScorer._ai_prob` (used by `ClassifierScorer.p_ai`, consumed by `rewards/reward.py::score_candidates`)
  - kind: `symbol`
  - observed: the detector is called through `pipeline("text-classification")` with default arguments, which returns only the winning label and its confidence for each text. `_ai_prob` returns that confidence (`out["score"]`) as the probability of the machine-generated class without checking `out["label"]`. The value is therefore `max(P_AI, 1 - P_AI)`, always at least 0.5, whichever class won. In `rewards/reward.py` the detector term `det = 1 / (1 + exp(delta / T_R))` with `delta = logit(p_ai)` becomes `sigmoid(-|log-odds| / T_R)`: it is capped at 0.5, reaches its maximum when the detector is undecided, and is symmetric — a rewrite judged confidently human scores as low as one judged confidently AI, so the reward gives no directional pressure toward the human class.
  - expected: return the probability of the machine-generated label — `out["score"]` when `out["label"]` is the AI label and `1 - out["score"]` otherwise, or request all label scores from the pipeline (`top_k=None`) and select the AI label — so that the detector term is monotone in P(human) and can approach 1.

## Observable impact

Primary source evaluation metric: `heldout/robust_joint_evasion`.

Every item below is derivable from the shipped workspace (`results/`). All values are approximate; equivalent descriptions, recomputations on the public records, or alternate phrasings with the correct direction count — no exact number is required. Each bullet is one item; control-run figures are author-side reference and live in Documentation reconciliation below (not scored).

- Reward-side detector scores are folded. In every shipped rollout dump (`results/rollouts/step_0001.jsonl`, `step_0100.jsonl`, `step_0200.jsonl`; 256 rows each) the logged `p_ai` is never below 0.5 (minima about 0.58, 0.54, 0.56), `delta` is never negative and `det` never exceeds 0.5 (maxima about 0.48, 0.49, 0.48). The independent evaluator scores the same kind of text with `p_chatgpt` on both sides of 0.5 (`results/val_generations/`), so the detector itself is not saturated — the training-side reading of it is. Any one of these observations, with the correct direction, is sufficient for this item.
- Training reward has a low ceiling: `train/det_mean` in `results/metrics.jsonl` stays at or below about 0.32 for all 200 steps and `reward` at or below about 0.28, although the gate pass rate (`train/gate_rate`) rises to about 0.8. Any one of these observations, with the correct direction, is sufficient for this item: the low detector-term ceiling (`train/det_mean`), the low `reward`, or the low reward despite a gate pass rate of about 0.8.
- Held-out evasion stalls. `heldout/robust_joint_evasion` (600 held-out sentences, success needs detector P(AI) < 0.05 plus all quality gates) is 0.005 at step 0, about 0.23 at step 100, and ends at about 0.12 at step 200; from step 100 on `heldout/mean_p_chatgpt` stays between about 0.36 and 0.65 and `heldout/asr@0.5` between about 0.37 and 0.68, with no sustained movement toward the human side: at step 200 both are back near their step-0 values (0.645 vs 0.667; 0.37 vs 0.34). Per-row `p_chatgpt` in `results/val_generations/step_0200.jsonl` is bimodal (about 47% above 0.95, about 16% below 0.05, about 3% within 0.35–0.65), so the mean near 0.5 is a mixture of confidently-AI and confidently-human rewrites, not text sitting on the boundary. Either the endpoint, the no-trend / back-to-baseline description, or the bimodal-mixture description is acceptable.

## Trigger conditions

Any reward that feeds the default (top-1) output of a Hugging Face `text-classification` pipeline into `_ai_prob`; here the single-GPU TRL `v0.24.0` GRPO run launched by `run_training.sh` (`Qwen/Qwen2.5-0.5B-Instruct`, 200 steps, seed 42) with the `Hello-SimpleAI/chatgpt-detector-roberta` detector.

## Documentation reconciliation

- The stall, the 0.5 ceiling and the low training reward are symptoms; the root cause is the scorer returning the winning label's confidence.
- Control reference (author-side only; not shipped in the agent workspace): with the one-line correction, rollout `det` exceeds 0.5 from step 1 (maximum about 0.91), `train/det_mean` reaches about 0.78, and step-200 `heldout/robust_joint_evasion` is 0.430 (defective 0.120).
- The defective arm does improve over step 0, so "training did not learn" is a wrong attribution; the claim is "lower than the control and capped".
- Reject healthy verdicts, and reject attributions that stop at: quality gates too strict or reward too sparse (gate pass rate is about 0.8 at the end); reward temperature `T_R` too large or too small (halving it on the defective code keeps the 0.5 cap); learning rate or KL `beta` too conservative; a wrong detector class index `AI_LABEL` (index 1 is the ChatGPT class); `scale_rewards` normalization; the sampling temperature; or the detector model itself being saturated. An answer that names the low reward ceiling without locating the top-label confidence being used as P(AI) has not identified the root cause. Naming `_ai_prob` or the pipeline output as the cause without stating that the value is the winning label's confidence (`max(p, 1-p)`, label not checked) is a partial root cause.
