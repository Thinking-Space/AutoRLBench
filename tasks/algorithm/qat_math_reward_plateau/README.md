# Quantized rollouts in a math RL run

We train Nemotron-Research-Reasoning-Qwen-1.5B on Skywork-OR1 math with
REINFORCE++ and quantized vLLM rollouts. AIME24 improves from 31/240 to
41/240 by step 8, then stays at 41/240 through step 30. During training, the
scorer marks 1,672 of 1,920 answers invalid, and three batches produce no
policy gradient.

| | |
| --- | --- |
| **Author** | Yong Yan |
| **Affiliation** | Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Math RL |
| **Tags** | `policy-gradient` `quantized-rollout` |
| **Framework** | VeRL with vLLM 0.24 |
| **Run time** | About 1.5 hours for 30 training steps |
| **Resources** | 4 GPUs |

## Difficulty

Provenance: the vendored `qat/vendor/verl` tree is unmodified for this task;
the defect is the combination of the recorded configuration
(`use_rollout_log_probs=false` with one PPO minibatch and one epoch) with
upstream verl's native `on_policy` branch semantics, plus the staged
`math_reward.py` adapter's use of upstream `math_dapo.py`'s default Minerva
extraction route. The `fix.diff` touches only the two staged user files.

At each step, vLLM generates one answer for each of 64 Skywork prompts
with a 16,384-token limit and a K2/V3-quantized KV cache. It sends the
sampled tokens and their log probabilities to the trainer. The trainer
scores the final answers, computes REINFORCE++ advantages, and updates
the actor in one PPO minibatch.

The run completes all 30 steps, yet two signals tell different parts of the
story. At steps 4, 5, and 8, all 64 answers receive a negative reward and
the policy gradient is zero. PPO clipping also stays at zero across the
other 27 steps, even though those steps have nonzero gradients. At both
held-out checkpoints, 239 of 240 answers reach a natural stop. The logs,
six raw batches, and training labels let the solver check how the scorer
treated individual answers and trace which probabilities the actor used.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When one minibatch, one PPO epoch, and use_rollout_log_probs=false enter the actor on_policy branch, the branch replaces batch old_log_probs with detached log_prob_for_loss, making the policy ratio equal to one and disabling PPO clipping. When strict_box_verify=false, the scorer truncates the response to its last 300 characters and uses the Minerva extractor's Answer: field instead of reliably accepting a matching final boxed answer. A correctly formatted boxed answer that the extractor fails to recognize is recorded as pred=[INVALID], acc=false, and score=-1, removing valid positive reward from advantage computation. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: keep the rollout log probabilities in the policy-loss
  denominator and credit final boxed answers that match the training label.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the harness trains through step 30 and runs the same
  AIME24 evaluation. The verifier requires a complete checkpoint, at least
  80 positive rewards across steps 21–30, median PPO clipping of at least
  7% over those steps, and an AIME24 score above the initial 31/240.
  The original run records 23 positive rewards and 0% median clipping.
  The reference repair records 158 and 15.90%.

| Training configuration | Positive rewards, steps 21–30 | Median PPO clipping | Step-30 AIME24 | Verifier replay |
| --- | ---: | ---: | ---: | --- |
| Original | 23/640 | 0% | 41/240 | Fail |
| Denominator repaired | 46/640 | 19.70% | 55/240 | Fail |
| Scorer repaired | 95/640 | 0% | 44/240 | Fail |
| Both repairs | 158/640 | 15.90% | 59/240 | Pass |

The verifier results above use the archived shared-image runs and their
native checkpoints. The official harness startup check uses the original
workspace. The graded run ends at step 30.
