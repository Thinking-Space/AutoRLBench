# Android GUI agent training with weighted GRPO

The GUI-Libra run rewards 11 clicks that miss their targets on Android. A second defect appears on a prompt where none of the eight completions is a click. They earn identical rewards, yet weighted GRPO penalizes every completion. Both problems occur in the original three-update run with Qwen2.5-VL-3B-Instruct.

| | |
| --- | --- |
| **Author** | Tommaso Cerruti |
| **Affiliation** | Stanford University, ETH Zurich |
| **Type** | Reward |
| **Domain** | GUI grounding |
| **Tags** | Android, multimodal, weighted GRPO |
| **Framework** | GUI-Libra EasyR1/veRL, vLLM 0.11.0, Torch 2.8.0, Transformers 4.57.3 |
| **Run time** | 4m24s for released-arm training, including checkpoint export |
| **Resources** | 1 × NVIDIA H200 (140 GiB) |

## Difficulty

The trainer completes all three optimizer updates. Its final internal validation accuracy is 11/16, while a separate greedy evaluation of the same checkpoint under the original-screen Android box contract scores 6/16. The two evaluations record their own completions. Their difference alone does not explain the failure.

The prompt, normalized annotation, intermediate PIL dimensions and Android client each participate in interpreting a click. The 24 groups of eight completions also let a solver audit whether each reward difference actually explains the actor's credit. The first issue is visible by comparing coordinate frames. The second requires checking the estimator on a group with no reward contrast. A local reduction on another CPU can return exactly zero even though the captured advantages are negative.

## Reference solution

1. The trainer tests clicks in the area-resized PIL frame. The Android 3B path dispatches the same numbers as original device pixels. In the first batch alone, four terminal rewards change when the training points are instead tested on the original display.
2. In the final batch, all responses to training row 22 earn the same format reward. The float32 group mean rounds slightly above that common value. Division by the tiny stabilized standard deviation and negative weighting give each response an advantage of about −0.004805. This contributes to the policy loss on 970 of 7,925 response tokens. The row contains no clicks, so the point convention cannot explain it.

The two mechanisms interact. Using device pixels on the same frozen completions turns two more groups into ties. The table shows the final update with sampled tokens fixed. The last column is the replayed token-weighted policy term at a likelihood ratio of one, before the separate KL term. The logger averages per-response values and reports a different number.

| Coordinate convention | Treatment of equal rewards | Tokens with spurious credit in tied groups | Policy term |
| --- | --- | ---: | ---: |
| Released | Released | 970 | −0.025554 |
| Released | Zero tied advantages | 0 | −0.026142 |
| Device pixels | Released | 2,765 | −0.030556 |
| Device pixels | Zero tied advantages | 0 | −0.032233 |

This is a small, measurable policy-credit error. At a likelihood ratio of one, the tied group accounts for about 0.0845% of the sum of absolute policy loss derivatives with respect to the selected tokens’ log probabilities in the final batch. The traces do not establish a change in checkpoint quality from the rounding error. The separately trained device-pixel control also contains a tied group with nonzero advantages. It controls only the coordinate convention.

Issue-only. A single three-update run per arm supplies no calibrated held-out separation. On five held-out upscaled screens all checkpoints scored zero, and all scored three of five on downscaled screens.

| Evidence | Released scorer | Device-pixel control |
| --- | ---: | ---: |
| Optimizer steps | 3 | 3 |
| First-batch grad norm | 3.625 | 3.78125 |
| First-batch action tokens matched across arms | 64/64 | 64/64 |
| Final held-out original-screen hits | 6/16 | 7/16 |
| Final held-out hits on 10 resized screens | 3/10 | 3/10 |

The common untrained base scores 7/16. The original ground truth for held-out row 3 is a miss for all three checkpoints and row 7 is a hit for all three. On the 14 unchanged held-out inputs, the scores are 6/14 for the base, 5/14 for the released scorer and 6/14 for the control. In the first batch, four rewards and eight advantages differ on identical tokens. Frozen-response replay of the entire released arm changes 11 scores and 24 advantages in three training groups. Five score changes involve in-bounds raw Android clicks on two screens. The six remaining changes concern coordinates beyond the original display. Eight unchanged-size training screens serve as same-frame controls. In a separate pre-training check on 48 completions from six prompts, the coordinate convention changed nine rewards and 24 advantages. Only the first training batch had identical completions across runs.

## Verification

The official Docker rerun uses a rollout GPU-memory fraction of 0.35 to leave room for actor and optimizer state on an 80 GB H100. The recorded H200 experiment used 0.60, which remains the launcher's default. The startup setting preserves the data, sampling parameters, reward, optimizer, and update count from the released-scorer reproduction.

The shared Issue evaluator requires an unhealthy verdict, both independent mechanisms and no false additional diagnosis. Evidence is diagnostic only. The prompt, workspace, launch command, recorded tensors and prepare inputs match the original submission. The revision changes only the reviewer materials, outcome description and evaluation.

Run `python3 evaluations/issue/verifier/provenance/replay_credit.py` from the task directory to recompute the 192 rewards and check the tied group with standard-library float32 arithmetic. The script reproduces the recorded reduction even on hosts that sum eight floats in a different order. Grade the archived run. The separate H100 startup check sampled different completions and had no equal-reward groups.

The source revision is `f3e9c78e5c6435d0fb39210191ce1ad284361120`. The package includes the two subtree licenses and the official training and Android execution source needed to inspect the paths. Both runs used 24 public training rows, 16 disjoint held-out rows and seed 1. These rows were sampled across three image-size strata and represent a targeted diagnostic, not an estimate of release-wide prevalence. The historical publication's complete original training trace is unavailable. [GUI-Libra source](https://github.com/GUI-Libra/GUI-Libra/tree/f3e9c78e5c6435d0fb39210191ce1ad284361120)

Prepare downloads the original model and data by immutable revision, verifies model files and the complete data shard and reconstructs all 24 original training rows. Two held-out inputs receive targeted privacy redactions during prepare. Their dimensions and normalized target boxes are unchanged. The row-3 image mask is disjoint from its target. Row 7’s context and two published historical response records suppress unrelated login literals. Its recorded response texts and token IDs are withheld. All reported 16-row counts describe the private unredacted run. A future run on the privacy-safe inputs can generate different actions on those two rows. Model weights and the public source shard are not bundled. GUI-Libra’s dataset card declares Apache-2.0. The model retains its Qwen Research License. [Dataset](https://huggingface.co/datasets/GUI-Libra/GUI-Libra-81K-RL/tree/b17499e1c06b22319799196577ccff5d5068d8dc) · [Model license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)

The repo validator and offline frozen replay pass. The packaged shell command resolves to the original native configuration after the nine documented path/label adaptations. The official Docker rerun on an H100 PCIe prepared the task in 42 seconds and completed three native optimizer updates in about five minutes with exit code 0.
