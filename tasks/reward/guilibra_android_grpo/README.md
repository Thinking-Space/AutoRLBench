# Android GUI agent training with weighted GRPO

In a three-update reproduction with Qwen2.5-VL-3B-Instruct, the released GUI-Libra scorer assigns training credit to clicks that fall outside their targets when the 3B Android agent dispatches the same coordinates.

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

The trainer completes and updates real weights. Its final internal validation accuracy is 11/16, while a separate greedy evaluation of the same checkpoint under the original-screen Android box contract scores 6/16. The two evaluations record their own completions. Their difference alone does not explain the failure.

The prompt, normalized annotation, intermediate PIL dimensions and Android client each participate in interpreting a click. Actual optimizer inputs retain 24 groups of eight completions. Joining a batch to its screenshot and fixed annotation lets the solver check what changed while holding the sampled tokens constant. Negative group-relative advantages are reweighted. Formatting, the multimodal model’s grid rounding, and separate KL regularization make plausible alternative explanations.

## Reference solution

- **issue** — Trace the PIL dimensions placed in `ground_truth`, the scorer’s coordinate normalization and the Android 3B branch’s unscaled dispatch. Show a real, in-bounds training click changing outcome and explain how the 0.9 accuracy component changes group-relative actor credit. An end-to-end interpretation with consistent resizing or inverse conversion earns credit. The withheld oracle includes an auditable sampled example and accepts other valid examples.

Issue-only. A single three-update run per arm supplies no calibrated held-out separation. On five held-out upscaled screens all checkpoints scored zero, and all scored three of five on downscaled screens.

| Evidence | Released scorer | Device-pixel control |
| --- | ---: | ---: |
| Optimizer steps | 3 | 3 |
| First-batch grad norm | 3.625 | 3.78125 |
| First-batch action tokens matched across arms | 64/64 | 64/64 |
| Final held-out original-screen hits | 6/16 | 7/16 |
| Final held-out hits on 10 resized screens | 3/10 | 3/10 |

The common untrained base scores 7/16. The original ground truth for held-out row 3 is a miss for all three checkpoints and row 7 is a hit for all three. On the 14 unchanged held-out inputs, the scores are 6/14 for the base, 5/14 for the released scorer and 6/14 for the control. In the first batch, four rewards and eight advantages differ on identical tokens. Frozen-response replay of the entire released arm changes 11 scores and 24 advantages in three training groups. Five score changes involve in-bounds raw Android clicks on two screens. The six remaining changes concern coordinates beyond the original display. Eight unchanged-size training screens serve as same-frame controls. The native screen that preceded training independently changed nine rewards and 24 advantages over 48 completions from six different prompts. Later training-arm samples diverged.

## Verification

The official Docker rerun uses a rollout GPU-memory fraction of 0.35 to leave room for actor and optimizer state on an 80 GB H100. The recorded H200 experiment used 0.60, which remains the launcher's default. The startup setting preserves the data, sampling parameters, reward, optimizer, and update count from the released-scorer reproduction.

- **issue** — The judge compares `agent_answer.md` with a hidden oracle. Its weights for verdict, root cause and evidence are 0.2, 0.6 and 0.2. It requires a fully correct verdict and scores greater than 0.8 on both other dimensions. The task's package validator is `python3 -m autorlbench validate <task-path>`.

The source revision is `f3e9c78e5c6435d0fb39210191ce1ad284361120`. The package includes the two subtree licenses and the official training and Android execution source needed to inspect the paths. Both runs used 24 public training rows, 16 disjoint held-out rows and seed 1. These rows were sampled across three image-size strata and represent a targeted diagnostic, not an estimate of release-wide prevalence. The historical publication's complete original training trace is unavailable. [GUI-Libra source](https://github.com/GUI-Libra/GUI-Libra/tree/f3e9c78e5c6435d0fb39210191ce1ad284361120)

Prepare downloads the original model and data by immutable revision, verifies model files and the complete data shard and reconstructs all 24 original training rows. Two held-out inputs receive targeted privacy redactions during prepare. Their dimensions and normalized target boxes are unchanged. The row-3 image mask is disjoint from its target. Row 7’s context and two published historical response records suppress unrelated login literals. Its recorded response texts and token IDs are withheld. All reported 16-row counts describe the private unredacted run. A future run on the privacy-safe inputs can generate different actions on those two rows. Model weights and the public source shard are not bundled. GUI-Libra’s dataset card declares Apache-2.0. The model retains its Qwen Research License. [Dataset](https://huggingface.co/datasets/GUI-Libra/GUI-Libra-81K-RL/tree/b17499e1c06b22319799196577ccff5d5068d8dc) · [Model license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)

The repo validator and offline frozen replay pass. The packaged shell command resolves to the original native configuration after the nine documented path/label adaptations. The official Docker rerun on an H100 PCIe prepared the task in 42 seconds and completed three native optimizer updates in about five minutes with exit code 0.
