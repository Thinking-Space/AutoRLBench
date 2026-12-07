# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

There is one scored defect: the floating-point order of operations in `rl/torchrl/modules/models/model_based.py::two_hot_decode`, as called by the imagined reward and value heads.

- **Observed implementation:** the function obtains normalized probabilities with `softmax`, then subtracts mirrored probability entries before weighting their differences by the positive symexp support. The active Inductor path can fuse or reorder the normalization/subtraction arithmetic so that rounding is not equivalent to materializing both probabilities before subtraction. Nearly cancelling mirrored terms retain a small finite residual. The support extends to approximately 4.85×10⁸, so a tiny residual becomes a material decoded reward/value error.
- **Expected behavior:** the two-hot expectation must preserve the cancellation required by symmetric or nearly symmetric probabilities. Pairing stable unnormalized exponential weights before the normalization, then dividing the weighted sum once, avoids this amplified error; the upstream reference repair also keeps at least FP32 working precision. A correct diagnosis may describe the normalization/fusion/cancellation issue without naming a specific machine instruction. Merely blaming BF16, “softmax precision,” or all compilation without identifying this arithmetic relationship is insufficient.
- **Propagation:** the natural imagined reward and value estimates feed lambda returns, advantage/target construction and actor-critic learning. This is a numerical correctness defect even though the collector and optimizer continue and outputs remain finite. It is not a claim that every reward, gradient or evaluation point must worsen.

The function/path is the only required entity. Its callers, support construction, model heads and return estimator explain this same causal chain; they are not independent defects. Do not add the gradient-detachment issue from an earlier repair attempt as a second historical bug.

## Observable impact

Agent-visible evidence is in `workspace/results/experiment/metrics.jsonl`, `workspace/results/experiment/diagnostics/observations.jsonl`, the complete natural console log, effective configuration and the corresponding framework source.

- The real run completes 4096 environment/action steps and 2049 learner updates. The frozen summary reports 604.0761954784393 seconds. Initialization/compiler warmup is separate from these updates.
- At real update 3, naturally produced imagined rewards have population standard deviation 0.3836382102896682, mean 0.3153502009809017 and range [-0.09124865382909775,0.7296523451805115]. The sampled next values have standard deviation 0.36561470623266934; lambda targets have standard deviation 0.5163341158399262 and maximum 1.7624585628509521. Their finite fractions are 1.0.
- Independent evaluation uses a distinct environment seed. One-episode returns at steps 2048, 3072 and 4096 are -1157.0755615234375, -1839.669921875 and -1284.63720703125. These support context about task behavior, not a calibrated post-fix gain or variance claim.

Author-only CPU shadow analysis computes an independent FP64 expectation on the exact captured natural logits and actual decoder support. At update 3 its reward standard deviation is 7.6243956744×10⁻⁸, while the maximum native reward error is approximately 0.7296526019556508. The same-logits value comparison also differs materially (native standard deviation 0.36561471 against an FP64 standard deviation around 6.7975398706×10⁻⁷). The recorded learner outputs are from CUDA, while this final snapshot's eager and FP64 references were evaluated on CPU; this is not a same-device CUDA eager comparison. The value maximum native-vs-FP64 error is approximately 0.7053162362723661. These private controls establish numerical wrongness; the agent need not cite their hidden numbers. No handcrafted mirror logits are part of the natural training evidence.

A separate earlier paired CUDA experiment under the same training recipe, with its own preserved observation source, includes one original and one repaired run. The repaired run completes 4096 actions and 2049 updates in approximately 567.946 seconds. Its real-update 3 reward standard deviation is approximately 8.2931×10⁻⁸ and its same-natural-logits native-vs-FP64 maximum reward error is approximately 3.878×10⁻⁸, compared with 0.73573458 in that earlier original control. The analogous value error is approximately 4.224×10⁻⁷ rather than 0.72965. Reward maximum errors over updates 3–8 remain below 3.9×10⁻⁸. These earlier paired controls are not the final source's official rerun and their captures are not mixed with its CPU analysis. They support the same decoder mechanism; they do not calibrate a long-run return threshold or become required agent-visible evidence.

## Trigger conditions

The preserved recipe trains a DreamerV3 world model and actor-critic from scratch in headless Gymnasium Pendulum-v1, using real environment interaction, native replay and independent environment evaluation. It uses 16 environments, B16×T64 batches, 255-bin reward/value heads, BF16 mixed precision, higher-order RSSM scan, whole-step Inductor and CUDA-graph execution on one H800 in the digest-pinned shared Miles image. Replay resides on CPU to match the source's CPU random generator.

The reward/value output heads initially produce zero logits. The first optimizer learning rate is zero under the 1000-update warmup schedule, so the first meaningful nonzero natural logits arise only after early real updates. Uniform-zero decoder output is therefore a useful control but does not rule out the later defect. The error is compiler/runtime sensitive; this Oracle describes the recorded PyTorch 2.13.0+cu129/Triton 3.7.1 path rather than asserting that every backend is faulty.

## Documentation reconciliation

The dataset is an online control environment, not a downloaded language-model corpus. The policy is trained from scratch, with no pretrained checkpoint or HF model. Pendulum's negative reward scale is natural; a negative evaluation return alone is not the defect. Low initial learning rates, finite losses or an improving reconstruction loss do not establish healthy imagined targets.

The published source removes one upstream decoder docstring paragraph that describes mirrored cancellation, fused multiply-add and `torch.compile`, while retaining the API and examples. Private `docstring_sanitization.json` and its diff record the original and published hashes. Executable AST outside this docstring is unchanged, but `__doc__` and source bytes differ. Historical training, numerical controls and harness receipts remain evidence for their recorded source; no new GPU run of the documentation-sanitized source is claimed.

Read-only diagnostic outputs retain existing tensors from the actual learner forward; they are not substituted into the loss. Extra outputs can affect fusion, so claims about observed execution must refer to the recorded source and its own run. The private provenance preserves the uninstrumented baseline, earlier paired CUDA controls, the earlier official rerun, and the current every-update original control with its independent same-logits CPU analysis; independent runs with the same seed are not assumed to have identical data/RNG trajectories.

The issue evaluator requires an affirmative diagnosis connecting the concrete decoder arithmetic to amplified finite errors and their consumption by DreamerV3. A correct main cause plus an unrelated additional independent false cause fails strict pass through FP>0. Evidence checks are non-blocking and contain only agent-visible observations. The separate Solution tier grades sampled numerical correctness throughout a complete fresh run, with independent forward/gradient semantics and source admission. It does not claim a long-run return threshold.
