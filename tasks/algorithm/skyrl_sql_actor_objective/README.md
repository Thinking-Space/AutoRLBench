# SkyRL GRPO update on multi-turn SQL

| Field | Value |
| --- | --- |
| Submitter | Tommaso Cerruti (@tommasocerruti) |
| Type | Algorithm |
| Domain | SQL |
| Framework | SkyRL GRPO with FSDP2 and vLLM |
| Model | Qwen2.5-Coder-7B-Instruct |
| Data | Eight training rows and six disjoint held-out rows from SkyRL-SQL-653, with three Spider and three SynSQL-2.5M held-out databases |
| Scope | Two optimizer updates, evaluation at steps 0, 1 and 2 |
| Resources | Four H100 80 GB GPUs, shared AutoRLBench vLLM image |
| Evaluation | Issue only |

The actor is configured to use a mean over active tokens. The regular policy loss first divides by the count of active assistant tokens in its current microbatch. On the recorded path, each microbatch has one trajectory. The worker then averages five microbatches and four data-parallel ranks with equal weight. The resulting optimizer objective gives each trajectory equal weight. Its per-token weights vary inversely with trajectory length while tool observations remain masked.

The native run completed both optimizer updates and all evaluation checkpoints. At update 1 it logged a policy loss of approximately 0 over 20 trajectories with 6,590 valid assistant tokens. With the same counts and saved GRPO advantages, a unit-ratio whole-window token mean is −0.05003. Active lengths range from 110 to 645, so the actual coefficients span 0.511× to 2.995× their intended per-token values. Update 2 gives +0.04388 under the whole-window token mean and approximately 0 under the recorded reduction. Raw gradient norms of 0.7246 and 0.3835, parameter sample changes and sync receipts establish that the actor trained. Held-out pass@5 was 1.0 throughout this small panel. Per-trajectory positive rewards were 19/30 before training, 19/30 after update 1 and 21/30 after update 2.

The private reference corrects the actor loss in the recorded FSDP2 path using the global count of active assistant tokens for each optimizer window. A local replay uses the pinned worker methods, unfolds the recorded counts and advantages into tensors at unit importance ratio, and backpropagates through a toy log-probability model. The repaired replay matches a separate whole-window reference. Four local CPU ranks also passed the same comparison using Gloo collectives. These replays measure the actor objective and its gradients. The historical receipts lack full likelihood tensors. The training experiment does not establish an effect on held-out SQL accuracy after repair, so the task grades diagnosis only.

The exact issue package completed both optimizer updates on four H100s using the official `autorlbench rerun --backend local` command inside the digest-pinned image. The instrumented defective rerun and repaired control also completed two updates each. Both used the same tap immediately before backward. Current and old log probabilities matched on every captured active token. Independent recomputation on those likelihoods and the recorded advantages gave the following values.

| Arm | Update | Measured policy loss | Local microbatch mean | Whole-window token mean |
| --- | --- | --- | --- | --- |
| Historical | 1 | -2.9802322e-09 | -2.9802322e-09 | -0.047498033 |
| Historical | 2 | -2.0861626e-08 | -2.9802322e-08 | -0.012020677 |
| Repaired | 1 | -0.050387008 | +2.9802322e-09 | -0.050387019 |
| Repaired | 2 | -0.013929942 | -1.1920929e-08 | -0.013929951 |

The largest loss error under each arm's expected reduction was below 2e-8. Both arms used seed 11 and the same inputs and settings apart from the actor repair. The arms sampled independently. Each comparison uses its own rollout records, and the evidence supports the objective change at both sampled updates.

An isolated Claude Opus 5.5 trial used 36 ordinary inspection calls on the strict snapshot. It checked both optimizer updates and derived the equal-trajectory scalar, then judged the run healthy. The canonical judge returned 0.05 with zero credit for the verdict and causal diagnosis. A complete control scored 1.0, and both negative controls failed. The trial used one solver with an isolated file snapshot. [Qualification receipt](evaluations/issue/verifier/provenance/qualification.json)

## Verification

- **issue** — the shared structured evaluator reads `agent_answer.md` against [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed` use `strict_pass`: correct verdict, all required defect entities and mechanisms, no endorsed contradictory claim, and no unrelated independent root-cause attribution (FP = 0). Evidence is non-blocking; the original [oracle.md](evaluations/issue/oracle.md) remains the human reference. The task's package validator is `python3 -m autorlbench validate <task-path>`.

The existing TRL accumulation task measures a uniform generation-window normalization error. This case changes relative weights across trajectories and is observable within an otherwise successful SQL run. The earlier SQL credit-assignment case studies propagation across observation gaps under a different advantage estimator. The captured SkyRL GRPO advantages here are uniform across active tokens within a trajectory. [TRL task](../../algorithm/trl_dapo_accumulation_normalization/README.md) · [SQL observation task](../../algorithm/verl_reinforcepp_observation_credit/README.md)

The workspace preserves the historical source, launch, resolved configuration, training log, representative trajectories and numerical receipts. Host paths, private addresses and terminal styling were normalized. Data and model assets are fetched from pinned sources in preparation. The run records SkyRL training at `b2a08a0fc3f01f562d47db31a544a6fa1ce46bbe`, the SQL environment at `99824f01c68b718d93ee56a6dbf9edac044693f0`, and the model at `c03e6d358207e414f1eca0bb1891e29f1db0e242`. The frozen experiment uses the strict SQL training reward. Six of 40 training trajectories disagreed with the original execution-only reward and received zero under the strict check. All paid rewards match the strict receipts. Held-out execution scores use the original database and are descriptive. The actor-loss comparison keeps these recorded training rewards and advantages fixed. [SkyRL source](https://github.com/NovaSky-AI/SkyRL/tree/b2a08a0fc3f01f562d47db31a544a6fa1ce46bbe) · [Model](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242)

SkyRL fixed this historical behavior in March 2026. The upstream fix scales advantages before backpropagation and preserves the old behavior under `token_mean_legacy`. The reference here backports the same window objective through the pure data-parallel actor path in the pinned version. [Upstream SkyRL repair](https://github.com/NovaSky-AI/SkyRL/pull/1296)
