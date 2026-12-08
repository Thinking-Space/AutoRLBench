# Actor checkpoint integrity under parameter offload

Training Qwen3-4B with PPO on DAPO-Math-17k. The synchronous actor checkpoint path can serialize zeroed parameters instead of the latest actor weights after training parameter offload.

| | |
| --- | --- |
| **Author** | Xinyue Tan |
| **Affiliation** | ShanghaiTech and THUNLP |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `checkpoint` `offload` `actor-critic` |
| **Framework** | Miles (PPO), Megatron-LM, SGLang; Miles `8f3614c`, Megatron-LM `37f9161`, SGLang `d218d6c` |
| **Run time** | ~16 minutes |
| **Resources** | 4 × A800 (80 GB) |

## Difficulty

The defect is in `MegatronTrainRayActor.save_model` in `framework/miles/miles/backends/megatron_utils/actor.py`. It occurs with training offload enabled, parameter-buffer CPU backup and rematerialization disabled, and the independent actor-weight backup enabled. The save path wakes the model but does not restore the authoritative actor weights into its live parameter buffers before serialization.

Actor optimization remains active, with gradient norms of 0.4184 and 0.6118 at steps 1 and 2. However, the actor checkpoints at both iterations contain all-zero values in the inspected final-layernorm and embedding tensors, while the corresponding inspected critic tensors remain nonzero.

In the author-side investigation, a runtime probe compares the live model parameters passed to checkpoint serialization against the independent CPU actor-weight backup. Across all four ranks, the probe samples 18,560 parameter elements from 290 tensors per rank. Every sampled live parameter element is zero, whereas its corresponding backup element is nonzero. The matched control restores the actor weights before serialization and eliminates these mismatches. This identifies a checkpoint weight-restoration failure rather than a failure of actor optimization.

| Metric (each inspected checkpoint) | Defective | Control |
| --- | ---: | ---: |
| Nonzero final-layernorm elements (of 2,560) | 0 | 2,560 |
| Nonzero embedding elements (of 389,283,840) | 0 | 389,283,840 |
| Live/backup mismatches per rank at save input (of 18,560) | 18,560 | 0 |

The control adds a conditional `self._switch_model("actor")` before synchronous serialization under the affected offload configuration. The probes and full-tensor measurements localize the failure to the save path rather than the optimizer or critic. The audit covers two complete tensor keys and sampled values across ranks, not every checkpoint tensor.

## Reference solution

- **issue**: the run is unhealthy because `MegatronTrainRayActor.save_model` serializes `self.model` without restoring the actor weights. Under `offload_train=True`, `disable_param_buffers_cpu_backup=True`, `rematerialize_param_from_master_weight=False`, and an enabled independent actor-weight backup, `wake_up()` resumes the live buffers but does not restore their contents from `weights_backuper`. The latest actor parameters remain in the CPU backup, while the live buffers supplied to `save(...)` are zero. The missing operation is `self._switch_model("actor")` before serialization under this configuration. At both inspected saves, every sampled live value differs from its nonzero backup counterpart, and the two inspected on-disk actor tensors are entirely zero despite nonzero actor gradients. A passing diagnosis must locate the missing restoration on the save path and distinguish it from absent actor optimization, critic corruption, or reward quality.

## Verification

The diagnosis workspace contains the defective training code, native logs, per-step metrics, and individual checkpoint tensor statistics. The author-side save-path instrumentation and its outputs are retained in verifier provenance rather than supplied to the agent.

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden `ground_truth.json`. Scores and pass rates use `strict_pass` (including FP = 0); evidence is non-blocking. C uses 3 votes, B/D 1. Original `oracle.md` is preserved.
