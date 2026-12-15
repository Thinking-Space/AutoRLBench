# Math rollouts exhaust the output budget

During VeRL online policy distillation of Nemotron-Research-Reasoning-Qwen-1.5B on Skywork math, the rollout worker reports a successful weight refresh, then prints a blank answer. Every response in the three recorded batches hits the 16,384-token limit.

| | |
| --- | --- |
| **Author** | Yong Yan |
| **Affiliation** | Tsinghua University |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | rollout-collapse, quantized-inference, long-generation |
| **Framework** | VeRL, vLLM 0.24.0 |
| **Run time** | About 31 minutes for the faulty task run, including checkpoint preparation |
| **Resources** | 2 GPUs |

## Difficulty

The first logged example asks for the repeating part of the decimal expansion of 1/49. The response is a series of blank lines. Each step asks 64 Skywork questions and generates one answer per question. The failure is visible in the first batch, before any policy update, and the original run keeps the learning rate at zero.

The workspace includes the original launch and logs from three runs: one that fails at startup, one where most answers end normally, and one that starts successfully but produces blank samples. The key is to compare what the trainer and rollout worker do between startup and the first answer.

On the shared image, all 192 responses across three batches hit the token limit. Preserving the quantization scales across sleep and wake reduced that count to 8 out of 192 with the same model and prompts. The rerun uses the archived trainer and reconstructs the packed weights byte for byte from the original calibration inputs. (The 8/192 control count is from the author's records; the shipped evidence carries the defective rerun and the historical runs, not the scale-preserving control run.)

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the active rollout bridge releases weights with vLLM sleep level 2, the release discards weight storage and preserves named buffers instead of preserving the frozen NVFP4 parameters input_global_scale, weight_global_scale, alpha, and input_global_scale_inv. When inference resumes after that level-2 release, the NVFP4 synchronization repacks actor matrices using the damaged weight_global_scale and writes packed weights and block scales without reconstructing the four frozen calibration parameters required by the forward path. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
