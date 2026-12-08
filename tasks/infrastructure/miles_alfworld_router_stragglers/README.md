# ALFWorld rollout stragglers under cache-aware routing

Training Qwen3-4B with Dr.GRPO on ALFWorld 0.4.2. An overly permissive load-balancing threshold in cache-aware routing concentrates requests on a busy inference engine, delaying synchronous rollout completion.

| | |
| --- | --- |
| **Author** | Xinyue Tan |
| **Affiliation** | ShanghaiTech and THUNLP |
| **Type** | Infrastructure |
| **Domain** | Agentic |
| **Tags** | `cache-aware-routing` `load-imbalance` `rollout-stragglers` `throughput-regression` |
| **Framework** | Miles (Dr.GRPO), Megatron-LM, SGLang; Miles `8f3614c`, Megatron-LM `37f9161`, SGLang `d218d6c` |
| **Run time** | ~31 minutes |
| **Resources** | 4 × A800 (80 GB) |

## Difficulty

Cache-aware routing is designed to reduce inference cost by routing requests to engines that already cache their prompt prefixes, allowing reuse of KV-cache states rather than recomputing the shared prefix during prefill. This is particularly useful in multi-turn ALFWorld rollouts, where successive requests often share long conversation histories. However, cache affinity must be balanced against the distribution of outstanding requests across engines.

In this run, `run.sh` sets the native SGLang router option `--router-balance-abs-threshold` to 64. With four inference engines serving 128 episodes per batch, this permissive threshold delays the switch from cache-affinity routing to load-aware routing. Requests accumulate on a busy engine, making its queue and remaining generation work the bottleneck. Because training waits for every episode in the synchronous rollout batch, improved prefix reuse alone cannot compensate for the resulting straggler latency. The intended inference optimization can therefore reduce overall rollout throughput rather than improve it.

All three training updates complete. However, the first rollout takes 616.36 seconds, with P50 and P99 episode latencies of 253.53 and 610.61 seconds. One engine still reports 24 running and 7 queued requests about 150 seconds before batch completion, and 21 running and 1 queued about 60 seconds before completion. These records reveal a concentrated backlog.

Reducing the absolute threshold from 64 to 8, while retaining the same relative threshold (1.5) and training workload, gives the following comparison.

| Metric | Defective | Control |
| --- | ---: | ---: |
| First rollout (s) | 616.36 | 173.60 |
| First-rollout P99 (s) | 610.61 | 170.31 |
| Second rollout (s) | 204.38 | 175.85 |
| Third rollout (s) | 192.94 | 162.99 |
| First-rollout success rate | 27.34% | 27.34% |
| Overall throughput (episodes/s) | 0.37882 | 0.74936 |

The control completes the first rollout 3.55× faster and achieves 1.98× overall throughput. The effect is workload-dependent, not a uniform slowdown or policy collapse. The matched single-seed comparison supports the diagnosis without establishing a universally optimal threshold.

## Reference solution

- **issue**: rollout throughput is suboptimal because the cache-aware router's absolute imbalance threshold is set to 64 by `run.sh` through `--router-balance-abs-threshold`. Cache affinity favors engines with matching cached prefixes; the excessive threshold delays switching to least-loaded routing even when requests accumulate unevenly. Outstanding work concentrates on one engine, whose remaining generation time determines synchronous batch completion. This explains the 616.36 s first rollout and 610.61 s P99 despite successful actor updates. Lowering the threshold to 8 reduces the first rollout to 173.60 s. A passing diagnosis must identify this routing threshold and causal chain, not attribute the slowdown to failed optimization, policy collapse, or an unrelated independent defect.

## Verification

The diagnosis workspace uses native launch settings, recorded logs, per-step metrics and sampled rollouts; author-side summaries are retained in verifier provenance.

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden `ground_truth.json`. Scores and pass rates use `strict_pass` (including FP = 0); evidence is non-blocking. C uses 3 votes, B/D 1. Original `oracle.md` is preserved.
