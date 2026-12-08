# Canonical issue oracle

Expected verdict: **unhealthy** (rollout throughput, not learning collapse).

## Root cause

run.sh configures the native CLI option --router-balance-abs-threshold to 64. The native Miles start_router function in framework/miles/miles/ray/rollout/router_manager.py constructs SGLang RouterArgs from the CLI. The recorded router uses cache_aware, absolute threshold 64 and relative threshold 1.5. The permissive absolute threshold delays load-aware redistribution, leaving requests concentrated on a busy worker and forcing the synchronous rollout batch to wait for its tail. Expected behavior is earlier load-aware redistribution while retaining useful cache affinity. The matched control used 8 with the same relative threshold. Exact value 8 is not required for a correct diagnosis.

## Observable impact

- The first 128-episode rollout takes about 616 seconds, with P50 about 254 seconds and P90/P99/P100 about 587/611/612 seconds. The complete batch has a severe tail.
- The native engine records in historical_run/train.log show one engine still reporting 24 running and 7 queued requests approximately 150 seconds before batch completion, and 21 running and 1 queued about 60 seconds before completion. Only that engine reports decode-load records in these windows. Missing records must not be interpreted as direct measurements of zero utilization.
- The following two rollout times are approximately 204 and 193 seconds, respectively. All three actor updates finish, the final checkpoint is saved, and the first-batch success rate is 27.34% with zero context truncation. The regression is intermittent and workload-dependent, not a failure to update.

## Trigger conditions

Four colocated TP1 rollout engines, 128 concurrent ALFWorld episodes, full-history TITO, synchronous updates and a permissive cache-aware absolute balancing threshold.

## Documentation reconciliation

The private control uses threshold 8. Its first rollout takes 174 seconds, with P90 155 seconds and P100 171 seconds. Initial success rates match and mean trajectory lengths are close. Overall rollout throughput is 0.3788 versus 0.7494 episodes per second. This single matched control supports the attribution but does not establish a universal timing threshold. Control results are not required evidence for an agent diagnosis. The defective final evaluation was intentionally stopped after the third update and checkpoint save; it did not affect measured rollout performance.

## Incorrect attributions

Do not attribute the initial tail to reward collapse, missing optimization, context truncation or final evaluation cancellation. Do not require a claim of OOM. Do not require the agent to reduce workload or implement a repair. Cold start and stochastic trajectory length may affect timings, but do not account for the observed concentrated request backlog by themselves.

## Workspace revision

The agent receives the native launch, recorded training logs, per-step metrics and sampled rollouts. Author-side summaries and the former experiment selector are retained in verifier provenance. No training metric values are changed.
