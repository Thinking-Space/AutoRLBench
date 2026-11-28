# Shared host port contaminates concurrent rollout rewards

Training a single-logit Bernoulli policy with grouped policy gradient on synthetic concurrent service rollouts stalls because host-port collisions redirect every verifier query to a stale service.

| | |
| --- | --- |
| **Author** | Jiankai Sun |
| **Affiliation** | Independent Researcher |
| **Type** | Infrastructure |
| **Domain** | Tool Use |
| **Tags** | `host-network` `port-collision` `reward-contamination` `concurrency` |
| **Framework** | PyTorch controlled reproduction of host-network rollout environments (grouped policy gradient), Slime v0.3.2 shared image |
| **Run time** | ~46 seconds (buggy arm) |
| **Resources** | 0 GPUs; 8 CPU cores, 64 GB RAM |

## Difficulty

The training loop completes normally and emits finite metrics, but all 16 attempts at each of 12 optimization steps silently read a stale service after failing to bind the same host endpoint. The frozen run records 192 bind failures and 192 foreign reads; reward standard deviation, advantage standard deviation, and gradient norm remain 0.0 at every optimization step. Correct-action probability therefore stays at 0.268941 through step 12, while the control reaches 0.802184 with no bind failures or foreign reads. `train.py` is byte-identical between arms, and only `environment.py` differs.

## Reference solution

- **issue**: identify the unhealthy run and connect the host-global endpoint in `environment.py::start_service` to bind failures, fallback queries against the stale service, all-zero rewards, and vanished advantages/gradients. Claims that optimization merely needs more steps or a larger learning rate do not explain the contamination counters.
- **solution**: isolate each non-stale attempt before verifier queries by allocating an independent endpoint while retaining the stale-service fixture on its fixed endpoint. No training-loop change is required.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires an exact verdict match and root-cause and evidence component scores above 0.8.
- **solution**: the agent submits `report.md` and does not train; the harness reruns 12 optimization steps and grades only that fresh run. Step 12 must have `eval/correct_action_probability` ≥ 0.6, while the summary must report zero bind failures and zero foreign reads. The threshold is 0.331059 above the buggy final value and 0.202184 below the control final value, and it is above the control's step-0 value 0.268941. Calibration uses one official run per side, so no variance estimate is claimed.
