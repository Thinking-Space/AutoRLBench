# PPO locomotion performance on Hopper

The historical Stable-Baselines3 PPO collector loses the critic's estimate of future reward when a live training trajectory reaches an external time limit. This task asks for a diagnosis of the historical training run.

| Field | Value |
| --- | --- |
| Author | Tommaso Cerruti (@tommasocerruti) |
| Affiliation | Pending contributor confirmation |
| Type | Algorithm |
| Domain | Continuous control |
| Compute | CPU, zero GPUs |
| Policy | Stable-Baselines3 PPO with its standard two-layer actor and critic MLPs |
| Training | 262,144 environment transitions per run, eight rollout lanes |
| Evaluation | 32 fixed held-out starts at each checkpoint, up to 1,000 steps or a physical fall |

## Evidence

The runs below were produced in the shared image pinned in the task metadata. Both arms started from identical policies within each pair. The score is mean discounted return at the fixed final checkpoint.

| Policy seed | Starting policy | Historical collector | Repaired collector |
| --- | ---: | ---: | ---: |
| 11 | 73.69 | 61.93 | 82.62 |
| 22 | 87.69 | 62.91 | 87.68 |
| 33 | 76.76 | 62.11 | 91.23 |

The repaired policy beat its own initialization on 2 of the three training seeds. The repaired and historical scores above concern this fixed budget.

The historical training cutoff is 32 steps. At a live timeout, the wrapper saves the ending state and returns a new starting state. The original collector stores the immediate reward, and the episode-start mask cuts the trace and removes the next-value term. The upstream repair adds the discounted critic value of the saved ending state to that transition. At a genuine fall, zero continuation is correct. At the ordinary end of a rollout buffer, the trajectory continues and the original code already adds the successor value. The two arms otherwise use the same source and training parameters. [Upstream fix](https://github.com/DLR-RM/stable-baselines3/pull/658) · [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html)

The benchmark has a diagnosis tier. The limited-budget measurements establish a behavior change on this recorded historical workload. The longer Hopper experiments did not reproduce a consistent repair advantage. A single policy cutoff also overlapped untrained or historical policies in the earlier runs.

The vendored Stable-Baselines3 source retains its MIT license and upstream notices. The authored benchmark material uses Apache-2.0.
