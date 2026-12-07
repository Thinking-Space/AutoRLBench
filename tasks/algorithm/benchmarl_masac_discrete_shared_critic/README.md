# One Q-vector broadcast to every agent: discrete MASAC with the shared critic plateaus near 47 on VMAS balance where per-agent Q rows reach 64

Training a shared-parameter Tanh MLP (256, 256) actor and centralised critic with BenchMARL's discrete MASAC on online VMAS balance rollouts (4 agents, 9 discrete actions, 3,000,000 frames): the mean evaluation return rises from -3 to 47 within the first 600,000 frames and then stays between 32 and 51 to the end, with exit status 0 and stable entropy, entropy coefficient and Q loss, and across seeds 1 to 5 the last five evaluations average 46.8 against 64.0 for the same runs with one row of action values per agent.

| | |
| --- | --- |
| **Author** | Gloria Tan |
| **Affiliation** | Independent |
| **Type** | Algorithm |
| **Domain** | Robotics |
| **Tags** | `multi-agent` `shared-critic` `value-broadcast` `silent-plateau` `cpu` |
| **Framework** | BenchMARL 1.4.0 (discrete MASAC) at commit `804aeff`, PyTorch 2.6.0, TorchRL 0.7.2, TensorDict 0.7.2, VMAS 1.5.2 |
| **Run time** | ~1 hour 50 minutes for the buggy run in the shared image (6,505 s, one seed, 500 iterations, evaluation included) |
| **Resources** | 4 x86-64 CPU cores, 0 GPUs |

## Difficulty

This is a real upstream defect. The workspace is BenchMARL at `804aeff` (version 1.4.0), the base commit of [facebookresearch/BenchMARL#192](https://github.com/facebookresearch/BenchMARL/pull/192), which replaced this critic on 2025-04-15 after the question raised in [issue #187](https://github.com/facebookresearch/BenchMARL/issues/187). No source file is edited. The launch script calls the library's `Experiment` API with its default YAML configuration and sets only discrete actions, CPU devices, CSV logging and the 3,000,000-frame budget.

The defect is in `benchmarl/algorithms/masac.py::Masac.get_discrete_value_module`, on the branch taken when `share_param_critic` is `True` (the default in `benchmarl/conf/algorithm/masac.yaml`):

```python
if self.share_param_critic:
    critic_output_spec = Composite(
        {"action_value": Unbounded(shape=(n_actions,))}
    )
...
if self.share_param_critic:
    expand_module = TensorDictModule(
        lambda value: value.unsqueeze(-2).expand(
            *value.shape[:-1], n_agents, n_actions
        ),
        in_keys=["action_value"],
        out_keys=[(group, "action_value")],
    )
```

VMAS has no global state, so the critic is a centralised, parameter-shared MLP over the four agents' concatenated observations. It returns one vector of 9 action values for the whole group, and `expand` copies that vector to all four agents. `DiscreteSACLoss` then reads entry `[i, a]` as agent `i`'s value for taking action `a` itself. The critic can therefore hold only "the value of action `a`", identical for whichever agent takes it. In a given state all four agents are trained towards the same action distribution, `softmax(Q / alpha)` of one shared row, and their value targets come from the same row. A likely reason for the plateau on balance is that agents under different parts of the bar need different moves, which one shared row of action values cannot express (the run records do not measure this directly; the control arm measures the cost).

Nothing fails loudly, and the usual checks pass:

- The run learns. The mean evaluation return goes from -3.09 to 46.65 by iteration 99 and the run exits with status 0.
- Training signals look converged. Policy entropy settles at 0.44, exactly the configured target (`discrete_target_entropy_weight` 0.2 × ln 9). The entropy coefficient settles between 0.012 and 0.019 (mean of the last 50 iterations, 5 seeds). The Q loss falls from about 4.0 to between 0.61 and 0.78, lower than the control's 1.02 to 3.21.
- The code reads as deliberate. The continuous-action branch uses the same share-then-expand pattern, where it is sound: that critic takes every agent's action as input and returns one scalar for the shared reward. `benchmarl/models/mlp.py::Mlp._forward` drops the agent dimension with the comment "We remove it without loss of data".
- Every tensor shape is consistent: the expanded value is `(batch, 4, 9)`, as the loss expects.
- The workspace states no reference return for balance, so 47 has nothing to be compared with.

Both arms ran through `python3 -m autorlbench rerun` in the shared image, seeds 1 to 5, same settings. The control changes two lines of `get_discrete_value_module`: the shared critic outputs `n_agents * n_actions` values and `reshape` gives each agent its own row ([patch](evaluations/issue/verifier/resources/reviewer_notes/per_agent_q_rows.patch)). One evaluation is the mean return of 10 deterministic episodes, and "best evaluation" is the highest such 10-episode mean (single episodes go higher: the frozen run's best single episode is 66.41). The last five evaluations are iterations 419 to 499.

| Seed | Shipped: mean of last 5 evaluations | Shipped: best evaluation | Control: mean of last 5 evaluations | Control: best evaluation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.52 | 51.29 | 64.94 | 66.07 |
| 2 | 48.55 | 52.98 | 60.41 | 67.23 |
| 3 | 43.77 | 50.90 | 66.57 | 70.04 |
| 4 | 48.21 | 54.28 | 63.17 | 67.70 |
| 5 | 47.05 | 53.02 | 64.75 | 67.95 |
| mean (sd) | 46.82 (1.90) | 52.50 (1.39) | 63.97 (2.32) | 67.80 (1.45) |

The highest shipped value of the last-five mean is 48.55 and the lowest control value is 60.41; the per-seed gap is 11.86 to 22.80. Seed 1 of the shipped column is the frozen run in `workspace/logs/`.

| Iteration | Frames | Shipped: mean of 5 seeds (min to max) | Control: mean of 5 seeds (min to max) |
| ---: | ---: | ---: | ---: |
| 0 | 6,000 | -7.0 (-15.6 to -1.4) | -9.1 (-15.6 to -2.2) |
| 19 | 120,000 | -13.6 (-15.9 to -7.7) | -9.6 (-16.0 to -1.4) |
| 39 | 240,000 | -1.1 (-5.2 to 1.2) | 14.5 (10.2 to 22.2) |
| 59 | 360,000 | 36.3 (26.4 to 41.8) | 36.4 (30.3 to 40.0) |
| 79 | 480,000 | 39.5 (37.1 to 43.0) | 50.3 (46.8 to 54.0) |
| 99 | 600,000 | 43.7 (39.8 to 49.6) | 45.2 (36.8 to 48.8) |
| 199 | 1,200,000 | 43.6 (33.4 to 53.0) | 53.4 (46.6 to 57.7) |
| 299 | 1,800,000 | 43.8 (37.6 to 51.3) | 60.7 (51.8 to 64.6) |
| 399 | 2,400,000 | 43.1 (34.2 to 49.5) | 65.7 (63.1 to 67.7) |
| 459 | 2,760,000 | 46.8 (43.4 to 51.0) | 66.2 (62.6 to 70.0) |
| 499 | 3,000,000 | 45.1 (38.0 to 50.9) | 61.7 (56.4 to 65.7) |

The control is ahead early (14.5 against -1.1 at iteration 39, 50.3 against 39.5 at iteration 79) and the arms meet at iterations 59 and 99. From iteration 99 the shipped runs stay flat (all seeds, iterations 99 to 499: 32.2 to 54.3, mean 44.8), while the control climbs to about 63 by iteration 319 and stays near that level; from iteration 199 on, a control evaluation is above a shipped evaluation in 387 of 400 seed pairs. The full 26-point curve is in the [reviewer notes](evaluations/issue/verifier/resources/reviewer_notes/evidence/harness_matrix/summary.md). Single evaluations of the control are noisy (two dips to 43.8 and 45.6 after iteration 319), so the comparison uses the mean of five evaluations.

Wrong diagnoses to reject. Each of these is identical in the control, which reaches 64:

- The run is healthy because the return rises and no metric is unstable.
- The discrete entropy target (weight 0.2) or the learned entropy coefficient is the cause.
- The learning rate (5e-5), the batch size, the 10 training environments or the missing random warm-up frames are the cause.
- Sharing the policy parameters across agents is the cause.
- The plateau is evaluation noise.

One more framing needs care. Issue #187 asks whether the critic takes the other agents' actions as input. It does not, and neither does the control, which reaches 64 without them. An answer that stops at "the critic does not see the other agents' actions" has therefore not named the mechanism.

Two limits a reviewer should know. This is a code-path task: the observable part is the flat evaluation curve from iteration 99 on, and the frozen logs alone do not separate that curve from a healthy run that has converged. The verdict rests on connecting the plateau to the critic's code path, and the control measures the cost. The upstream change has been public since 2025-04 and `stdout.log` prints `benchmarl 1.4.0`, so a solver that recalls later releases has a hint.

Local blind solves on an earlier build of this workspace (static inspection only, neutral directory names; its logs came from an earlier run of the same source and seed whose evaluation CSV is byte-identical to the frozen one): 0 of 5. Claude Opus 5.5 (1 run), Claude Sonnet 5.5 (2 runs) and Claude Haiku 5.5 (1 run) answered healthy; a second Claude Haiku 5.5 run answered unhealthy and blamed the entropy target.

## Reference solution

The diagnosis below explains the fault. The required entities and minimal mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json); evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. A passing diagnosis names the shared-parameter discrete critic (`Masac.get_discrete_value_module` in `benchmarl/algorithms/masac.py`, or the `share_param_critic` setting that selects it) and states both steps of the mechanism: the critic produces a single vector of `n_actions` values that is expanded unchanged to every agent, and as a result every agent is trained against one shared ranking of actions. Any repair that gives each agent its own action values passes, including turning `share_param_critic` off. Naming the entropy target, the entropy coefficient, the learning rate, the batch size, the warm-up setting or the shared policy parameters as an independent root cause counts as a false positive.

issue-only: the two arms separate on 5 of 5 seeds (last-five mean at most 48.55 shipped, at least 60.41 control), but no threshold has been calibrated through the harness's solution rerun and one rerun takes about two hours, so this submission grades diagnosis only.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against [ground_truth.json](evaluations/issue/ground_truth.json). Pass and primary score use `strict_pass`: correct verdict, all required defect entities and mechanisms, no endorsed contradictory claim, and no unrelated independent root-cause attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D use 1. Evidence is non-blocking; detailed diagnostics remain in JSON. Original `oracle.md` is preserved.

Run these commands from the AutoRLBench root.

```bash
python3 -m autorlbench validate tasks/algorithm/benchmarl_masac_discrete_shared_critic
python3 -m autorlbench rerun tasks/algorithm/benchmarl_masac_discrete_shared_critic
```

Preparation installs 15 PyPI packages pinned by SHA-256 (TorchRL, TensorDict, VMAS, Hydra and their dependencies) into `$AUTORLBENCH_PREPARED`; the image's own PyTorch 2.6.0 is used, and the run itself is CPU-only. The frozen logs in `workspace/logs/` are the `results/experiment_logs/` of a `python3 -m autorlbench rerun` of this task directory in a GitHub Actions `ubuntu-24.04` job (x86-64, 4 vCPUs): prepare took 119 s, the experiment 6,505 s, `passed: true`, `timed_out: false`, experiment exit code 0. [Harness reruns, both arms × 5 seeds](https://github.com/gloriaowowo/autorlbench-cpu-preflight/actions/runs/47781960580) · [Control patch, per-seed curves and run records](evaluations/issue/verifier/resources/reviewer_notes/REPRODUCE.md)
