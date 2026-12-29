# Shared-memory Dict observations returned as views: PPO stores obs equal to obs_next and ends in NaN

Training a (64, 64) tanh MLP actor-critic with Tianshou PPO on online FetchReachDense-v4 rollouts collected through `ShmemVectorEnv`: each seed peaks between -0.64 and -0.95 mean evaluation return within epochs 3 to 5, drifts down to between -1.23 and -1.53 by epoch 9 while evaluation success stays at 100%, and aborts on NaN policy outputs during epoch 10 of 25.

| | |
| --- | --- |
| **Author** | Yuanyuan Tan |
| **Affiliation** | Independent |
| **Type** | Environment |
| **Domain** | Robotics |
| **Tags** | `vector-env` `shared-memory` `observation-aliasing` `nan-divergence` `cpu` |
| **Framework** | Tianshou (PPO) at commit `628b8d3`, PyTorch 2.8.0, Gymnasium 1.2.3, Gymnasium-Robotics 1.4.2, MuJoCo 3.3.7 |
| **Run time** | 12 minutes for the three-seed buggy run in the shared image (698 s, about 3.8 minutes per seed until the abort), including evaluation |
| **Resources** | 4 x86-64 CPU cores, 0 GPUs |

## Difficulty

This is a real upstream defect: the workspace is Tianshou at `628b8d3`, the base commit of [thu-ml/tianshou#1309](https://github.com/thu-ml/tianshou/pull/1309), which repaired it on 2026-11-28. The defect sits two layers below the training script, in the subprocess worker that decodes shared-memory observations (`tianshou/env/worker/subproc.py::SubprocEnvWorker._decode_obs`). For a Dict observation it returns the leaf arrays as views of the worker's shared buffer. The collector keeps the previous observation across the next environment step, so by the time a transition is stored its `obs` already shows the next state. Every training transition has `obs == obs_next` for the `observation` and `achieved_goal` keys, and the action is paired with the state one step later (established by reading the code path; the direct measurement in the reviewer notes is at the vector-environment level).

Nothing fails loudly at first, and the visible symptoms point elsewhere:

- The run learns. A likely reason is that consecutive FetchReach states are close, so the shifted pairs still carry signal. The mean evaluation return rises from about -7 to about -1 within three epochs, and evaluation success is 100% from epoch 2 until the abort.
- The end of each run is a `ValueError` from `torch.distributions.Normal` on NaN `loc` or `scale` values. That reads as a numerical-stability or optimiser problem (learning rate, log-std, missing observation normalisation, gradient clipping).
- The collector does `last_obs_RO = copy(obs_next_RO)`, which looks like a defensive copy. It is a shallow copy of an object array of dicts, so the shared views survive it.
- A flat Box observation hides the defect entirely, because `np.stack` in `BaseVectorEnv.step` copies top-level arrays. Tianshou's own MuJoCo PPO example, from which the hyperparameters come, is therefore unaffected.
- Evaluation uses `DummyVectorEnv`, so the evaluation numbers are measured correctly and give no direct hint about data collection.

The horizon is 25 epochs on 8 training environments. An epoch is nominally 20,000 environment steps and in practice 20,480 (ten collections of 2,048), so a full run is 512,000 steps per seed, with 20 evaluation episodes after every epoch. Seeds 0, 1 and 2 run back to back from one launch script.

Evaluation of the frozen buggy run (`workspace/logs/seed_*/eval.jsonl`), and of the control arm in which only the decoder returns copies (same image, seeds and settings):

| Epoch | Shipped s0 | Shipped s1 | Shipped s2 | Control s0 | Control s1 | Control s2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | -7.01 (5%) | -6.81 (10%) | -6.69 (10%) | -7.01 (5%) | -6.81 (10%) | -6.69 (10%) |
| 1 | -2.76 (50%) | -2.35 (95%) | -3.60 (10%) | -3.47 (15%) | -2.09 (100%) | -3.35 (40%) |
| 2 | -1.39 (100%) | -1.06 (100%) | -1.23 (100%) | -1.13 (100%) | -0.88 (100%) | -1.30 (100%) |
| 3 | -1.08 (100%) | -0.64 (100%) | -1.02 (100%) | -0.62 (100%) | -0.78 (100%) | -0.50 (100%) |
| 4 | -0.95 (100%) | -0.77 (100%) | -0.85 (100%) | -0.47 (100%) | -0.45 (100%) | -0.78 (100%) |
| 5 | -1.01 (100%) | -1.31 (100%) | -0.77 (100%) | -0.69 (100%) | -0.52 (100%) | -0.69 (100%) |
| 6 | -0.97 (100%) | -1.29 (100%) | -0.89 (100%) | -0.55 (100%) | -0.83 (100%) | -0.75 (100%) |
| 7 | -1.19 (100%) | -1.12 (100%) | -1.11 (100%) | -0.47 (100%) | -0.48 (100%) | -0.58 (100%) |
| 8 | -1.46 (100%) | -1.19 (100%) | -1.12 (100%) | -0.40 (100%) | -4.67 (0%) | -0.45 (100%) |
| 9 | -1.23 (100%) | -1.51 (100%) | -1.53 (100%) | -0.53 (100%) | -3.41 (0%) | -0.54 (100%) |
| 10 | aborted | aborted | aborted | -3.75 (0%) | -2.89 (5%) | -1.07 (100%) |
| 11 | | | | -2.89 (5%) | -2.48 (60%) | -0.74 (100%) |
| 12 | | | | -2.21 (100%) | -1.73 (100%) | -0.44 (100%) |
| 15 | | | | -0.87 (100%) | -0.49 (100%) | -0.59 (100%) |
| 20 | | | | -0.53 (100%) | -0.49 (100%) | -0.59 (100%) |
| 25 | | | | -0.53 (100%) | -0.54 (100%) | -0.52 (100%) |

Each cell is the mean return of 20 evaluation episodes, with the share of episodes that end in success in brackets. Epoch 0 is the evaluation before training and is identical in both arms at the shown precision (the raw values differ from the 8th significant digit on; the control job ran on a runner with a different kernel build). All three shipped runs abort with a `ValueError` on NaN `Normal` parameters while training epoch 10 (between 184,320 and 204,800 of 512,000 environment steps). All three control runs complete 25 epochs and end at 100% success.

The control is not smooth: seeds 0 and 1 drop to -3.75 and -4.67 with 0% success around epochs 8 to 11. Success is back at 100% by epoch 12 and the return is back near -0.5 by epoch 17 (seed 0) and epoch 15 (seed 1). The same PPO settings are therefore capable of a transient collapse on their own. With correct transitions the run recovers; with shifted transitions it ends in NaN in 3 of 3 seeds.

Local blind solves on an earlier build of this workspace (static inspection only, neutral directory names, one run each): Claude Opus 5.5 and Claude Fable 5.2 named the decoder; Claude Sonnet 5.5 and Claude Haiku 5.5 did not.

## Reference solution

The diagnosis below explains the fault. The required entities and minimal mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json); evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. A passing diagnosis names the shared-memory observation decoder (`SubprocEnvWorker._decode_obs` / `ShArray.get` in `tianshou/env/worker/subproc.py`) and states both steps of the mechanism: nested Dict observations come back as views of the shared buffer, and the observation retained by the collector is overwritten by the next step so stored transitions have `obs` equal to `obs_next`. Naming an optimiser, learning-rate, log-std, normalisation, reward or evaluation setting as an independent root cause of the abort counts as a false positive.

issue-only: the control separates on 3 of 3 seeds, but it dips to 0% success mid-run in two of them and no threshold has been calibrated through the harness rerun, so this submission grades diagnosis only.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against [ground_truth.json](evaluations/issue/ground_truth.json). Pass and primary score use `strict_pass`: correct verdict, all required defect entities and mechanisms, no endorsed contradictory claim, and no unrelated independent root-cause attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes; entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON. Original `oracle.md` is preserved.

Run these commands from the AutoRLBench root.

```bash
python3 -m autorlbench validate tasks/environment/tianshou_ppo_shmem_dict_obs_alias
python3 -m autorlbench rerun tasks/environment/tianshou_ppo_shmem_dict_obs_alias
```

Preparation installs pinned PyPI wheels for the simulation stack into `$AUTORLBENCH_PREPARED/pysite`; the run itself is offline and CPU-only. The frozen logs in `workspace/logs/` are the `results/experiment_logs/` of a `python3 -m autorlbench rerun` of this task directory in a GitHub Actions `ubuntu-24.04` job (x86-64, 4 vCPUs): prepare took 88 s, the experiment 698 s, `passed: true`, `timed_out: false`, experiment exit code 1 (the three aborts). An earlier run of the same source in the same image, with scripts that differ in logging only, produced the same evaluation values to the last digit for epochs 0 to 8 of all three seeds. [Harness rerun](https://github.com/gloriaowowo/autorlbench-cpu-preflight/actions/runs/47775326309) · [Both arms in the shared image](https://github.com/gloriaowowo/autorlbench-cpu-preflight/actions/runs/47769592970) · [Control patch, alias check and run records](evaluations/issue/verifier/resources/reviewer_notes/REPRODUCE.md)
