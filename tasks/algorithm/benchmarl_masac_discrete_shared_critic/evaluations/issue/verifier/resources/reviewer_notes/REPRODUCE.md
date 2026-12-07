# Reviewer notes: control arm and reproduction

Nothing in this directory is mounted into an agent stage.

## Files

| File | What it is |
| --- | --- |
| `per_agent_q_rows.patch` | The two-line control change in `Masac.get_discrete_value_module`: the shared critic outputs `n_agents * n_actions` values and `reshape` gives each agent its own row. Apply with `patch -p1 -d workspace < per_agent_q_rows.patch` from the task directory. |
| `summarize_eval.py` | Recomputes the tables of the README from the CSV files below (standard library only). |
| `evidence/harness_rerun/` | Records of `python3 -m autorlbench rerun` on this task directory in the shared image (shipped source, seed 1). Its `results/experiment_logs/` are the frozen logs shipped in `workspace/logs/`. |
| `evidence/harness_matrix/shipped/seed_N/` | The same harness rerun for seeds 1 to 5 of the shipped source: evaluation CSV, five training CSVs, harness `run.log`, checksums. |
| `evidence/harness_matrix/per_agent_q_rows/seed_N/` | The control arm for seeds 1 to 5: same image, harness, settings and seeds, with `per_agent_q_rows.patch` applied. |
| `evidence/harness_matrix/summary.md` | Output of `summarize_eval.py`. |

## How the ten runs were produced

All ten jobs ran in one GitHub Actions workflow ([run 47781960580](https://github.com/gloriaowowo/autorlbench-cpu-preflight/actions/runs/47781960580)) on `ubuntu-24.04` x86-64 runners with 4 vCPUs. Each job checked out this task at fork commit `8eb20136d93936f0656bd8ca1689430122408036`, ran `python3 -m autorlbench validate`, pulled the digest-pinned shared image and ran `python3 -m autorlbench rerun` with the docker backend. The workspace source, `run_masac_balance.py`, `launch.sh`, `prepare.sh` and `run_spec.json` of that commit are the ones in this package.

Two things were changed inside a job before the rerun, both recorded in `arm_diff.patch`:

- Every job added `"SEED": "<n>"` to the `env` of `run_spec.json`. `launch.sh` defaults to seed 1, so the seed-1 job of the shipped arm runs what the unmodified package runs.
- The control jobs applied `per_agent_q_rows.patch`. `arm_sha256.txt` records the sha256 of `masac.py` after the step: `b41c9745…` for the shipped arm and `7b7768db…` for the control.

All ten reruns ended with `passed: true`, `timed_out: false` and experiment exit code 0. Prepare took 119 to 127 s. The experiment took 6,496 to 6,612 s in seven jobs and 8,154, 8,272 and 10,298 s in the three that landed on slower runners.

## Determinism

Runs are CPU-only with a fixed seed. An earlier run of the shipped source at seed 1 in the same image ([run 47758984555](https://github.com/gloriaowowo/autorlbench-cpu-preflight/actions/runs/47758984555)), started by a different wrapper script with 4 intra-op threads, produced an evaluation CSV that is byte-identical to the frozen one. The control arm has no second run with matching scripts, so its run-to-run reproducibility is unverified. Bitwise reproduction across runners is likely for the shipped source and is not guaranteed.

## Re-running the control

```bash
cp -r tasks/algorithm/benchmarl_masac_discrete_shared_critic /tmp/control_task
patch -p1 -d /tmp/control_task/workspace \
  < /tmp/control_task/evaluations/issue/verifier/resources/reviewer_notes/per_agent_q_rows.patch
sha256sum /tmp/control_task/workspace/benchmarl/algorithms/masac.py   # 7b7768db…5275535e
python3 -m autorlbench rerun /tmp/control_task
```

Set `SEED` in the `env` of `run_spec.json` to run another seed.

## What the evidence does and does not show

- Shown: with identical settings and seeds, the shipped critic ends 11.9 to 22.8 lower per seed on the last-five mean evaluation return, with no overlap between the arms over 5 seeds.
- Shown by code reading: all agents receive the same action values on this path.
- Not measured: the behavioural reason for the plateau (for example all agents choosing the same motion). No rollout was inspected.
- Seeds 1 to 5 were fixed before the matrix was launched and all ten runs are reported; none was dropped.
