# Reviewer notes: control arm and reproduction

Nothing in this directory is mounted into an agent stage.

## Files

| File | What it is |
| --- | --- |
| `decoder_copy.patch` | The one-function control change: `SubprocEnvWorker._decode_obs` returns copies for the leaves of a nested observation. Apply with `git apply` from the workspace root. |
| `check_retained_obs.py` | A check with no learning: keep a Dict observation from `ShmemVectorEnv`, step the environments three times, report whether the kept arrays changed. Prints one `ARM_CHECK` JSON line. |
| `evidence/harness_rerun/` | Records of `python3 -m autorlbench rerun` on this task directory in the shared image. Its `results/experiment_logs/` are the frozen logs shipped in `workspace/logs/`. |
| `evidence/first_image_run/shipped/` | An earlier three-seed run of the shipped (defective) source in the same shared image. |
| `evidence/first_image_run/decoder_copy/` | The control arm: same image, seeds, script and settings, with `decoder_copy.patch` applied. |
| `evidence/first_image_run/*.first_run.*` | The training and launch scripts used by the first image run. They differ from the packaged scripts in logging only (see below). |

## The two arms of the first image run

Both arms ran in one GitHub Actions workflow on `ubuntu-24.04` x86-64 runners, inside the digest-pinned shared image, CPU only, with `--network=none` for training. Each arm exported the tracked files of Tianshou `628b8d3`, and the control arm applied `decoder_copy.patch` before training. `provenance/workspace_sha256.txt` records the sha256 of `subproc.py` for each arm; `provenance/arm_check.log` holds the `ARM_CHECK` line (`any_changed: true` for the shipped source, `false` for the control).

The scripts of that run and the packaged scripts differ in logging only: the packaged `train_ppo_goal.py` prints a `run {...}` header, adds `elapsed_sec` to each evaluation row, writes the last evaluation round even when training aborts, and has a more neutral docstring and assert message; the packaged `launch.sh` takes the log directory from `LOG_DIR` and sets the three CPU environment variables that the first run passed through `docker run -e`. Model construction, seeding, hyperparameters and the training call are unchanged, and the shipped-source arm of the first run matches the harness rerun to the last digit for every evaluation value of epochs 0 to 8.

The control job landed on a runner with a different kernel build (`7.0.0-1018-aws`, against `7.0.0-1020-azure` for the harness rerun). Its epoch-0 evaluation, taken before any training, differs from the shipped-source runs from the 8th significant digit on (seed 0: -7.007000804 against -7.007000787). The arms therefore differ by the patch and by this hardware-level float noise.

## Re-running the control

```bash
cp -r tasks/environment/tianshou_ppo_shmem_dict_obs_alias/workspace /tmp/control_ws
(cd /tmp/control_ws && git apply /path/to/decoder_copy.patch)
# inside the shared image, with the prepared pysite on PYTHONPATH:
LOG_DIR=/tmp/control_logs bash /tmp/control_ws/launch.sh
```
