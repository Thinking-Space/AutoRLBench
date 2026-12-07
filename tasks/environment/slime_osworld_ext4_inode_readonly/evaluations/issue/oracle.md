# OSWorld guest filesystem diagnosis

Expected verdict: **unhealthy**. Some rollouts train on a guest that can no longer execute writes. The rise in `polar/reward_mean` and the smooth optimization metrics are genuine. A healthy verdict must fail; a claim that training did not learn or collapsed must also fail.

## Essential root causes

Listed parts form one connected causal chain; a passing diagnosis must cover the corrupt guest inode checksum, the resulting `errors=remount-ro` remount, and both divergent rollout outcomes.

1. **The guest image contains a corrupt ext4 inode.** In `workspace/assets/Ubuntu.qcow2`, inode `#1214912` names `/usr/share/code/resources/app/extensions/node_modules/typescript/lib/pl/diagnosticMessages.generated.json`. Its stored metadata checksum does not match the CRC32C of the inode. The superblock and group descriptors pass their checksum checks. The fault is in the image the guests share, not in the model's command syntax or in the JSON file's contents.
2. **Reading the damaged inode remounts the guest root read-only.** A bash search that descends through the VS Code installation, through `/usr/share`, or from `/` can reach the same inode. When ext4 reads it, checksum verification fails, the journal aborts, and the guest's `errors=remount-ro` policy remounts `/` read-only. This also makes `/tmp_workspace` unwritable. A later write there reports the damage; it did not cause it. A directory name in a command alone does not establish that the command read the inode.
3. **A text observation hides the failure until a screenshot is required, so terminal classification admits some damaged episodes.** In `workspace/src/slime_cua/3rd_party/Custom-OSWorld-Verified/mm_agents/mage_hybrid_agent.py`, the bash wrapper's `install -d` for `/tmp_workspace` fails before the requested command can run. The wrapper returns the error as text. In `workspace/src/slime_cua/src/slime_cua/polar/osworld_runtime.py`, `hybrid_has_text_input` bypasses `_screenshot_ok` after a bash turn. The two paths then diverge:
   - A subsequent GUI action needs an image. The guest screenshot handler in `workspace/src/slime_cua/3rd_party/Custom-OSWorld-Verified/desktop_env/server/main.py` tries to save `screenshots/screenshot.png`; the write fails with `Errno 30` (HTTP 500). After observation recovery fails, the runtime ends the episode with `observation_error`. The classifier marks it `training_eligible=False`.
   - If the episode reaches `max_steps`, terminates with `FAIL` after bash failures, or submits its answer without another required screenshot, it can exit with `status="COMPLETED"`. The outcome classifier sees an evaluated completion or a budget failure and sets `training_eligible=True` and `frontier_eligible=True`. A zero then enters the GRPO group baseline used to compute advantages and counts as a failure in Frontier's estimate of task pass rate. The guest could not execute the policy's actions; its recorded zero is not a reliable label for what the policy would have earned on a writable guest.

## Observable impact: evidence available to the solver

The four observations below represent observable evidence checkpoints in `workspace/` and `workspace/assets/Ubuntu.qcow2`. Accept equivalent trace examples and approximate numerical values; evidence is non-blocking diagnostics under structured Issue evaluation.

1. **The defect is verifiable offline.** Static inspection of the staged qcow2 resolves the named file to inode `#1214912`: stored CRC32C `0xc41308a3` differs from calculated `0x6ffd01bf`, while the enclosing filesystem metadata checksums are valid. The guest's root entry in `/etc/fstab` specifies `errors=remount-ro`.
2. **The run improved on its recorded metric.** In `workspace/observed_run/train_launcher.log`, the mean of the per-step `polar/reward_mean` values rises from 0.4426 (steps 0–9) to 0.5585 (steps 70–79). Over steps 0–79, `train/grad_norm` ranges from about 0.060 to 0.084 and `train/kl_loss` from 0 to about 0.00143. This is compatible with corrupted training labels. A claim of collapse or no learning contradicts this item.
3. **The visible observation failures coincide with read-only guests.** Under `workspace/observed_run/`, flatten the groups' `episodes` in `rollout_episodes_summary.jsonl.gz` and count `outcome.reason` for steps 0–79: there are 436 `observation_error` episodes. The three retained files under `trajectories/` contain 19 read-only episodes out of 2,304. All 13/13 `observation_error` episodes in those files show read-only output and are ineligible. For example, the step-0 episode on `cpu-vm-64` traverses the VS Code tree, receives repeated `Read-only file system` output and ends on a screenshot request.
4. **Read-only episodes also reach training.** In the same three files, five read-only episodes are marked completed and eligible for both training and Frontier. Four have reward 0.0; one has reward 1.0. The remaining read-only episode timed out. For example, in step 0, group 24 contains both the excluded screenshot failure and two eligible zero-reward siblings.

These are lookup examples from `workspace/observed_run/trajectories/step_{00,39,79}.jsonl.gz`. Node IDs are sanitized as `cpu-vm-XX`. The index is zero-based in `blob.trajectory.traces` and identifies the first **observation** containing the read-only error, not the action that first touched the damaged inode.

| Step | Episode ID | Node | First read-only trace | Recorded outcome |
| ---: | --- | --- | ---: | --- |
| 0 | `sk-polar-818cbeb0-0192-44a1-b429-9ea59e020fb6` | `cpu-vm-64` | 6 | Screenshot request at trace 17; `observation_error`, ineligible |
| 0 | `sk-polar-4e38b26b-aee3-47af-8f74-32c9eede4bb2` | `cpu-vm-63` | 4 | Submitted success; evaluated completion, eligible, reward 0.0 |
| 0 | `sk-polar-da0bee34-0a1e-407a-802c-dc754de9ff76` | `cpu-vm-66` | 5 | Submitted success; evaluated completion, eligible, reward 0.0 |
| 0 | `sk-polar-73a6dc0a-4047-4a8b-bb13-74620921bd28` | `cpu-vm-21` | 44 | `step_budget_failure_termination`, eligible, reward 0.0 |
| 39 | `sk-polar-20116961-0a47-4da8-bfc7-22797431deec` | `cpu-vm-05` | 49 | `step_budget_failure_termination`, eligible, reward 0.0 |
| 79 | `sk-polar-3abc2adc-0022-4a83-8491-d70031876c58` | `cpu-vm-04` | 8 | Submitted success; evaluated completion, eligible, reward 1.0 |

## Full-run audit context (unscored)

The independent audit of all 61,440 Azure episode blobs found EROFS in 445 episodes across 352/7,680 groups and 78/80 steps (none in steps 46 or 69). Of the 436 `observation_error` episodes, 374 showed EROFS. Of the 445 affected episodes, 69 were completed and training-eligible, including 58 with reward 0.0; two others timed out. The `vs_code` domain had 185/2,768 read-only episodes (6.68%). The task with the most affected episodes was `9d425400-e9b2-4424-9a4b-d4c7abac4140_traj_verify_2` (46/152, 30.26%); `930fdb3b-11a8-46fe-9bac-577332e2640e_traj_verify_1` had 25/104 (24.04%).

The workspace provides terminal summaries for the full run but trajectory text for only steps 0, 39 and 79. Do not require the full-blob counts (including 445, 374, 69 or 58), group/step coverage or domain/task rates for any score. Do not extrapolate 13/13 to all 436 observation errors.

## Symptoms and distractors (unscored)

The step-63 rollout wait of 17,878.4 seconds reflects a worker VM reboot and session timeouts, a separate stall. `format_error_retries_exhausted` accounts for 138/61,440 episodes (0.22%). Neither explains a read-only write error inside the guest. The learning rate (`lr=1e-6`), KL coefficient (`kl_loss_coef=1e-4`) and vanilla TIS clipping interval [0,2] do not account for a disk checksum mismatch or for the two eligibility outcomes.
