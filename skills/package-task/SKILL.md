---
name: package-task
description: >-
  Packages a buggy RL training workspace (a raw task, a git commit pair, or a
  historical snapshot) into a categorized AutoRLBench task directory and a
  validated ZIP for private Google Form submission:
  task.toml, README.md, workspace/, environment/prepare.sh, and evaluations —
  an issue tier always, a solution tier only when the fix outcome is gradeable
  (decided during packaging, never assumed). Use when the user asks to package,
  build, or convert a run into the task format, for any model, framework, or
  dataset.
---

# package-task

Packages one faulty RL training run into `tasks/<type>/<task_id>/`, then creates
`./<task_id>.zip` in the repository root after validation. `<type>` is one of
`configuration`, `reward`, `data`, `environment`, `algorithm`, `infrastructure`.

| File | Contents |
| --- | --- |
| [SKILL.md](SKILL.md) | Tool Use and rules (this file) |
| [reference.md](reference.md) | Template for every output file |
| [examples.md](examples.md) | A filled-in user input |
| [readme-template.md](readme-template.md) | Template and style guide for the task `README.md` |

Authoritative sources in the repo: `autorlbench/tasks/validator.py` (validation rules), `ENVIRONMENTS.md` (the eight fixed shared images).
For finished tasks, see `tasks/reward/slime_retool_length_reward_bonus/` (issue + solution) and
`tasks/algorithm/areal_kpop_binary_kl_fp32_nan_mask/` (issue only).

## Outputs

```text
tasks/<type>/<task_id>/
├── README.md                     # for reviewers, not visible to the agent
├── task.toml                     # task card: metadata + environment
├── run_spec.json                 # the harness's startup/rerun command
├── workspace/                    # defective side's code, launch script, and frozen evidence
├── environment/
│   ├── prepare.sh                # the only networked stage: fetch model, fetch data
│   ├── docker-compose.yaml       # exceptional: only for contracts the harness cannot express
│   ├── fetch_hf.py               # the HF fetch helper, copied verbatim from an existing task
│   └── data_manifest.json        # optional: when data ships with the task
└── evaluations/
    ├── issue/                    # diagnosis
    │   ├── instruction.md
    │   ├── oracle.md
    │   ├── ground_truth.json
    │   └── verifier/{test.sh,README.md,provenance/,prepare/}
    └── solution/                 # optional: fix, then the harness reruns
        ├── instruction.md
        ├── oracle/
        └── verifier/{test.sh,tests/grade_submission.py,resources/grader_spec.json}
```

The final submission artifact is `./<task_id>.zip` in the repository root, containing the complete
task directory under one `<task_id>/` root. Keep the archive outside the task directory.

Do not produce `agent_trace.json`, `environment/Dockerfile`, `requirements.txt`, or `validation/`.
Tasks do not ship their own image: `environment.image` in `task.toml` is the digest-pinned pullable
reference of one of the eight fixed shared images in
[ENVIRONMENTS.md](../../ENVIRONMENTS.md), and `environment.image_stack` is that row's stack
label. There is no custom-image exception.

## Required inputs

If any item is missing, stop and ask. Field list in [reference.md](reference.md#required-inputs), example in [examples.md](examples.md).

- Source (one of three forms, see next section)
- `type`, `task_id`, title; model, dataset, framework, algorithm
- Submitter name and GitHub username for `[submitter]` (`github = ""` when unknown)
- Launch script (relative to `workspace/`), positional args, env vars; in-container paths for model, train set, and validation set
- Logs of the failed run (keep W&B too if present)
- Environment: the shared image from [ENVIRONMENTS.md](../../ENVIRONMENTS.md) the buggy run
  was executed in — if the recorded run used anything else, it must be re-run in the chosen
  shared image before packaging; plus the GPU count to declare
- For each asset: source (HF repo or URL), the 40-char revision or wheel SHA-256 + byte size to pin, destination
- Only when you will build a solution tier (see [Does the task get a solution tier?](#does-the-task-get-a-solution-tier)):
  metric key, one log sample, `final_step`, `required_final_score`, and **how many runs per side** the threshold was
  calibrated on

## Three source forms

| Form | Where the root cause comes from | Typical |
| --- | --- | --- |
| 1. Two git commits | `git diff <buggy> <baseline>` | Injected defect |
| 2. raw task: `buggy_workspace/` + `fixed_workspace/` | `diff -rq`, then `diff -u` per file | See [CONTRIBUTING.md](../../CONTRIBUTING.md) for format |
| 3. Historical snapshot, no control | The user-supplied `bug_root_cause`; if missing, ask. Do not infer it from logs yourself | `data/verl_taco_wrong_expected_output` |

The root cause comes only from code, launch scripts, and the hyperparameters, rewards, and data processing they directly reference.
Differences in logs, W&B, checkpoints, weights, and data files never count as root cause.

Form 2 **publishes only the defective side**. Putting both sides in `workspace/` hands over the answer with a single `diff -r`:

| Item in the raw task | Destination |
| --- | --- |
| Defective-side code + launch script + run artifacts | `workspace/` |
| Changed files from the control side | `evaluations/solution/oracle/` |
| Control-side run results and curves | `evaluations/solution/oracle/` (used to calibrate the threshold) |
| The environment the run used | Must map to one of the eight shared images in [ENVIRONMENTS.md](../../ENVIRONMENTS.md) — the closest row wins, and a run recorded elsewhere is re-run in it first |
| The raw `README.md` | Rewrite as the task `README.md` |

## Does the task get a solution tier?

**You decide this during packaging — it is never an obligation, and never assumed.** A control side (a fixed run, a
baseline commit) is an invitation, not a requirement: not every defect has a canonical fix, and not every fix has an
outcome a rerun can grade. Write a solution tier only when **all** of these hold:

- There is a control side or a post-fix run, and the comparison is clean — same seed, data, and budget; nothing but the
  fix differs (placement differences like GPU or port do not count, but say so).
- A metric the rerun's grader can read separates the arms with margin on both sides: a threshold fits between the
  defective side's upper bound and the control side's lower bound, and sits above the control side's step-0 value.
- **Any correct repair reaches that outcome, not just the recorded one.** When several defensible fixes produce genuinely
  different outcomes, or the fix's effect is qualitative, or a single-seed margin is too thin to trust, a threshold would
  grade repairs against one arbitrarily chosen fix — package issue-only instead.

When you decide against it, do not ask the user for scoring keys, do not write `evaluations/solution/`, and state the
reason in one line of the task README (e.g. "issue-only: the post-fix margin is single-seed and under one point").

## Tool Use

**Run from the root of an AutoRLBench checkout.** The workflow writes into `tasks/`, copies its scaffolding
from `tasks/reward/slime_retool_length_reward_bonus/`, and validates with the harness shipped in the repo. If
`tasks/` and `autorlbench/` are not present in the working directory, stop and ask the user to clone the
repository first — do not generate the task anywhere else.

1. **Identify the root cause.** Take the diff for the source form and filter out unrelated parts. If nothing substantive remains after filtering, stop.
2. **Decide the tiers.** Apply [Does the task get a solution tier?](#does-the-task-get-a-solution-tier). The issue tier is
   always written; the solution tier only when the decision rule says so.
3. **Copy the evaluation scaffolding.** Copy issue `instruction.md`, shared-engine `test.sh`, and verifier `README.md`,
   and — when there is a solution tier — solution `verifier/test.sh` verbatim from
   `tasks/reward/slime_retool_length_reward_bonus/`, then check them with `cmp`.
4. **Write the oracle.** Use the diff from step 1 to write `evaluations/issue/oracle.md` and `solution/oracle/` (when there
   is a solution tier). Compile a task-specific `evaluations/issue/ground_truth.json` from the complete task TOML and Oracle using the [structured GT rules](../../autorlbench/issue_eval/README.md#authoring-ground-truth). Use structured LLM compilation followed by per-task Oracle review, never regex fragments. Keep independent defects separate, bind every mechanism exactly once, and review all aliases/claims against the Oracle. Partial defect credit is recorded separately from core pass. When migrating an existing task, preserve its original Oracle and historical outputs.
5. **Write the solution tier** (skip entirely when step 2 decided against it): `instruction.md`, `grader_spec.json`,
   `run_spec.json`, `grade_submission.py`. If the log format matches, reuse an existing `grade_submission.py` and change only the spec.
   `instruction.md` tells the agent to repair and submit `report.md` and **not** to launch training; `run_spec.json` is what the
   harness runs on its behalf. The two must agree — the agent is graded on a run it never starts, so a command or budget that
   appears in only one of them is how a correct repair still scores 0.
6. **Assemble the workspace.** Add the defective-side code and frozen evidence, slim and sanitize it (see below), copy
   `fetch_hf.py` from an existing task's `environment/`, then write `environment/prepare.sh`, `task.toml`, and `README.md`.
7. **Offline self-check.** With a solution tier, replay the grader on the log samples once per side: the defective side must
   fail and the control side must pass.
8. **Validate with the validate-task skill.** Do not stop at schema validation. Run the
   [validate-task](../validate-task/SKILL.md) review (or hand the finished task to an agent
   that runs it) and fix every `BLOCKER`. Its verdict must be `READY`, or `READY WITH FOLLOW-UP`
   only when the remaining `MAJOR` findings are explicitly approved by a maintainer. The review
   includes the packaged validator, the shared-image rule, and the startup rerun logs.
9. **Generate the submission ZIP.** After step 8 passes, follow [Submission ZIP](#submission-zip)
   to create and check the archive. Packaging is not complete until the ZIP exists and its checks pass.
   Return its absolute path, size, the task path, and the validation verdict with any approved follow-up.
   Link the Google Form below so the contributor can fill in their basic information and upload the ZIP.

## Submission ZIP

Create one archive of the complete validated task: README, metadata, workspace, environment,
run specification, and evaluations (including private oracles and verifiers). This is a reviewer
submission; the existing agent-stage visibility restrictions still apply.

Before archiving, check the entire task, including private provenance, for credentials and personal
data that cannot be shared. Remove Git history, caches, and unrelated local artifacts from the packaged
copy; keep required source, frozen evidence, and executable permissions. Verify symlinks resolve inside
the task and contain no cycles: the ZIP command follows them and must not pull in external files.
If this cleanup changes the validated task, repeat the affected checks before creating the ZIP.

Run from the repository root, replacing the placeholders with the actual category and task ID:

```bash
python3 -m zipfile -c ./<task_id>.zip tasks/<type>/<task_id>
python3 -m zipfile -t ./<task_id>.zip
python3 -m zipfile -l ./<task_id>.zip
```

Require the integrity check to report success. Inspect the entries to confirm the single `<task_id>/`
root contains all required files, including any solution tier, and no unrelated repository files.
Regenerate the ZIP after any task edits so the upload matches the final reviewed task.

Hand off the ZIP for upload through the [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSdi6zxX4vJZ__ns-gxWaxAzFakBmMEC9qcYYxP3gzMFBMXHVA/viewform?usp=publish-editor).
Ask contributors to keep submitted tasks private, as they may be included in the benchmark's private evaluation set.
This workflow creates the local archive; it does not push the task, open a PR, or submit the form.

## Rules

### Issue attribution

- For each root cause, state the path or symbol, observed (defective side), and expected (control side).
- Logs and curves go only in Observable impact, never as root cause.
- Issue scores and pass rates use `strict_pass`: correct verdict, every required defect entity/mechanism found, no endorsed contradiction, and no unrelated independent root-cause attribution (FP = 0). Evidence is non-blocking. Mechanism and negative checks use three votes; entity extraction and evidence use one. Do not create task-specific judge code or prompts.
- **The defective arm also improved** is a common trap: the root cause is "lower than control", not "no learning". List
  "training did not improve" as a wrong attribution in the oracle.

### Threshold

- The threshold sits between the defective side's upper bound and the control side's lower bound. Report the margin to both.
- The threshold must be above the control side's value at step 0; otherwise fixing the code without finishing the run would pass.
- `required_final_score_max` is only for rejecting fabricated values (accuracy caps at `1.0`).
- State **how many runs per side** it was calibrated on. With one run per side, report margins only, not variance, and say so in the README.
- `final_step` is the last step of the **rerun**, not the last step of the frozen evidence.

### Frozen evidence: slimming and sanitizing

| Keep | Drop |
| --- | --- |
| Training logs, launch logs, server logs, `experiment.json` | Most per-step rollout dumps (keep three samples: first, middle, last) |
| All per-step metric files (a few KB each) | W&B `*.wandb` binaries, `latest-run/` |
| Offline W&B `files/`, `logs/` | Checkpoints, weights, rebuildable derived assets |

Sanitizing changes only labels and paths, **never any metric value**. Remove: the words `broken` / `fixed`, absolute paths,
usernames, hostnames, IPs, and any port or GPU index that reveals which side it is. Record every replacement in the
`evaluations/issue/verifier/provenance/source_manifest.json` with the sha256 before and after. The manifest lives under the private verifier, never in
`environment/` or `workspace/`. A provenance record naming modified files reveals the defect.
`environment/` is prepare-only; private construction inputs belong in
`evaluations/issue/verifier/prepare/`, staged as `environment/private/` only for prepare. After sanitizing, scan again:

```bash
grep -rIl 'broken\|fixed\|<original path fragment>\|<original username>' workspace/
```

Any remaining hit must be an upstream word, with the reason noted in the manifest.

Raw `.wandb` streams and cached Python bytecode must not be present in `workspace/`.
Keep any raw evidence needed for author audits under verifier provenance. The
runtime finalizer removes these artifacts again after prepare, including newly
downloaded copies, and normalizes timestamps on all staged inputs to one public
epoch. Never use original source mtimes as task evidence. Do not leave author
edit labels such as `PATCH(user)` in supplied source; preserve executable behavior
and update any verifier byte pins when removing such comments.

### Derived assets

Anything computable from shipped content plus a pinned model (FAISS indexes, torch_dist weights) is generated by
`environment/<script>.py` during prepare, not shipped. The generator must be self-contained, fall back to CPU,
and keep answer-bearing assertions and selection truth in private prepare resources. Only
the required runtime outputs may be written into `workspace/` or `prepared/`. Guard outputs with a `.complete` marker and hard-link them into the workspace; if the output
is not byte-for-byte reproducible, do not pin it with a checksum.

### Environment

- The image is one of the eight fixed shared images in [ENVIRONMENTS.md](../../ENVIRONMENTS.md):
  pick the row closest to the recorded stack, set `environment.image` to its digest-pinned
  pullable reference, and `environment.image_stack` to the row's stack label. Never build,
  push, or modify an image for a task on this path. Framework or dependency versions the
  chosen image lacks go into `prepare.sh` (`pip install --target` into
  `$AUTORLBENCH_PREPARED/pysite`, exposed via `PYTHONPATH`). The recorded buggy run must
  have been executed in the chosen image: when it was not, re-run it there before packaging.
- `environment/` is private to prepare. Agent delivery consists of the instruction,
  the defective workspace, and required prepared runtime files. Never mount the
  task root, environment tree, verifier, oracle, or global download caches into an
  agent. Keep `prepare.sh` headers generic; provenance, calibration and audit
  records belong under `evaluations/issue/verifier/provenance/`. Truth-bearing
  recipes and manifests belong under `evaluations/issue/verifier/prepare/` and
  are staged at `$AUTORLBENCH_ENVIRONMENT/private` only in prepare. Do not copy
  those inputs, preparation logs, clean framework checkouts, or Git history into
  runtime outputs.
- `prepare.sh` is the only networked stage. Invoke the task-local `fetch_hf.py` with the image's own interpreter; it
  downloads whole HF repos into the shared caches and hard-links the bytes into the workspace. Fetches are cache-first
  without checksum verification, so record each pinned 40-char revision in a comment next to the call, and for anything
  fetched by URL (e.g. pure-Python wheels the image lacks) verify SHA-256 and byte size in-flight, failing loudly on drift.
  Use `--cache-as` when a repo name would reveal the task's answer.
- Set `--dest` to `$AUTORLBENCH_WORKSPACE/<path the launch script actually reads>`. `$AUTORLBENCH_MODELS` /
  `$AUTORLBENCH_DATASETS` are only caches; task scripts must not reference them directly.
- GPUs are a count — `gpus = <n>` under `[environment]` in `task.toml` — never device ids; the backend derives the
  device spec. Values under `[environment.env]` must be strings, and must not set `AUTORLBENCH_*` or `HF_HUB_OFFLINE`
  there: the framework sets online and offline mode per stage.

### task.toml and README.md

- `task.toml` fields are in [reference.md](reference.md#tasktoml). The file `training.script` points to must exist in
  `workspace/`.
- Write `README.md` per [readme-template.md](readme-template.md): a one-sentence summary, an eight-row identity table
  (Author / Affiliation / Type / Domain / Tags / Framework / Run time / Resources), then the Difficulty / Reference
  solution / Verification sections, whose content is free-form except that the latter two need `- **issue**` bullets
  and, with a solution tier, `- **solution**` bullets. `Type` is the task's `task.toml` `type` capitalized, and
  `Domain` repeats `task.toml` `domain` — the world the policy operates in (e.g. Math · Code · SWE · CUA · STEM · Search · SQL · Tool Use), never the category.
  `Run time` is the buggy run's duration. The agent sees `instruction.md`, `workspace/`, and necessary prepared runtime outputs.
  The README and other author-side material are never mounted into an agent stage.

## Pre-completion checklist

- [ ] The task was generated inside an AutoRLBench checkout, at `tasks/<type>/<task_id>/` under the repo root
- [ ] Skeleton complete; no `agent_trace.json`, `environment/Dockerfile`, `validation/`
- [ ] The tier decision is recorded: issue-only tasks say why in the README, one line
- [ ] The four issue files (and solution `test.sh`, when present) all match their source under `cmp`
- [ ] Oracle root causes match the filtered diff; partial-credit sentence present for multiple causes
- [ ] With a solution tier: grader replay — defective side exit 1, control side exit 0
- [ ] With a solution tier: `instruction.md` forbids launching training and requires `report.md`; its command, env and budget match `run_spec.json`
- [ ] Workspace has the launch script and failure logs; sanitize scan shows only upstream hits
- [ ] `source_manifest.json` is under `evaluations/issue/verifier/provenance/`, not in `environment/`; no file under `environment/` spells the task id or names a defect site (`prepare.sh` headers stay generic)
- [ ] `task.toml` declares an integer `gpus` count (no device ids); `env` values are strings, no `AUTORLBENCH_*`
- [ ] `task.toml` `type` matches the task's category directory; `domain` is the research area (the README `Domain` row), never a category name
- [ ] The environment is one of the eight shared images in `ENVIRONMENTS.md`, digest-pinned in `task.toml`, and the recorded buggy run was executed in it
- [ ] Every fetched asset has a pinned 40-char revision or verified wheel sha256 + byte size, and a `--dest` the launch script reads
- [ ] The `validate-task` skill reports `READY`, or `READY WITH FOLLOW-UP` with maintainer approval
- [ ] `./<task_id>.zip` contains the final validated task under one `<task_id>/` root; integrity and contents checks passed
- [ ] The full archive was checked for credentials, unrelated local artifacts, and escaping or cyclic symlinks
- [ ] The ZIP's absolute path, size, validation verdict, and Google Form link were provided to the contributor
- [ ] With a solution tier: README states how many runs per side calibrated the threshold, and which steps were not verified
