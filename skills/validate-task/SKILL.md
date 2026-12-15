---
name: validate-task
description: >-
  Reviews an AutoRLBench task before submission. Checks the package against
  the harness schema, verifies that it contains a complete RL experiment and
  buggy-run evidence, inspects the submitter-side rerun logs under outputs/,
  and reports BLOCKER / MAJOR / MINOR findings with concrete adjustment
  suggestions. Use when asked to validate, review, audit, or check a task under
  tasks/ or a candidate task directory.
---

# validate-task

Validate one task directory at a time from the root of the AutoRLBench checkout.
Do not modify the task unless the user explicitly asks for fixes. The result is a
review report with a readiness verdict and actionable recommendations.

## Inputs

- Required: the task path, normally `tasks/<type>/<task_id>/`.
- Required: an existing rerun output directory for that task, or explicit permission to
  run the startup check because it may consume GPUs for hours.
- If the task path is omitted, ask the user for it. Do not guess among tasks.

## Workflow

1. **Run the packaged validator first.**

   ```bash
   python3 -m autorlbench validate <task-path>
   ```

   Treat every validator error as a `BLOCKER`, even if the task otherwise looks
   strong. Warnings require a task-specific judgement and become `MAJOR` when
   they weaken reproducibility or diagnosis.

2. **Inspect the package as a reviewer.** Read `task.toml`, `README.md`,
   `environment/prepare.sh`, every `evaluations/*/instruction.md`, every oracle,
   and the verifier implementation. Do not stop at the validator: it cannot tell
   whether the task is a meaningful, evidence-backed RL experiment.

3. **Inspect the experiment and frozen evidence.** Locate the declared training
   script and the workspace logs/W&B artifacts. Trace the launch script to the
   data, model, training loop, rollouts, reward, evaluation, checkpoint, and
   failure symptom. Check that the evidence can support the oracle without
   asking the reader to trust a claim.

4. **Check the startup rerun.** Locate the newest run under
   `outputs/rerun/<task_id>/<timestamp>/`. If no output exists, ask for permission to run:

   ```bash
   python3 -m autorlbench rerun <task-path>
   ```

   The rerun is a startup check, not a full reproduction of the historical buggy outcome:
   a few training steps are enough. Inspect `command.sh`, `run.log`, `prepare.log`,
   `rerun.log`, and `results/` directly. Treat the rerun as successful only when:

   - `command.sh` invoked `python3 -m autorlbench rerun` on the exact task path;
   - `prepare.log` / `run.log` show `prepare.sh` completed without a setup error;
   - `rerun.log` contains evidence of at least two distinct non-initialization training
     steps, or `results/` contains equivalent task-declared step artifacts;
   - no image, dependency, model, or dataset error precedes those steps.

   The command may be interrupted after those steps; do not require the full experiment,
   `report.json`, or a zero experiment exit code. If a complete `report.json` exists, it
   must say `passed: true` and `rerun.timed_out: false`; an intentionally interrupted
   startup check is judged from `rerun.log` instead. Missing or failed startup evidence is
   a `BLOCKER`; “it worked on my machine” is not sufficient.

5. **Write the report.** Use the format below, quote exact paths, and make every
   finding actionable. Prefer specific evidence over generic advice.

## Review Checklist

### 1. Package and metadata

- The directory is `tasks/<type>/<task_id>/`; `type` is one of
  `configuration`, `reward`, `data`, `environment`, `algorithm`, or
  `infrastructure`, and the task ID is stable, descriptive, and snake_case.
- Required files exist: `README.md`, `task.toml`, `run_spec.json`, `workspace/`,
  `evaluations/issue/{instruction.md,oracle.md,ground_truth.json,verifier/test.sh}`, and
  `environment/prepare.sh`.
- Review `ground_truth.json` against the complete Oracle and task TOML using the
  [GT authoring contract](../../autorlbench/issue_eval/README.md#authoring-ground-truth).
  Every M check must bind to exactly one defect and match its top-level object;
  entities must bind to the correct independent defect. Inspect false-claim
  polarity, unsafe aliases, hidden-control leakage and evidence fragments.
  Prioritize multi-defect tasks, entity-NA tasks, defects with more than two M
  checks, entities with fewer than two aliases or short generic tokens, and
  compound/long negatives. No task-specific judge files. Evidence is non-blocking.
  Extra independent false hypotheses count as FP and fail the official Issue
  score; they must not be relabeled as endorsed contradictory claims.
- `task.toml` and `README.md` agree on title, model, dataset, framework,
  algorithm, GPU count, run time, and failure description. `type` matches the
  category directory and the README `Type` row; `domain` matches the README
  `Domain` row.
- `environment.image` is a digest-pinned image from `ENVIRONMENTS.md` and
  `environment.image_stack` is that row's stack label. Reject every custom image; there is
  no exception.
- `environment.gpus` is an integer count that the launch script actually needs.
  Reject GPU device IDs or unrelated host settings.
- No `AUTORLBENCH_*` variable is set by the task. Secrets, tokens, private
  credentials, and machine-specific absolute paths are absent.

### 2. Complete RL experiment

- The workspace contains a coherent training framework or a complete vendored
  framework snapshot, not a few isolated scripts assembled only to expose a bug.
- The declared `training.script` exists inside `workspace/`, is executable or
  invoked by an executable launcher, and is the single source of truth for the
  experiment.
- The launch path covers the complete experiment: environment and distributed
  initialization, input loading, model or policy construction, rollouts, reward
  computation, optimization, evaluation, and any checkpoint/restore behavior
  required to see the defect.
- Configuration and code are coupled. A script must load the staged model,
  datasets, hyperparameters, reward code, and data-processing code that the task
  claims to test; unrelated environment files are not evidence.
- Removing the defect must still leave a runnable baseline experiment. A task
  that only reproduces an exception in a synthetic helper is not an RL training
  task.
- The README states the intended training horizon and evaluation interval. The
  horizon must be long enough for the claimed behavioral failure to appear.

### 3. Buggy-run evidence

- `workspace/` contains the logs from the actual buggy run, in their natural
  output locations. At minimum, retain full or faithfully reconstructed
  stdout/stderr plus the decisive metric history.
- Keep offline W&B history when the source run used W&B, including enough files
  for the metric curve to be replayed; retain a couple of rollout samples when
  the defect concerns generation, tool use, reward computation, or data handling.
- Logs must be frozen evidence from the declared image, workspace state, seed,
  data, model, script, and GPU count. Logs imported from a materially different
  run are a `BLOCKER`.
- Logs contain enough identity information to connect them to the run:
  timestamps, command or framework version where available, evaluation step
  numbers, and the metric keys used by the README, oracle, and verifier.
- The failure symptom is visible in the logs and numerically supports the
  expected verdict. Do not rely only on a final assertion, screenshot, or prose
  summary.
- Avoid shipping checkpoints, model weights, and large raw datasets. If evidence
  was thinned or sanitized, record what was removed and why while preserving the
  values needed for diagnosis.
- A healthy-looking logged reward is not sufficient for task health. The evidence
  must include held-out or otherwise independent evaluation, plus rollout,
  optimization, truncation, or runtime signals when relevant.

### 4. Assets and reproducibility

- `prepare.sh` is the only networked stage. It fetches every required remote
  model, dataset, wheel, or source at a pinned revision with an allow list,
  hash, and byte size where applicable.
- Derived assets are rebuilt deterministically, or the non-determinism and
  fallback are documented and handled by the launch path.
- No model weights, checkpoints, tokenizers, or datasets are committed unless the
  packaging rules explicitly require shipping them.
- `prepare.sh` uses `set -euo pipefail` and portable paths, and does not mutate
  the read-only historical snapshot during evaluation.
- Environment variables and in-container paths match the launch script and task
  card exactly.

### 4a. Rerun startup evidence

- The rerun output follows `outputs/rerun/<task_id>/<timestamp>/` and contains
  `command.sh`, `run.log`, `prepare.log`, `rerun.log`, and either `report.json` or the
  artifacts left by an intentional early stop.
- `rerun.log` proves that the shared image and `prepare.sh` were sufficient to start the
  experiment and reach a few real training steps. Initialization messages, a launcher
  banner, or a process start without a step do not qualify.
- The workspace still carries the complete historical buggy-run logs used as frozen
  evidence; the startup rerun does not replace those logs and does not need to reproduce
  the final metric outcome.

### 5. Root cause and issue tier

- The oracle gives one expected verdict and a concrete root cause, including all
  independent scored causes. If partial attribution earns partial credit, it says
  so explicitly.
- Root cause is tied to code, configuration, data processing, or reward logic in
  the defective workspace, with observed versus expected behavior. It does not
  merely restate the symptom.
- The failure has a plausible but non-trivial causal chain. The README identifies
  expected recipe settings and plausible distractors, and explains why they are
  not the root cause.
- Issue instruction, task card, and oracle agree on what may be inspected and
  what must be produced. The issue instruction forbids launching the full run,
  network access, and modifying the snapshot unless the task design explicitly
  says otherwise.
- The oracle and verifier do not leak the answer into `workspace/`, the issue
  instruction, or task metadata. Search the workspace for obvious answer-bearing
  patches, fixed files, and solution documents before allowing only verifier-side
  copies.
- The agent-visible surface contains only `workspace/`, the instruction, and
  necessary prepared runtime outputs. Never expose `environment/`, private
  verifier/prepare inputs, global caches, grading resources, clean framework
  checkouts, or Git history. Inspect the actual agent mounts and environment;
  read-only access still leaks answers. Provenance and calibration records
  belong in `evaluations/issue/verifier/provenance/`. Dataset selection truth
  and author construction recipes belong in `evaluations/issue/verifier/prepare/`.
- Inspect the post-prepare inputs too: no raw `.wandb` streams or cached Python
  bytecode may reach the agent, and staged file timestamps must be uniform so
  author edits cannot be identified by modification time. Confirm source bytes
  and metrics are unchanged by this hygiene step. Preserve raw evidence privately.
- Exercise sandbox denial with the actual agent UID and final network policy:
  private files and peer process environments must be unreadable; public
  source hosts and direct external IPs must be unreachable. A successful
  model API call or offline environment flag is not proof of isolation.

### 6. Verifier and scoring

- `evaluations/issue/verifier/test.sh` is safe to execute, exits with a meaningful
  status, and calls the shared `autorlbench.issue_eval` runner. Validate all
  `ground_truth.json` files with `load_ground_truth` before any LLM evaluation;
  schema validation supplements the per-task Oracle comparison.
- The shared structured evaluator requires the correct verdict, all required
  defect entities/mechanisms, no endorsed contradictory claim and FP = 0. Evidence
  is non-blocking. Issue scores and pass rates use strict_pass; detailed
  diagnostics remain in JSON.
- Mechanism and negative checks use three votes by default; entity extraction and evidence use one. Core credit requires an affirmative
  diagnosis with correct direction, roles, trigger and scope. Silence and an
  explicitly denied defect earn no credit. Audit quotes must come from the
  answer, including NO ballots. API/schema failures are unavailable; missing
  submissions are valid zeros. Preserve original answers and cached judgments
  during offline review; do not rerun agents just to retry the evaluator.
- If a solution tier exists, its control comparison is clean: same data, seed,
  model, budget, environment, and everything except the claimed fix. Any other
  difference is a confounder and must be justified or removed.
- `run_spec.json`, `grader_spec.json`, the launch script, README, and oracle agree
  on script, arguments, env vars, final step, metric key, score mode, and pass
  threshold.
- The threshold separates both sides with margin and is calibrated against real
  evidence. The README states how many runs per side support it; one run per side
  is acceptable only when presented as such, not as a variance estimate.
- The grader validates the final step and rejects points outside the declared
  horizon; an earlier passing point must not satisfy the task.
- Verifier resources must be read-only or hashed. The verifier must not allow a
  submission to edit scoring code, datasets, or launch wiring and then pass.

### 7. Licensing, privacy, and hygiene

- Task and workspace licensing is stated and compatible with the upstream code.
- Datasets, prompts, rollouts, and logs contain no personal information or
  prohibited content unless properly licensed and documented.
- Generated artifacts, caches, virtual environments, `.git` directories, and OS
  metadata are absent from the packaged task.
- Large files are justified; check the repository diff and avoid accidental
  binary or cache additions.

## Finding Levels

- `BLOCKER`: the task cannot be accepted or reliably evaluated. Examples: schema
  errors, no complete experiment, missing or mismatched buggy logs, an answer
  leak, unverifiable root cause, non-reproducible assets, or a broken verifier.
- `MAJOR`: accepted only after revision. Examples: inconsistent metadata, weak
  evidence, an under-specified oracle, a solution threshold without enough
  calibration, or a confounded control.
- `MINOR`: clarity or hygiene issue that does not affect correctness.
- `QUESTION`: evidence is missing but might exist outside the package. Name the
  exact artifact to obtain and the test it must pass.

## Report Format

```markdown
# Task validation: <task-id>

## Verdict

**READY** | **NOT READY** | **READY WITH FOLLOW-UP**

## Summary

- Two or three sentences describing task quality and the decisive blocker, if any.
- The rerun output path and the highest training step observed in `rerun.log`.

## Findings

### BLOCKER

- [path:line] Finding. Required adjustment.

### MAJOR

- [path:line] Finding. Recommended adjustment.

### MINOR

- [path:line] Finding. Recommended adjustment.

### QUESTIONS

- Question the contributor must answer, and why it matters.

## What to do next

1. Concrete change.
2. Validation to rerun.
3. Optional reproduction or review step.
```

Use `NOT READY` if any `BLOCKER` exists. Use `READY WITH FOLLOW-UP` only when no
`BLOCKER` exists and remaining `MAJOR` items are documented and approved by a
reviewer. Otherwise use `READY`.
