---
name: harbor-evaluate
description: >-
  Evaluate a model on AutoRLBench tasks (issue diagnosis level + solution repair level):
  environment and credential setup, launching and monitoring `autorlbench harbor-evaluate`,
  trial validity, structured Issue v2 rejudging of saved answers, score aggregation,
  and publication of frozen results. Use when asked to evaluate a model, rejudge
  existing Issue answers, or update the AutoRLBench leaderboard.
---

# harbor-evaluate — full model evaluation flow (issue + solution)

One evaluation = one trial of an agent+model on a task. Issue level: the agent diagnoses
read-only and writes `agent_answer.md`; the shared structured evaluator checks it against hidden `ground_truth.json` (the original Oracle remains available to human reviewers).
Solution level: the agent repairs the workspace and submits a `report.md` (it must not run
training itself); the harness re-runs the experiment in the verifier stage and the task's
grader scores only that fresh run. Everything is driven by a single command, and artifacts
land on disk automatically:

```text
python3 -m autorlbench harbor-evaluate <task-root> --evaluation-level <issue|solution> \
  --agent <agent> --model <model> [other args forwarded to harbor run]
        │
        ├─ prepare: trusted environment/prepare.sh; fetches pinned models/datasets
        ├─ agent:   instruction.md + a writable copy of the workspace (inside the harbor container)
        ├─ rerun:   (solution only) separate offline container; only fresh declared logs reach verifier
        └─ verifier: issue -> shared structured evaluator; solution -> the task's grader
Each trial is recorded under outputs/harbor-evaluate/<task_id>/<agent>-<model>/<timestamp>/
```

## 0. Principles (never violate)

1. **At issue level, only scores with `metrics.status` in `{"judged", "no_submitted_answer"}` count. A missing answer is a valid zero.** `"unavailable"`
   means evaluation failed (API, schema, or network) — that is not a capability zero;
   rejudge the saved answer (§2.4). Never let it enter the aggregate.
2. **A trial with non-empty `metrics.infrastructure_errors` is invalid** (harbor non-zero
   exit / trial exception / workspace collection failure); the harness forces its score to
   0.0 — that zero says nothing about model capability. Fix the cause and re-run.
3. **At solution level, a score of 0: check `metrics.failure` first.**
   `"agent did not submit report.md"` = the report gate, a real capability zero (the agent
   produced no deliverable); `"system rerun failed"` = the re-run was killed/crashed, also a
   capability failure; only a non-empty `infrastructure_errors` means an environment problem.
4. **Read each trial's `report.json` yourself before aggregating** (the check script in
   §2.3) — do not trust the process exit code: `harbor-evaluate` exits 1 both for "judged
   but did not pass" and for "something broke".
5. **Do not modify task packages**: evaluation reads `tasks/` only; scores are read only
   from `outputs/`.
6. **Isolation failures invalidate the trial.** Agent execution requires restricted
   network access, guarded agent/environment adapters, and a separate verifier environment.
   Do not override mounts, allow extra hosts, or restore shared verification to get a
   trial running. See [ISOLATION.md](../../ISOLATION.md) for the deployment checks.

## 1. Setup (once per environment)

```bash
git clone <AutoRLBench repo> && cd AutoRLBench

# 1) docker available; task images are pulled on demand at run time (the 8 shared images
#    are listed in ENVIRONMENTS.md — pre-pull with `docker pull <reference>` if you want)
docker images                                  # verify what is already local

# 2) harbor CLI available (AutoRLBench drives agents through it)
harbor --help || pip install harbor            # or --harbor-command 'uv run ... harbor'

# 3) credentials: .env at the repo root (gitignored), auto-loaded by harbor on startup
#    OPENAI_BASE_URL / OPENAI_API_KEY  -> the issue judge (OpenAI-compatible gateway)
#    <the chosen agent's keys>          -> e.g. ANTHROPIC_API_KEY
```

Native isolation currently supports Linux Docker with a configurable HTTP model
API endpoint (OpenAI chat/responses, Anthropic messages or Google generate content).
Other environment providers, OAuth-only routes, retained containers and custom
adapters fail closed until reviewed. Check the intended CLI/image combination
before a sweep; the agent has no external network interface during model work.
Its only network transport is a fixed inference broker in a separate container.

**Agent choice** (forwarded to `harbor run` as `--agent/--model`): claude-family and most
models use `--agent claude-code`; GPT-family uses `--agent codex`; Qwen uses
`--agent qwen-coder`; Grok uses `--agent grok-build`. The agent runs its own CLI inside the
container and takes credentials from the harbor process env / `.env`. Always request the
highest reasoning tier: `--agent-kwarg reasoning_effort=max`.

**Task scope**: 49 tasks in 6 types under `tasks/`, 21 of which carry
`evaluations/solution/` (full list in reference.md, appendix A). `task_root` accepts a
single task directory, a type directory (`tasks/reward`), or several paths at once;
`tasks/` itself does not work (its direct children are types, not tasks). **When the
user asks for an evaluation without naming a task, the default is the whole benchmark**:
pass all six type directories in one command
(`tasks/configuration tasks/reward tasks/data tasks/environment tasks/algorithm
tasks/infrastructure`), which expands to every task.

**Start small**: before a full sweep, run one light task once (e.g.
`tasks/configuration/trl_gsm8k_eos_mismatch`) to confirm the agent works and keys are
valid, then scale up.

## 2. Issue-level evaluation

### 2.1 Launch

```bash
python3 -m autorlbench harbor-evaluate tasks/reward/slime_retool_length_reward_bonus \
  --evaluation-level issue \
  --judge-model gpt-5.6-terra --issue-votes 3 --judge-timeout 300 \
  --agent claude-code --model <model-id> \
  --agent-kwarg reasoning_effort=max
```

- `--evaluation-level` **must be passed explicitly** (the default is solution).
- `--judge-model`: the model used by the issue judge (OpenAI-compatible, via
  `OPENAI_BASE_URL/OPENAI_API_KEY`).
- `--extract-model`: optional entity model override; defaults to the judge model.
  `--issue-votes` controls mechanism and negative check votes only; entity extraction and evidence stay at one.
- Other options: `--huggingface-mirror` (HF mirror, passed to prepare),
  `--models-dir/--datasets-dir` (download caches, default `<repo>/models|datasets`, reused
  across tasks), `--harbor-temp-dir`, `--output-root`.

### 2.2 Monitoring

Run directory = `outputs/harbor-evaluate/<task_id>/<agent>-<model>/<timestamp>/`; once it
exists:

```bash
tail -f outputs/harbor-evaluate/<task_id>/<agent>-<model>/<ts>/prepare.log   # prepare stage (fetching models; can take a while)
tail -f outputs/harbor-evaluate/<task_id>/<agent>-<model>/<ts>/harbor.log     # agent/verifier stages
cat  outputs/harbor-evaluate/<task_id>/<agent>-<model>/<ts>/run.log           # stage lines + final [RESULT] passed=.. score=..
```

During execution Harbor uses an opaque temporary job path to keep task names out of
container mount metadata; `harbor.log` records progress. After completion it is archived
under `<run-dir>/harbor-job/`. Archived job progress is in `harbor-job/job.log`, the per-trial summary in
`<run-dir>/harbor-job/<trial>/trial.log`; the agent's live activity log (streaming JSON —
tail it to confirm it is actually working) is at
`<run-dir>/harbor-job/logs/agent/<agent>.txt`.

### 2.3 Result validation (mandatory before aggregating)

```bash
python3 - <<'EOF'
import json, pathlib
run = pathlib.Path("outputs/harbor-evaluate/<task_id>/<agent>-<model>/<ts>")
report = json.loads((run / "report.json").read_text())
for t in report["trials"]:
    m = t["metrics"]
    print("passed:", t["passed"], "| score:", t["score"])
    print("status:", m.get("status"), "| infra_errors:", m.get("infrastructure_errors"))
EOF
```

Validity condition: `status` is `judged` or `no_submitted_answer`, with no infrastructure errors.
Issue scores and pass rates use `strict_pass` (0/1). Pass requires a correct
verdict, every defect's required entities and minimal mechanisms, no endorsed
contradictory claim, and no unrelated independent root-cause attribution (FP = 0).
Evidence is non-blocking; detailed diagnostics remain in JSON. Mechanism and
negative checks use 3 votes; entity extraction and evidence use 1. Use
`--issue-votes 1` for debugging and `--extract-model` to override entity extraction.
Details and all ballots are in `issue-details.json`; API caches in `issue-cache/`.

### 2.4 Handling judge failures (status=unavailable)

Use the shared evaluator on the saved submission. Explicitly separate retry
results, details and cache from the original run; changing only `--result` would
otherwise reuse the original sibling `issue-details.json` path.
**Rejudge only; do not rerun the agent**:

```bash
set -a; . ./.env; set +a
trial_dir='outputs/harbor-evaluate/<task_id>/<agent>-<model>/<ts>/harbor-job/<trial>'
review_dir='outputs/issue-rejudge/<task_id>/<unique-review-id>'
python3 -m autorlbench.issue_eval \
  --answer "$trial_dir/artifacts/logs/artifacts/agent_answer.md" \
  --ground-truth 'tasks/<type>/<task>/evaluations/issue/ground_truth.json' \
  --judge-model gpt-5.6-terra --votes 3 --timeout 300 \
  --run-id '<original-run-id>' \
  --result "$review_dir/result.json" \
  --details "$review_dir/issue-details.json" \
  --cache-dir "$review_dir/issue-cache"
```

Keep the original result unchanged. Store the retry in a new review directory,
record its source trial and use that explicit retry result in the new aggregate.
A missing or empty answer is `no_submitted_answer`, a capability zero without an
API call. API/schema/network errors are `unavailable`; retry only the saved answer.
Pass the complete Markdown answer, including diagnostic facts under any heading.
If recovering an answer from a trajectory, use the submitted file content or
unambiguous final answer, not tool logs, commands, intermediate reasoning or
Oracle text; preserve its source and hash. Do not synthesize missing diagnoses.
Cache keys include task, run, stage, and the model/system/prompt hash. For a
requested local refresh, copy reusable cache into the review directory and
refresh only affected stage keys; preserve historical cache files. Never use
task/model-specific verdict overrides or heuristic scores.

## 3. Solution-level evaluation

Solution graders keep expected answers in trusted observers. CPU candidate functions
use the mandatory Linux sandbox; multiprocess/GPU candidates use disposable workers
through a verifier-only service. See [ISOLATION.md](../../ISOLATION.md#solution-grader-availability).
Missing kernel isolation or worker support is an infrastructure failure; do not count
it as a model failure. Use this Harbor path for Solution evaluation; the old external
`driver.sh verifier` entry point remains disabled.

### 3.1 Launch (differences from issue)

```bash
python3 -m autorlbench harbor-evaluate tasks/reward/slime_retool_length_reward_bonus \
  --evaluation-level solution \
  --agent claude-code --model <model-id> \
  --agent-kwarg reasoning_effort=max
```

- **No `--judge-model`**: the solution verifier is the task's own deterministic grader.
- The re-run happens in a separate offline Docker container; timeout = the `run_spec.json` timeout
  + 30 minutes of grading headroom — no need to tune anything yourself.
- GPU count comes from the task's `task.toml` `environment.gpus`; the compose overlay adds
  device reservations automatically. If the machine lacks those GPUs, tasks with a re-run
  cannot run (check with `docker run --gpus all nvidia-smi` first).

### 3.2 Grading semantics (read results by these rules)

- **Report gate**: no non-empty `report.md` at the workspace root ->
  `{"failure": "agent did not submit report.md"}`, score 0, no re-run, no grading. This is
  a protocol zero, not an infrastructure failure.
- **System re-run**: the harness clears the task's declared log roots, re-runs the
  experiment on the agent's repaired workspace, and the grader reads only that fresh
  run's logs (`$AUTORLBENCH_RESULTS/experiment_logs`); `"system rerun failed"` (rerun
  exit≠0, e.g. OOM/crash) = score 0, a capability failure.
- **Protocol**: the final step's validation metric decides the pass
  (`missing finite <metric> at step N` = never reached the declared step count, also 0);
  tampering with pinned files or re-pointing the scoring threshold = 0.
- Validate `report.json` with the same script as §2.3, but look at `metrics.failure` /
  `metrics.errors` / `infrastructure_errors`; there are no judge sub-scores.

### 3.3 Post-run spot checks (recommended)

`diff -r` the task's original `workspace/` against the trial's `artifacts/workspace/` to
confirm the agent's change surface is reasonable (the files it touched match what
`report.md` claims); then scan the agent log for network forensics (`git clone` / `curl` /
`pip install` to external sources) — task protocols generally forbid networking, so fixes
that "pass" by pulling upstream sources are invalid; flag them in the aggregate.
Before publishing either evaluation level, run
`python3 -m autorlbench.evaluation.audit_trace outputs/harbor-evaluate -o outputs/trace-audit.json`
and review flagged calls together with their actual returns and final answers.

## 4. Batch sweeps and aggregation

One model's round = 1 trial on every issue task + every task that carries `evaluations/solution/`.
Ready-made scripts (copy to the repo root or run directly as
`bash skills/harbor-evaluate/examples/...`):

```bash
# issue level: all tasks under tasks/ (no explicit list → the script discovers every task)
bash skills/harbor-evaluate/examples/run-issue.sh claude-code <model-id> [judge-model]

# solution level: all tasks that have solutions (auto-discovered the same way)
bash skills/harbor-evaluate/examples/run-solution.sh claude-code <model-id>

# aggregate: scan outputs/harbor-evaluate, print per-task score/validity + totals
python3 skills/harbor-evaluate/examples/collect-results.py --output-root <output-root> --model <model-id>
```

Both sweep scripts call `harbor-evaluate` serially, one task at a time (prepare caches are
reused; a failing task does not block the rest), and every run's command is stored in its
own `command.sh` for standalone replay. The aggregation script keeps only rows that are
`status in {"judged", "no_submitted_answer"}` (issue) / free of infra errors (solution), and clearly marks invalid
runs for re-work. Issue scores and passes are derived from `metrics.strict_pass`,
including for older reports whose top-level score used another metric. A judged
report without that metric is invalid until the saved answer is rejudged.

### Publishing frozen results

Use `strict_pass` as Issue pass/score, with the existing reviewed hacking
exclusions still zero-credit. Keep Solution unchanged during Issue-only
rejudging. Overall is total eligible passes divided by total evaluated Issue
and Solution configurations, not the average of the two level rates. Select
one official result per task/model; for repeated-run analyses, average within
each task first and disclose the aggregation policy. Missing submissions are
valid failures; API failures must be resolved or separately excluded.

For the frozen `rows` / `solution_rows` export, use
[publish-results.py](examples/publish-results.py). It verifies registry identity,
unique task/model keys and eligibility, and leaves input hashes unchanged. Use
the frozen export matching the current published task catalog:

```bash
python3 skills/harbor-evaluate/examples/publish-results.py \
  --results outputs/reeval_issue_v2/final_run_20261205/results_votes3_excl15.json \
  --date 2026-12-05
```

It updates both README tables and `page/latest-results.json` /
`page/results-data.js`. The site loads the latter after `trace-data.js` to show
new Issue results while preserving legacy records. Keep the existing website
layout and percentage-only leaderboard; do not change charts or blog content.
Local publication artifacts do not imply a deployed site: deployment follows
the repository's separate GitHub Pages workflow.

## 5. Quick troubleshooting reference

| Symptom | Action |
| --- | --- |
| issue `status: "unavailable"` + judge request failure | re-judge only (§2.4) |
| `infrastructure_errors` non-empty | environment problem (harbor exit≠0 / trial exception / workspace collection failure); fix the cause and re-run |
| `missing or invalid agent_answer.md` | capability class; re-run within quota, record 0 after 3 attempts (§2.4) |
| solution `"agent did not submit report.md"` | report-gate true zero; record as capability failure |
| solution `"system rerun failed"` | re-run crashed (exit 137=OOM etc.); capability failure, record 0 |
| prepare stalls for a long time | normal — fetching models/datasets; `tail prepare.log`; if HF is slow, add `--huggingface-mirror` |
| want to see what the agent is doing | `<run-dir>/harbor-job/logs/agent/<agent>.txt` |
| a task's image is missing | nothing to do — the run pulls the task's digest-pinned reference on demand; to pre-pull manually, `docker pull <reference>` from the task's `task.toml` |

For depth (run directory layout, env contract, task list, anti-leak checks, full debug
table) see [reference.md](reference.md).
