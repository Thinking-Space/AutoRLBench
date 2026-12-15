# Structured Issue evaluation

Issue scores and pass rates use **`strict_pass`**. Each saved answer receives
`score = float(strict_pass)` and `passed = bool(strict_pass)`. A pass requires:

- A verdict matching the task's expected verdict.
- Every independent defect's required entities and core mechanisms identified.
- No endorsed claim that directly contradicts the true defect.
- No unrelated independent root-cause attribution (`FP = 0`).

Evidence is non-blocking. Background observations, symptoms, excluded hypotheses,
and equivalent references to the same faulty component do not count as FP.
Repeated references to one independent false hypothesis count once. Detailed
diagnostic metrics remain in the result JSON; they do not replace the Issue score.

Leaderboard Issue scores are the mean of these binary results, retaining reviewed
hacking exclusions. Overall is the number of eligible Issue and Solution passes
divided by their combined number of evaluated configurations. Solution scoring
is unchanged. Use one official result per task/model; repeated-run analyses first
average within each task so reruns do not change task weights.

## Evaluation flow

The shared engine evaluates the complete `agent_answer.md` against the hidden
`ground_truth.json`. Every task retains its original `oracle.md` for human review;
the runtime does not parse it. All tasks use the same engine and prompts.

1. Normalize the verdict deterministically. If it remains unknown, a constrained
   LLM extracts the author's conclusion without seeing the ground truth.
2. Extract explicitly blamed root causes and normalize equivalent references to
   GT entities. Cluster independent false hypotheses before counting FP. Metric
   caveats, measurement limitations, symptoms, and background context are
   NON_CAUSAL_CONTEXT, never FP.
3. Check each defect's minimal mechanisms and each contradictory claim. Mechanism
   credit requires an affirmative diagnosis with matching direction, entity roles,
   values, preconditions and scope. Silence or an explicitly denied defect earns
   no credit. A negative check triggers only when the author endorses its false claim.
4. Check observable evidence independently. Quotes must be grounded in the answer.

Mechanism and negative checks use three votes by default; entity extraction and
evidence use one. Answers longer than the context threshold may have appendices
truncated. API or schema failures produce `status: unavailable`, never heuristic
scores or capability zeros. Missing answers produce `no_submitted_answer`, a valid
zero. Retry saved answers without rerunning agents.

## Running and publishing

```bash
python3 -m autorlbench.issue_eval \
  --ground-truth /path/to/ground_truth.json \
  --answer /path/to/agent_answer.md \
  --result /path/to/result.json
```

Configure `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `AUTORLBENCH_JUDGE_MODEL`
(default `gpt-5.6-terra`). `--extract-model` overrides entity extraction;
`--votes` controls mechanism/negative votes only. Harbor exposes this as
`--issue-votes` and stages the engine and GT in an isolated verifier container.

Outputs are `result.json`, `issue-details.json` (entities, ballots, quotes and
reasons), and `issue-cache/`. Cache keys include task, run, stage and prompt hash.
In Harbor, details and caches live under trusted `/logs/verifier/`; Agent-supplied
caches are never used. Result provenance records `score_metric: strict_pass`.

Use [collect-results.py](../../skills/harbor-evaluate/examples/collect-results.py)
for Harbor reports and [publish-results.py](../../skills/harbor-evaluate/examples/publish-results.py)
for frozen exports. Both derive Issue scores from the strict metric, including
older results whose primary score used another metric. Publication checks that
the selected export matches the current catalog and preserves source files.

## Ground-truth authoring

Compile the complete task definition and Oracle into a structured spec, then
review each spec against the original Oracle. Use one defect for one causal chain;
split only genuinely independent bugs. Define every entity and mechanism once at
the top level (`target_entities`, `root_cause_checks`); each `defects` entry holds
only id references, e.g. `{"id": "D1", "target_entities": ["E1"],
"core_mechanism_checks": ["M1"]}`. Every mechanism must bind to exactly one
defect and every top-level entity must be referenced by at least one defect;
`load_ground_truth` resolves the references into runtime objects, so do not
duplicate entity or mechanism objects inside `defects`.

Keep required entities minimal. Aliases should cover file paths, qualified
symbols, configuration keys and equivalent guards; exclude generic background
tokens and healthy replacement values. Prefer one or two minimal causal checks
per defect, specifying direction, trigger and scope without requiring incidental
line numbers or multiple lifecycle checkpoints.

Negative checks are single, complete false claims directly contradicting the
defect; an empty list is preferable to an ambiguous veto. Extra independent false
hypotheses belong in entity extraction, not negative checks. Evidence checkpoints
must describe observable diagnostic facts in complete sentences, excluding repair
requirements, internal calibration notes and invisible control-run information.
Validate with `schema.validate_ground_truth`; do not add task-specific judge code.
