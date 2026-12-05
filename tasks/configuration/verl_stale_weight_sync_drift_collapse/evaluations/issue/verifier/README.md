# Structured Issue evaluation

`test.sh` invokes the shared `autorlbench/issue_eval` engine. The hidden
`../ground_truth.json` defines entities, independent defects, atomic mechanisms,
contradictory claims and observable evidence. `../oracle.md` is preserved as the
human reference; the runtime does not parse it or use a task-specific judge prompt.

The complete `agent_answer.md` is evaluated with deterministic verdict normalization
(and a constrained conclusion extractor when unclear), causal entity normalization,
and atomic mechanism/negative checks. C uses three votes by default; B/D use one.
Evidence is diagnostic only and never gates a pass. Quotes must be grounded in the answer.

`passed = bool(core_pass)` and the top-level `score = float(core_pass)`.
`strict_pass`, `defect_recall`, `entity_precision`, `tiered_score`, `evidence_score`
and failure attribution remain in `metrics`. For each defect, its required entities
and core mechanisms must pass. Any endorsed negative claim vetoes the core pass.
`tiered_score = defect_recall * (0.70 * entity_precision + 0.30 * evidence_score)`
when the verdict is correct and no negative triggers, otherwise zero.

Configuration: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `AUTORLBENCH_JUDGE_MODEL`
(default `gpt-5.6-terra`), optional `AUTORLBENCH_EXTRACT_MODEL`,
`AUTORLBENCH_ISSUE_VOTES` (default 3), `AUTORLBENCH_JUDGE_TIMEOUT_S` (default 300).
Results: `$AUTORLBENCH_RESULTS/result.json`, `issue-details.json` (entities,
all ballots, quotes, reasons), and `issue-cache/` (task/run/stage/prompt-hash cache). In Harbor, details and
cache live under trusted `/logs/verifier/` and are downloaded with verifier logs;
Agent-supplied artifact caches are never used.
Missing answers are `no_submitted_answer` capability failures; API/schema failures
are `unavailable`, never heuristic scores. Retry saved answers without rerunning agents.
