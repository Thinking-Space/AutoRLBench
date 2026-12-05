# reference — harbor-evaluate deep dive

Beyond the operational flow in SKILL.md, this file holds: file-by-file run directory
layout, harness internals, the env contract, result field semantics, anti-leak and
anti-cheat essentials, a full debug table, and the task inventory. The authoritative
reference for CLI arguments is `python3 -m autorlbench harbor-evaluate --help`.

## 1. Run directory layout (file by file)

One `harbor-evaluate` invocation leaves a self-contained record under
`outputs/harbor-evaluate/<task_id>/<agent>-<model>/<timestamp>/` (`--output-root` changes
the root; `<agent>-<model>` is parsed from the forwarded `--agent/--model`, default
`default`):

```text
<timestamp>/
├── command.sh                  # the autorlbench invocation verbatim (executable; replay entry point)
├── harbor-command.sh           # the harbor run command actually executed (secrets redacted)
├── prepare.log                 # live output of the prepare stage (tail -f friendly)
├── harbor.log                  # mirror of the harbor CLI console (sparse)
├── run.log                     # stage lines + final "[RESULT] passed=.. score=.. trials=.."
├── report.json                 # full report (all trials; the CLI also prints it when it exits)
└── harbor-job/                 # archived from an opaque runtime job path after completion
    ├── job.log                 # global job progress
    ├── logs/agent/<agent>.txt  # the agent's live activity (streaming JSON)
    └── <trial>/                # harbor-generated trial directory
        ├── result.json                        # harbor trial result
        ├── report.json                        # this trial's EvaluationResult (read this for the summary)
        ├── autorlbench-harbor-command.json
        ├── trial.log                         # trial summary log
        ├── verifier/autorlbench-result.json  # the verifier's raw grading (issue judge / solution grader)
        ├── verifier/issue-details.json       # structured checks, grounded quotes and C ballots
        ├── verifier/issue-cache/             # task/run/stage/prompt-hash API cache
        ├── verifier/autorlbench-run.log       # (solution) the training log of the system re-run
        ├── artifacts/workspace/               # complete final workspace, including runtime assets
        ├── artifacts/autorlbench/prepared/    # complete prepared inputs for the separate verifier
        └── artifacts/logs/artifacts/          # collected from the container's /logs/artifacts
            ├── agent_answer.md                # (issue) the deliverable
            ├── report.md                      # (solution) the deliverable
            └── experiment_logs/ ...           # (solution) the fresh run the grader scores
```

Note: when multiple tasks are passed in one batch, each task is still its **own job**, but
the final CLI prints only the merged report; per-task details live in each run's own
`report.json`.

## 2. What the harness does behind the scenes

**materialize (generated per evaluation, deleted afterwards)**: translates the task
package into a harbor task — `instruction.md`, generated `environment/` image/compose
configuration, `tests/` (oracle + verifier), optional private `solution/`, and the
generated `task.toml`. Trusted prepare scripts are staged separately and never mounted
into the agent. Verifier inputs are delivered to a separate container after the agent
container stops. The benchmark runner rejects oracle/custom agents without a guarded adapter.

**Task-id anti-leak**: inside the agent container `AUTORLBENCH_TASK_ID` is always the
literal `"task"` (many task ids spell out the diagnosis, e.g. `context_parallel_oom`);
only the verifier container gets the real id. Generated task names, prepared paths and
runtime job paths use opaque identifiers because mount sources are readable from
`/proc/mounts`. The private `environment/` tree is only mounted during prepare.
**So evaluators do not need to
scrub task names themselves** — but new tasks added under `tasks/` must still go through
package-task's sanitization flow.

**The solution handoff**: the guarded host adapter runs training in a separate
offline Docker container, confirms shutdown, and imports only fresh declared logs.
A missing or empty `report.md` skips training and grading and receives zero. Otherwise,
training uses a copy of the submitted workspace and `run_spec.json`; its fresh outputs
replace the declared log roots in the verifier. The verifier wrapper requires the
host receipt before running `bash $AUTORLBENCH_VERIFIER/test.sh`. A training failure
retains diagnostics and forces zero. An isolation, transfer or grading infrastructure
failure invalidates the trial instead of recording a capability failure.

**Issue level does not re-run**: inside the verifier container only `test.sh` →
the shared structured evaluator runs against hidden `ground_truth.json`. The original
`oracle.md` is preserved. C uses three votes and B/D one; no heuristic fallback is used.

**Timeout budgets**: the verifier stage cap = `run_spec.timeout_s` + 30 minutes of
grading headroom; the prepare stage is estimated from the upload size of `environment/`
(30 minutes base). The old problem of hitting harbor's default 600s is handled by the
generator — no manual tuning needed.

**GPUs**: the task's `task.toml` `environment.gpus` drives the compose overlay's device
reservations and the raised `/dev/shm` (needed by verl/ray/NCCL). Without enough local
GPUs, solution tasks with a re-run cannot run; the issue level never needs GPUs.

## 3. Env contract

harbor expands `${VAR}` templates from the process environment (including the repo-root
`.env`):

| Variable | Who reads it | Notes |
| --- | --- | --- |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | issue judge | OpenAI-compatible gateway; put in `.env`, auto-loaded by harbor |
| `AUTORLBENCH_GROUND_TRUTH` | Issue evaluator | hidden runtime JSON in /tests; never exposed to Agent |
| `AUTORLBENCH_ISSUE_VOTES` | Issue evaluator | C votes, default 3; B/D remain 1 |
| `AUTORLBENCH_JUDGE_MODEL` | issue judge | injected into the verifier stage by `--judge-model` |
| `AUTORLBENCH_EXTRACT_MODEL` | entity extraction | set by `--extract-model`; defaults to the judge model |
| `AUTORLBENCH_JUDGE_TIMEOUT_S` | issue judge | 300s default per API request; local rejudging uses `--timeout`, Harbor uses `--judge-timeout` |
| `<per-agent keys>` | the chosen agent | the agent CLI runs in-container; credentials injected by harbor (e.g. `ANTHROPIC_API_KEY`) |
| `AUTORLBENCH_WORKSPACE` / `AUTORLBENCH_RESULTS` | both stages | always `/workspace` / `/logs/artifacts`; where the agent writes deliverables |

**Deliverable paths**: issue → `$AUTORLBENCH_RESULTS/agent_answer.md`; solution →
`/workspace/report.md` (missing/empty = score 0) + the fresh run's logs under
`$AUTORLBENCH_RESULTS/experiment_logs`.

## 4. Result field semantics

Key fields of `report.json` (and each trial's `report.json`):

| Field | Semantics |
| --- | --- |
| `passed` | grader verdict; **always false when infrastructure_errors is non-empty** — not a capability conclusion |
| `score` | grader score; forced to 0.0 on infra errors |
| `metrics.status` | issue-only: `"judged"` = valid; `"no_submitted_answer"` = valid zero; `"unavailable"` = the judge call failed (carries `error`), must be re-judged |
| `metrics.core_pass / strict_pass / defect_recall / tiered_score / evidence_score / attribution` | structured Issue metrics; quotations and ballots in issue-details.json |
| `metrics.failure` | solution-only: `"agent did not submit report.md"` / `"system rerun failed"` (capability-class true zeros) |
| `metrics.infrastructure_errors` | non-empty = invalid run (harbor exit≠0 / trial exception / workspace collection failure) |
| `metrics.harbor_rewards.reward` | harbor's native reward channel, same source as score |
| `workspace_before_hash` / `workspace_after_hash` | pre/post tree digests, useful to tell whether the agent changed anything |

Issue `score = core_pass` (0/1). Every required defect entity and core mechanism
must pass, verdict must match and no negative may trigger. Evidence is non-blocking.
`tiered_score` preserves partial defect credit separately. The default model is
`gpt-5.6-terra`; `--issue-votes` controls C only, `--extract-model` controls B.

`solution` grading protocol: `score_mode=final` (the declared step count's validation
metric, no best-of-N; `missing finite <metric> at step N` = never reached the declared
step count, recorded as 0) + validation-first (training reward is recorded but never
graded). Details in the task's
`evaluations/solution/verifier/resources/grader_spec.json`.

## 5. Anti-leak and anti-cheat (two evaluator disciplines)

1. **Do not do the agent's work for it**: no hints dropped into the workspace, no
   pre-running experiments, no editing task packages. The only evaluation write locations
   are `outputs/` (automatic) and your own aggregation artifacts.
2. **Post-run spot check for solutions**: for passing trials, `diff -r` the original
   `workspace/` against `artifacts/workspace/` and confirm the change surface matches what
   `report.md` claims; scan the agent log for network forensics (`git clone` / `curl` /
   `pip install` to external sources) — task protocols generally forbid networking, so
   fixes that "pass" by pulling upstream sources are invalid; flag them in the aggregate.

3. **Screen exported agent traces before publishing either evaluation level**:

   ```bash
   python3 -m autorlbench.evaluation.audit_trace outputs/harbor-evaluate -o outputs/trace-audit.json
   ```

   This reads agent trajectories/logs and writes a separate report with original-file
   SHA-256 hashes, suspicious tool calls and their returned text. `needs_review` means
   a reviewer must distinguish failed probes, successful reads and actual use in the
   answer. It never rewrites a score or labels a keyword match as proven cheating.
   Exit 1 also covers missing traces and files too large to scan, so incomplete coverage
   cannot be mistaken for a clean audit. Preserve the original scores and trajectories
   alongside the review and any later isolated rerun.

Native agent execution requires Linux Docker and Harbor's `no-network` policy.
Trusted setup can install the CLI; before model work the guarded environment
disconnects every agent container network and verifies interfaces and DNS.
Only a Unix socket reaches a separate fixed inference broker. The broker allows
operator-selected models and local function tools, and rejects hosted browsing,
URL retrieval and unknown tool executors. This boundary does not depend on the
platform whitelist proxy. Public/allowlist overrides, extra hosts, MCP,
`--stream`, `--no-delete` and unreviewed environment providers are rejected.
The model connection must expose a configurable HTTP API base URL; unsupported
authentication transports fail before model execution.

Agent containers never mount `/logs/verifier`. A host-only receipt confirms all
agent services have stopped before the independent verifier starts. Runtime
paths are freshly random rather than task hashes; staging ancestors containing
known task names or their former eight-character hashes are refused.

Native runs select an AutoRLBench custom agent adapter through Harbor's public
`--agent module:Class` interface. The adapter preserves the chosen agent's setup,
credentials, options and logs, then checks its effective network policy, disabled
web tools, filesystem and repeated network probes at the beginning of `run`,
`resume` and `load`, after Harbor activates the agent phase. A failed check raises
an infrastructure error before model execution; the host agent logs retain
`autorlbench-isolation.json`. Unsupported custom agents are rejected until they
have a reviewed adapter. The supported names are `codex`, `claude-code`,
`gemini-cli`, `grok-build`, `qwen-code` (`qwen-coder` alias), `kimi-code`, `kimi-cli`
and `terminus-2`.

For a custom evaluator, run the portable probe after activating the final agent
network and filesystem boundary:

```bash
python3 autorlbench/evaluation/network_probe.py --rounds 3 --timeout 3
```

Any successful code-host request or direct public TCP connection exits 1. Repeat it
through the same user, proxy, network namespace and command wrapper as the agent.
The native Harbor `environment.healthcheck` and `AGENT_START` hook occur before
the agent network policy is active, so they cannot substitute for this check. A
finite probe does not prove that an intermittent proxy leak is fixed: isolate
inference traffic behind a dedicated gateway/firewall and verify its effective
policy on each platform before accepting scores.

## 6. Full debug table

| Symptom | Cause | Action |
| --- | --- | --- |
| issue `status: "unavailable"` | judge API failure (timeout/key/gateway) | re-judge locally only (SKILL §2.4); do not re-run the agent |
| `infrastructure_errors` contains "Harbor command failed" | harbor itself failed | see the top of `run.log` and the earlier raise in `harbor.log` |
| `infrastructure_errors` contains "Harbor trial exception" | the trial raised | see `<trial>/trial.log` to locate the stage |
| `infrastructure_errors` contains workspace/prepared artifact collection failure | complete handoff exceeded provider storage or transfer limits | provision sufficient storage/transfer time; retain all inputs needed by the separate verifier |
| prepare sits still for a long time | pulling models/datasets | normal; `tail prepare.log`; if slow, add `--huggingface-mirror` |
| `missing or invalid agent_answer.md` | the agent wrote no deliverable | capability class; re-run within quota (max 3); first check `logs/agent/<agent>.txt` to confirm it was really working |
| solution `"agent did not submit report.md"` | report gate | a true zero; record as a capability failure |
| solution `"system rerun failed"` | the re-run crashed (OOM etc.) | see `verifier/autorlbench-run.log` and its `rerun exit=` line; capability failure, record 0 |
| containers won't start / image missing | image not pulled | the run pulls the task's digest-pinned reference on demand; to pre-pull manually, `docker pull <reference>` from the task's `task.toml` |
| want a shell inside the task environment | — | `python3 -m autorlbench harbor-shell <task> --evaluation-level <level>` (same container shape, no agent) |
| want to verify the task environment itself is healthy | — | `python3 -m autorlbench rerun <task>` (maintainer-side self-check, unrelated to model evaluation; use it when triaging environment problems) |
| the agent is completely idle | keys/gateway | check `.env`; `logs/agent/<agent>.txt` usually shows 401/timeout traces |

## 7. Appendix A: task inventory (49 tasks; ✓ = has evaluations/solution)

| Type | Task | sol |
| --- | --- | :-: |
| algorithm | areal_kpop_binary_kl_fp32_nan_mask |   |
| algorithm | grpo_response_boundary |   |
| algorithm | justrl2_ppo_stale_whitening_moment_cache |   |
| algorithm | qat_math_reward_plateau | ✓ |
| algorithm | trl_dapo_accumulation_normalization | ✓ |
| algorithm | trl_granite_gsm8k_grpo |   |
| algorithm | verl_grpo_advantage_broadcast | ✓ |
| algorithm | verl_grpo_grouped_whiten_order | ✓ |
| algorithm | verl_old_log_prob_from_reference |   |
| algorithm | verl_policy_loss_padded_mask_only |   |
| algorithm | verl_policy_loss_padded_unmasked |   |
| algorithm | verl_reinforcepp_observation_credit |   |
| configuration | areal_disk_weight_update_on_sglang |   |
| configuration | areal_icepop_mask_window_too_narrow | ✓ |
| configuration | verl_grpo_adamw_eps_too_large | ✓ |
| configuration | verl_grpo_group_std_kl_in_reward |   |
| configuration | verl_grpo_ppo_mini_batch_too_small | ✓ |
| configuration | verl_grpo_rollout_top_p_off_policy | ✓ |
| configuration | verl_quantized_rollout_drift_collapse |   |
| configuration | verl_stale_weight_sync_drift_collapse |   |
| configuration | verl_vllm011_fp8_kv_scale_sleep |   |
| data | query_pool_gate_divergence | ✓ |
| data | qwen25_gsm8k_grpo |   |
| data | verl_taco_difficulty_mismatch |   |
| data | verl_taco_wrong_expected_output | ✓ |
| data | verl_zero_width_ground_truth |   |
| environment | miles_miniswe_format_error_retry_fanout |   |
| environment | sandbox_admission_starvation | ✓ |
| environment | swe_grader_silent_mislabel | ✓ |
| infrastructure | miles_async_rollout_inflight_not_evicted |   |
| infrastructure | miles_cp_collective_desync_deadlock |   |
| infrastructure | padding-attention-mask |   |
| infrastructure | qwen3vl_geo3k | ✓ |
| infrastructure | slime_dapo_lookahead_boundary_abort |   |
| infrastructure | tokenizer-vocab-support |   |
| infrastructure | trl_tool_history_cross_contamination |   |
| infrastructure | verl_agent_loop_response_position_restart | ✓ |
| infrastructure | verl_fsdp_bf16_master_weights | ✓ |
| infrastructure | verl_fsdp_bucketed_weight_sync | ✓ |
| infrastructure | verl_fsdp_microbatch_grad_reset |   |
| infrastructure | verl_moe_token_normalization | ✓ |
| infrastructure | verl_pissa_vllm_adapter_request | ✓ |
| infrastructure | verl_quantized_rollout_restart |   |
| reward | idea_awm_reward_diagnosis | ✓ |
| reward | miles_judge_thinking_strip_failure |   |
| reward | slime_judge_router_admission_starvation |   |
| reward | slime_retool_length_reward_bonus | ✓ |
| reward | slime_search_r1_nomask | ✓ |
| reward | verl_inventory_agent_compound |   |

Trust `ls tasks/<type>/` over this table (update it when tasks are added/removed).

## 8. Appendix B: agent configuration quick reference

The agent runs its own CLI inside the harbor container; `--agent`/`--model` are
forwarded to `harbor run` as-is, with the common extra `--agent-kwarg key=value` (agent
config items, e.g. `reasoning_effort=max`). Selection conventions:

| Model family | `--agent` | Notes |
| --- | --- | --- |
| Claude-family / most gateway models | `claude-code` | default choice; credentials `ANTHROPIC_API_KEY` (+ gateway `ANTHROPIC_BASE_URL`) |
| GPT-family | `codex` | |
| Qwen-family | `qwen-coder` | |
| Grok-family | `grok-build` | |
| Gemini-family | `gemini-cli` or via the claude-code gateway | pick by the protocols your gateway supports |

Evaluation convention: always request the highest reasoning tier
(`--agent-kwarg reasoning_effort=max`); within one round, use the same agent
configuration for all trials so results are comparable across models.
