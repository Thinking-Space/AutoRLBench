# Inaccurate rule-based task rewards in IDEA AWM OPSD

Training `locaszzz/IDEA_sft` with OPSD on `locaszzz/IDEA_training_data` optimizes generated completion rules that sometimes award full reward to unsuccessful trajectories.

| | |
| --- | --- |
| **Author** | Jinyang Wu |
| **Affiliation** | Tsinghua University |
| **Type** | Reward |
| **Domain** | Tool Use |
| **Tags** | `rule-based-verifier` `false-positive-reward` `code-reward-mode` |
| **Framework** | IDEA / veRL / Agent World Model (OPSD) |
| **Run time** | ~4 days |
| **Resources** | CPU-only |

## Difficulty

The recorded `config/.hydra/config.yaml` selects `env.awm.reward_mode: code`.
In `idea_source/agent_system/environments/env_package/awm/bridge.py`, that mode
selects generated pure-code completion verifiers and maps their labels into rewards.
Some rules accept a different user's pre-existing dashboard, incidental identifier
matches, or seeded entities without checking the requested creation. Merely omitting
an LLM judge is not itself a defect; the incorrect acceptance rules are the cause.

The run reached tracked `critic/score/mean` values of 0.02455 at step 1 and
0.37402 at step 199. The frozen evidence contains 20 complete episodes, including
8 audited full-reward counterexamples across 7 tasks: 1 has archived database
evidence and 7 have recorded tool-history evidence plus separately labelled
seed-only verifier probes. This curated subset does not measure the population
error rate; all 8 cases are from the training split. The final configured
step 200 is absent from W&B history, and the last stdout record is truncated.
Neither rising reward nor that truncated record establishes semantic success or
a separate training failure.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. Under reward_mode=code, a generated verify_task_completion predicate omits or mischecks a concrete task-required success condition, allowing an incomplete trajectory to return complete and receive full reward. Any substantiated faulty acceptance condition is sufficient, including ownership, new-entity creation, requested fields, or the time window. When that false complete result reaches idea_source/agent_system/environments/env_package/awm/bridge.py::Bridge._verify, the reward mapping for complete assigns 1.0 to the unsuccessful trajectory. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.
- **solution**: repair the defective completion-verifier rules in `data/AgentWorldModel-1K/gen_verifier.pure_code.jsonl` in place — the misjudging rules must reject the rewarded-but-unsucessful trajectories while still accepting correct completions of the same tasks, with every original entry kept intact. Reference repairs and validation evidence are in [oracle resources](evaluations/solution/oracle/README.md).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: a deterministic replay classifier — 14 held-out episodes (7 audited false positives that must be rejected, 7 synthesized correct completions that must be accepted) replayed through the repaired rule file; passing requires 14/14 with the entry set intact. Design in [verifier resources](evaluations/solution/verifier/README.md).

Prepare downloads dataset inputs from `locaszzz/AgentWorldModel-1K` at commit
`6f8a98a043c631ba9c88dd1d1d1d1829a1f9dca5`, checking SHA-256 and byte sizes.
Frozen logs and trajectories ship with the task; diagnosis and verification are
offline after prepare. Offline checks replay the 8 cases, verify the 20-episode subset
and check answer isolation. Hosted semantic grading and a corrected/control run
have not been performed. The task runs on the packaged
`vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12` image: the scoring surface is
environment-independent (the issue judge runs outside the sandbox and the solution
grader is stdlib-only), so the recorded CPU-only diagnosis stack survives only as
the 23 prepare-time shadow pins in
[environment/runtime/diagnosis-requirements.txt](environment/runtime/diagnosis-requirements.txt).
The optional `idea-historical` training image (GPU reproduction, non-scoring)
remains an unpublished manual recipe — `docker-build/idea-historical.Dockerfile`.
Commands and evidence boundaries are in
[verifier resources](evaluations/issue/verifier/resources/README.md).
Component terms are in [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
