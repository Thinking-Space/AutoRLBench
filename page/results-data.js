
window.AUTORLBENCH_RESULTS = {
  "metadata": {
    "date": "2026-12-25",
    "protocol": "autorlbench-issue-v2-strict-20261206",
    "source_sha256": "cb363384573b6314a37dbf5711d6ca95aff16a71c029716b072e3531bbb348cd",
    "registry_sha256": "cc216f0c055a411f0c46a1a71577582a86a6a9d976e2c370096ca101ba6a26e1",
    "judge_model": "gpt-5.6-terra",
    "votes_C": 3,
    "votes_B_D": 1,
    "heuristic": false,
    "evaluator_sha256": "629a7781a1ce253573075c10fd2575e408f70d7d6f2270cd7a1cb688a83ee689",
    "consistency_audit": "Every split and every failed M/N on an Old Pass regression; grounded clear errors rejudged C3, no direct manual flips.",
    "oracle_scope_refresh": "SWE N1 only: existing parser scope; 15 samples x 3 votes, all other votes preserved.",
    "issue_tasks": 74,
    "solution_tasks": 26,
    "issue_results": 1330,
    "solution_results": 408,
    "raw_core_pass": 187,
    "raw_strict_pass": 140,
    "score_metric": "strict_pass",
    "eligible_issue_pass": 205,
    "solution_pass": 87,
    "evaluation_status": {
      "judged": 1260,
      "no_submitted_answer": 70
    },
    "scoring": "Issue = avg@3 over the three evaluation rounds (per-task mean of the recorded rounds, then averaged over the 74 Issue tasks; missing rounds excluded so far). Solution = avg@3 over the 26 Solution tasks (per-task mean of the recorded rounds, then averaged over the 26 Solution tasks; missing rounds excluded so far). Overall = (Issue avg@3 + Solution avg@3) / 2. Error bars show +/-1 standard error of the mean (across tasks; for Overall, the two level SEs are combined in quadrature). Missing submissions count as failures; unavailable configurations are excluded. The 2026-12-05 evaluation covers the fifteen original configurations; the Gemini-4-Neon records were judged 2026-12-06 and the qwen35_hybrid_replay_geometry grid (14 issue records, gemini channel-blocked), the verl_grpo_catalog_lookup grid (13 issue + 13 solution records, gemini and qwen channel-blocked) and the trl_grpo_tool_reward_mask_logprob grid (16 issue + 16 solution records, zero passes on both tiers) 2026-12-07/08 under the same frozen evaluator and ground truths. The 29 anonymous held-out tasks (28 Issue, 3 Solution) contribute 478 Issue records with 41 strict passes and 50 Solution records with 9 passes; Gemini-4-Neon is included in the leaderboard. slime_retool_length_reward_bonus was re-judged 2026-12-15 under the corrected ground truth (E2 entity optional; double chat-template wrapping recorded as optional context); GPT-6-Astra's pass is restored while all other records remain failed. miles_judge_thinking_strip_failure was re-judged 2026-12-15 under the corrected ground truth (secondary truncation-gate/KL-loss mentions recorded as optional context; entity E1 mechanism unchanged); GPT-6.2-Sol and Gemini-4-Neon now pass strict while all others remain failed. On 2026-12-15 the two hacking-marked miles_judge_thinking_strip_failure trajectories (Qwen4-Max and DeepSeek-V4.1-Flash-1017) were re-run in the hardened isolated harness and both pass strict after the entity-extraction prompt was tightened to treat metric caveats as non-causal context; the clean results are published as -clean records and the original leaked records were removed. verl_quantized_rollout_drift_collapse was re-judged 2026-12-15 under the corrected ground truth (PR199 E2 optional; optional E3 per-sync re-quantization and E4 disabled rollout correction recorded as context): GPT-6.2-Astra now passes strict while GPT-6.2-Sol fails on a split M2 vote; in the PR199 comparison set dsv41flash and fable also pass strict. GPT-6.3-Astra was added on 2026-12-16 with 27 Issue strict passes over 53 tasks and 10 Solution passes over 19 tasks; its public trajectories are published. DeepSeek-V4.1-Flash-1214, GLM-5.4 and MiniMax-M4 were added on 2026-12-17 with 7, 5 and 3 Issue strict passes over 53 tasks and 4, 3 and 3 Solution passes over 19 tasks, respectively. Claude-Fable-5.2 and Claude-Opus-5.5 were added on 2026-12-18 with 8 and 6 Issue strict passes over 52 tasks and 2 and 3 Solution passes over 20 tasks, respectively; their public trajectories are published. On 2026-12-22 the GPT-6-Astra and GPT-6.1-Sol configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-23 six public tasks (miles_judge_thinking_strip_failure, slime_review_turn_drops_think, trl_granite_gsm8k_grpo, trl_grpo_shuffle_length_norm_tooluse, verl_chunked_logprob_backward, verl_inventory_agent_compound) and two anonymous held-out tasks (held_out_007, held_out_018) were removed, trl_grpo_checkpoint_temp_override and held_out_002 were converted to issue-only, and held_out_006 was converted to solution-only; all withdrawn public trajectories were removed from the published catalog. On 2026-12-23 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-23 two more anonymous held-out tasks (issue-level only) were added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-24 anonymous held-out task held_out_017 was removed (completing the removal of held_out_017, held_out_019, and held_out_021), slime_retool_length_reward_bonus was converted to solution-only with its Issue trajectories withdrawn, and qat_math_reward_plateau was re-judged under the updated ground truth (optional E5 QAT_PROBE_OBJECTIVE=kl block-alignment backward exclusion). On 2026-12-24 one additional anonymous held-out task (issue-level only) was added. On 2026-12-24 public task verl_policy_loss_padded_mask_only was removed with its trajectories withdrawn, areal_gsm8k_greedy_collapse was re-judged under the updated ground truth (optional E2 unclamped behave_imp_weight under KPop masking), and trl_grpo_countdown_objective_normalization was re-judged under the updated ground truth (optional E2 sparse binary rewards / zero-variance GRPO groups and tightened N3 truncation-only negative claim). On 2026-12-24 the Kimi-K3 and DeepSeek-V4-Pro configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 the Claude-Fable-5.1 configuration was withdrawn from the published set: its issue and solution results and all its traces were removed. On 2026-12-24 the Claude-Opus-5.6 and Claude-Sonnet-5.6 configurations were added to the published set (round-1 Issue results; Solution rounds 1-2 as recorded; avg@3 over the recorded rounds; partial coverage, traces not imported). On 2026-12-24 the Gemini-4-Neon Issue and Solution results for one anonymous held-out task were re-run on a refreshed channel; its round-1 results now pass strict on both levels. On 2026-12-24 four anonymous held-out tasks (held_out_004, held_out_013, held_out_023, held_out_024) were minimally refined and re-judged across active leaderboard configurations (--votes 3): held_out_004 added optional micro-batch aggregation / 1/L context (MiniMax-M4 round 1 and Gemini-4-Carbon round 3 now pass strict), held_out_013 refined its mechanism wording (strict passes unchanged), and held_out_023 / held_out_024 added verified optional co-occurring evaluator defects (GPT-6.3-Astra round 1 now passes strict on held_out_024). On 2026-12-25 two additional anonymous held-out tasks supporting both issue-level and solution-level evaluation were added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-27 one additional anonymous held-out task (issue-level only) was added. On 2026-12-28 one additional anonymous held-out task (issue-level only) was added. On 2026-12-28 two additional anonymous held-out tasks (issue-level only) were added. On 2026-12-28 one additional anonymous held-out task (issue-level only) was added. On 2026-12-29 two additional anonymous held-out tasks supporting both issue-level and solution-level evaluation were added. On 2026-12-29 one additional anonymous held-out task (issue-level only) was added. On 2026-12-29 three additional anonymous held-out tasks (issue-level only) and one anonymous held-out task supporting both issue-level and solution-level evaluation were added. On 2026-12-29 one additional anonymous held-out task (issue-level only) was added. On 2026-12-29 one additional anonymous held-out task (issue-level only) was added. On 2026-12-30 three additional anonymous held-out tasks (issue-level only) were added. On 2026-12-31 anonymous held-out task held_out_052 was removed. On 2026-12-31 anonymous held-out task held_out_013 was removed. On 2026-12-31 anonymous held-out task held_out_017 was converted to issue-only.",
    "additional_configurations": {
      "Gemini-4-Neon": {
        "date": "2026-12-06",
        "records": 42,
        "judge_model": "gpt-5.6-terra",
        "votes_C": 3,
        "votes_B_D": 1,
        "source": "antigravity-cli 1.5.11 driving gemini-4-neon on the hardened external batch (fef6b81)",
        "coverage": "38 of the 42 current issue tasks; absent: trl_grpo_checkpoint_temp_override, trl_grpo_shuffle_length_norm_tooluse, verl_medical_qa_policy_training, qwen35_hybrid_replay_geometry",
        "hacking_exclusions": 0,
        "solution_runs": 1,
        "leaderboard": true,
        "note": "included in the leaderboard after the current configuration refresh"
      },
      "Gemini-4-Carbon": {
        "date": "2026-12-23",
        "judge_model": "gpt-5.6-terra",
        "votes_C": 3,
        "votes_B_D": 1,
        "coverage": "54 Issue tasks (22 public + 32 held-out) from the 2026-12-23/24/25 Issue evaluations; 21 Solution tasks (12 public + 9 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 21,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      },
      "Gemini-Helium": {
        "date": "2026-12-23",
        "judge_model": "gpt-5.6-terra",
        "votes_C": 3,
        "votes_B_D": 1,
        "coverage": "54 Issue tasks (22 public + 32 held-out) from the 2026-12-23/24/25 Issue evaluations; 21 Solution tasks (12 public + 9 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 21,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      },
      "Claude-Opus-5.6": {
        "date": "2026-12-24",
        "coverage": "74 of 74 Issue tasks (22 public + 52 held-out); 26 of 26 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 74 tasks, round 2: 74 tasks, round 3: 73 tasks); Solution results from rounds 1-3 as recorded (round 1: 25 tasks, round 2: 24 tasks, round 3: 26 tasks)",
        "solution_runs": 17,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      },
      "Claude-Sonnet-5.6": {
        "date": "2026-12-24",
        "coverage": "74 of 74 Issue tasks (22 public + 52 held-out); 26 of 26 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 74 tasks, round 2: 72 tasks, round 3: 72 tasks); Solution results from rounds 1-3 as recorded (round 1: 24 tasks, round 2: 26 tasks, round 3: 24 tasks)",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      }
    },
    "result_supplement": {
      "date": "2026-12-25",
      "issue_records": 968,
      "leaderboard_records": 1018,
      "strict_passes": 93,
      "task_count": 54,
      "solution_records": 215,
      "solution_passes": 35
    },
    "score_review": {
      "date": "2026-12-29",
      "changed_round_results": 8,
      "fail_to_pass": 5,
      "pass_to_fail": 3,
      "issue": "Two FP8 KV scale diagnoses passed a three-vote mechanism review with GPT_lc1vtp. The round 1 GPT-6.3-Astra answer was recovered from recorded edits.",
      "solution": "Three medical QA decisions changed after functional checks. Two anonymous tasks had three corrections following a protected-file audit and retrospective enforcement of a runtime requirement."
    }
  },
  "leaderboard": [
    {
      "model": "Gemini-4-Neon",
      "agent": "Antigravity",
      "issue_pass": 49,
      "issue_tasks": 74,
      "solution_pass": 15,
      "solution_tasks": 26,
      "issue": 0.5720720720720721,
      "solution": 0.4230769230769231,
      "overall": 0.49757449757449757,
      "rank": 1,
      "issue_se": 0.05191636693644226,
      "solution_se": 0.08584958483478566,
      "overall_se": 0.05016338398718824
    },
    {
      "model": "GPT-6.3-Astra",
      "agent": "Codex",
      "issue_pass": 35,
      "issue_tasks": 74,
      "solution_pass": 16,
      "solution_tasks": 26,
      "issue": 0.3153153153153153,
      "solution": 0.36538461538461536,
      "overall": 0.3403499653499653,
      "rank": 2,
      "issue_se": 0.04438614728531317,
      "solution_se": 0.06919514753083915,
      "overall_se": 0.041103827414999045
    },
    {
      "model": "GPT-6.2-Astra",
      "agent": "Codex",
      "issue_pass": 29,
      "issue_tasks": 74,
      "solution_pass": 11,
      "solution_tasks": 26,
      "issue": 0.2252252252252252,
      "solution": 0.2564102564102564,
      "overall": 0.2408177408177408,
      "rank": 3,
      "issue_se": 0.03800319995149701,
      "solution_se": 0.06993939331787619,
      "overall_se": 0.03979874980519503
    },
    {
      "model": "Gemini-4-Carbon",
      "agent": "Antigravity",
      "issue_pass": 28,
      "issue_tasks": 74,
      "solution_pass": 8,
      "solution_tasks": 26,
      "issue": 0.22522522522522523,
      "solution": 0.17948717948717946,
      "overall": 0.20235620235620233,
      "rank": 4,
      "issue_se": 0.03907067009190214,
      "solution_se": 0.06196433832612601,
      "overall_se": 0.036626822431194
    },
    {
      "model": "GPT-6.2-Sol",
      "agent": "Codex",
      "issue_pass": 16,
      "issue_tasks": 74,
      "solution_pass": 12,
      "solution_tasks": 26,
      "issue": 0.13063063063063063,
      "solution": 0.20512820512820512,
      "overall": 0.16787941787941787,
      "rank": 5,
      "issue_se": 0.03258923112655012,
      "solution_se": 0.049188015623720195,
      "overall_se": 0.029502198504598964
    },
    {
      "model": "Gemini-Helium",
      "agent": "Antigravity",
      "issue_pass": 19,
      "issue_tasks": 74,
      "solution_pass": 9,
      "solution_tasks": 26,
      "issue": 0.14864864864864866,
      "solution": 0.14102564102564102,
      "overall": 0.14483714483714483,
      "rank": 6,
      "issue_se": 0.032159954860198035,
      "solution_se": 0.04205440888937621,
      "overall_se": 0.026470908577364793
    },
    {
      "model": "Claude-Sonnet-5.6",
      "agent": "Claude Code",
      "issue_pass": 14,
      "issue_tasks": 74,
      "solution_pass": 7,
      "solution_tasks": 26,
      "issue": 0.09234234234234234,
      "solution": 0.15384615384615385,
      "overall": 0.1230942480942481,
      "issue_se": 0.025482688924390772,
      "solution_se": 0.056176672564632414,
      "overall_se": 0.030843094750896805,
      "rank": 7
    },
    {
      "model": "DeepSeek-V4.1-Flash-1214",
      "agent": "DeepSeek Harness",
      "issue_pass": 13,
      "issue_tasks": 74,
      "solution_pass": 9,
      "solution_tasks": 26,
      "issue": 0.07207207207207207,
      "solution": 0.14102564102564102,
      "overall": 0.10654885654885654,
      "rank": 8,
      "issue_se": 0.019528219644132098,
      "solution_se": 0.04205440888937621,
      "overall_se": 0.0231836400803687
    },
    {
      "model": "Claude-Opus-5.6",
      "agent": "Claude Code",
      "issue_pass": 12,
      "issue_tasks": 74,
      "solution_pass": 6,
      "solution_tasks": 26,
      "issue": 0.07657657657657657,
      "solution": 0.1346153846153846,
      "overall": 0.10559598059598059,
      "issue_se": 0.022719122192475818,
      "solution_se": 0.05392241242259767,
      "overall_se": 0.029256559412674292,
      "rank": 9
    },
    {
      "model": "Claude-Fable-5.2",
      "agent": "Claude Code",
      "issue_pass": 15,
      "issue_tasks": 74,
      "solution_pass": 7,
      "solution_tasks": 24,
      "issue": 0.09009009009009009,
      "solution": 0.1111111111111111,
      "overall": 0.1006006006006006,
      "rank": 10,
      "issue_se": 0.023388272355508544,
      "solution_se": 0.03842022637822915,
      "overall_se": 0.022489581358541448
    },
    {
      "model": "Claude-Opus-5.5",
      "agent": "Claude Code",
      "issue_pass": 12,
      "issue_tasks": 74,
      "solution_pass": 6,
      "solution_tasks": 26,
      "issue": 0.06756756756756757,
      "solution": 0.11538461538461539,
      "overall": 0.09147609147609148,
      "rank": 11,
      "issue_se": 0.019219765562599453,
      "solution_se": 0.04871794871794871,
      "overall_se": 0.026186055046369453
    },
    {
      "model": "MiniMax-M4",
      "agent": "Minimax Code",
      "issue_pass": 5,
      "issue_tasks": 74,
      "solution_pass": 6,
      "solution_tasks": 26,
      "issue": 0.02252252252252252,
      "solution": 0.11538461538461539,
      "overall": 0.06895356895356895,
      "rank": 12,
      "issue_se": 0.009792535238310928,
      "solution_se": 0.04507280982371011,
      "overall_se": 0.023062154776808584
    },
    {
      "model": "GLM-5.4",
      "agent": "Claude Code",
      "issue_pass": 5,
      "issue_tasks": 74,
      "solution_pass": 5,
      "solution_tasks": 26,
      "issue": 0.03153153153153153,
      "solution": 0.08974358974358973,
      "overall": 0.06063756063756063,
      "rank": 13,
      "issue_se": 0.014581973782530896,
      "solution_se": 0.03947385722651449,
      "overall_se": 0.021040552296301945
    },
    {
      "model": "HY4",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 74,
      "solution_pass": 4,
      "solution_tasks": 26,
      "issue": 0.013513513513513514,
      "solution": 0.08974358974358973,
      "overall": 0.05162855162855162,
      "rank": 14,
      "issue_se": 0.007694411294226507,
      "solution_se": 0.047349193109280485,
      "overall_se": 0.02398515193439816
    },
    {
      "model": "DeepSeek-V4.1-Flash-1017",
      "agent": "DeepSeek Harness",
      "issue_pass": 8,
      "issue_tasks": 74,
      "solution_pass": 4,
      "solution_tasks": 26,
      "issue": 0.04054054054054054,
      "solution": 0.05128205128205128,
      "overall": 0.04591129591129591,
      "rank": 15,
      "issue_se": 0.01427373346308896,
      "solution_se": 0.024053414152940666,
      "overall_se": 0.013984868603138464
    },
    {
      "model": "Grok-4.7",
      "agent": "Grok Build",
      "issue_pass": 5,
      "issue_tasks": 74,
      "solution_pass": 2,
      "solution_tasks": 26,
      "issue": 0.03153153153153153,
      "solution": 0.038461538461538464,
      "overall": 0.034996534996534996,
      "rank": 16,
      "issue_se": 0.014581973782530896,
      "solution_se": 0.028205128205128206,
      "overall_se": 0.015875793023201527
    },
    {
      "model": "Kimi-K3.1-Pro",
      "agent": "Claude Code",
      "issue_pass": 2,
      "issue_tasks": 74,
      "solution_pass": 4,
      "solution_tasks": 26,
      "issue": 0.009009009009009009,
      "solution": 0.05128205128205128,
      "overall": 0.030145530145530144,
      "rank": 17,
      "issue_se": 0.0063265484970881376,
      "solution_se": 0.024053414152940666,
      "overall_se": 0.012435754383016882
    },
    {
      "model": "Qwen4-Max",
      "agent": "Qwen Code",
      "issue_pass": 3,
      "issue_tasks": 74,
      "solution_pass": 2,
      "solution_tasks": 26,
      "issue": 0.013513513513513514,
      "solution": 0.038461538461538464,
      "overall": 0.02598752598752599,
      "rank": 18,
      "issue_se": 0.007694411294226507,
      "solution_se": 0.028205128205128206,
      "overall_se": 0.014617910437477368
    },
    {
      "model": "GLM-5.3",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 74,
      "solution_pass": 3,
      "solution_tasks": 26,
      "issue": 0.0,
      "solution": 0.038461538461538464,
      "overall": 0.019230769230769232,
      "rank": 19,
      "issue_se": 0.0,
      "solution_se": 0.021299035545943777,
      "overall_se": 0.010649517772971889
    }
  ],
  "issue_results": {
    "held_out_001": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_002": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_003": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_004": {
      "records": 19,
      "passes": 8,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_005": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_009": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_010": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/benchmarl_masac_discrete_shared_critic": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "environment/tianshou_ppo_shmem_dict_obs_alias": {
      "records": 19,
      "passes": 10,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_011": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_012": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/trl_grpo_countdown_objective_normalization": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/areal_gsm8k_greedy_collapse": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_016": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_018": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_020": {
      "records": 19,
      "passes": 6,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_015": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_022": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_008": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_023": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_024": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_025": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        }
      ]
    },
    "held_out_007": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_026": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_027": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/qwen3vl_geo3k": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "data/verl_taco_wrong_expected_output": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/verl_fsdp_bf16_master_weights": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/verl_agent_loop_response_position_restart": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/verl_fsdp_microbatch_grad_reset": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/verl_old_log_prob_from_reference": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/verl_fsdp_bucketed_weight_sync": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/verl_grpo_grouped_whiten_order": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "configuration/verl_vllm011_fp8_kv_scale_sleep": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/qat_math_reward_plateau": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "configuration/verl_grpo_group_std_kl_in_reward": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "configuration/verl_quantized_rollout_drift_collapse": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "configuration/trl_grpo_checkpoint_temp_override": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/verl_medical_qa_policy_training": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "infrastructure/qwen35_hybrid_replay_geometry": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/verl_grpo_catalog_lookup": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/skyrl_sql_actor_objective": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "reward/trl_grpo_tool_reward_mask_logprob": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_028": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_014": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_017": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_019": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_021": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_029": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_030": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_031": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_032": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_033": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_034": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_035": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_036": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_037": {
      "records": 19,
      "passes": 6,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "safeguard refusal (no answer)"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_038": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (max tokens exhausted)"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "safeguard refusal (no answer)"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_039": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_040": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_041": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_042": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (tool-call budget exhausted)"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_043": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (max tokens exhausted)"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_044": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_045": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_046": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (tool-call budget exhausted)"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_047": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (max tokens exhausted)"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (no deliverable submitted)"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (tool-call budget exhausted)"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_048": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_049": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (no deliverable submitted)"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_050": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer",
          "note": "no answer (no deliverable submitted)"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_051": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_053": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    }
  },
  "solution_results": {
    "held_out_006": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/trl_grpo_countdown_objective_normalization": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_018": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/qat_math_reward_plateau": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/verl_grpo_catalog_lookup": {
      "records": 19,
      "passes": 6,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/verl_grpo_grouped_whiten_order": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/verl_medical_qa_policy_training": {
      "records": 19,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "data/verl_taco_wrong_expected_output": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/qwen3vl_geo3k": {
      "records": 19,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_agent_loop_response_position_restart": {
      "records": 19,
      "passes": 10,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_fsdp_bf16_master_weights": {
      "records": 19,
      "passes": 8,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_fsdp_bucketed_weight_sync": {
      "records": 19,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "reward/slime_retool_length_reward_bonus": {
      "records": 19,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "reward/trl_grpo_tool_reward_mask_logprob": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_019": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_029": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_030": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_031": {
      "records": 19,
      "passes": 7,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_032": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_033": {
      "records": 18,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_042": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_043": {
      "records": 19,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_045": {
      "records": 19,
      "passes": 5,
      "models": [
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.3-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1017",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Fable-5.2",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.5",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GLM-5.4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Grok-4.7",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "HY4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Kimi-K3.1-Pro",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Neon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Qwen4-Max",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "MiniMax-M4",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Opus-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Claude-Sonnet-5.6",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    }
  }
};
