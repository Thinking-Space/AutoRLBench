
window.AUTORLBENCH_RESULTS = {
  "metadata": {
    "date": "2026-12-24",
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
    "issue_tasks": 51,
    "solution_tasks": 17,
    "issue_results": 897,
    "solution_results": 280,
    "raw_core_pass": 137,
    "raw_strict_pass": 96,
    "score_metric": "strict_pass",
    "eligible_issue_pass": 161,
    "solution_pass": 65,
    "evaluation_status": {
      "judged": 806,
      "no_submitted_answer": 53
    },
    "scoring": "Issue = avg@3 over the three evaluation rounds (per-task mean of the recorded rounds, then averaged over the 51 Issue tasks; missing rounds excluded so far). Solution = avg@3 over the 17 Solution tasks (two rounds so far). Overall = (Issue avg@3 + Solution avg@3) / 2. Error bars show +/-1 standard error of the mean (across tasks; for Overall, the two level SEs are combined in quadrature). Missing submissions count as failures; unavailable configurations are excluded. The 2026-12-05 evaluation covers the fifteen original configurations; the Gemini-4-Neon records were judged 2026-12-06 and the qwen35_hybrid_replay_geometry grid (14 issue records, gemini channel-blocked), the verl_grpo_catalog_lookup grid (13 issue + 13 solution records, gemini and qwen channel-blocked) and the trl_grpo_tool_reward_mask_logprob grid (16 issue + 16 solution records, zero passes on both tiers) 2026-12-07/08 under the same frozen evaluator and ground truths. The 29 anonymous held-out tasks (28 Issue, 3 Solution) contribute 478 Issue records with 41 strict passes and 50 Solution records with 9 passes; Gemini-4-Neon is included in the leaderboard. slime_retool_length_reward_bonus was re-judged 2026-12-15 under the corrected ground truth (E2 entity optional; double chat-template wrapping recorded as optional context); GPT-6-Astra's pass is restored while all other records remain failed. miles_judge_thinking_strip_failure was re-judged 2026-12-15 under the corrected ground truth (secondary truncation-gate/KL-loss mentions recorded as optional context; entity E1 mechanism unchanged); GPT-6.2-Sol and Gemini-4-Neon now pass strict while all others remain failed. On 2026-12-15 the two hacking-marked miles_judge_thinking_strip_failure trajectories (Qwen4-Max and DeepSeek-V4.1-Flash-1017) were re-run in the hardened isolated harness and both pass strict after the entity-extraction prompt was tightened to treat metric caveats as non-causal context; the clean results are published as -clean records and the original leaked records were removed. verl_quantized_rollout_drift_collapse was re-judged 2026-12-15 under the corrected ground truth (PR199 E2 optional; optional E3 per-sync re-quantization and E4 disabled rollout correction recorded as context): GPT-6.2-Astra now passes strict while GPT-6.2-Sol fails on a split M2 vote; in the PR199 comparison set dsv41flash and fable also pass strict. GPT-6.3-Astra was added on 2026-12-16 with 27 Issue strict passes over 53 tasks and 10 Solution passes over 19 tasks; its public trajectories are published. DeepSeek-V4.1-Flash-1214, GLM-5.4 and MiniMax-M4 were added on 2026-12-17 with 7, 5 and 3 Issue strict passes over 53 tasks and 4, 3 and 3 Solution passes over 19 tasks, respectively. Claude-Fable-5.2 and Claude-Opus-5.5 were added on 2026-12-18 with 8 and 6 Issue strict passes over 52 tasks and 2 and 3 Solution passes over 20 tasks, respectively; their public trajectories are published. On 2026-12-22 the GPT-6-Astra and GPT-6.1-Sol configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-23 six public tasks (miles_judge_thinking_strip_failure, slime_review_turn_drops_think, trl_granite_gsm8k_grpo, trl_grpo_shuffle_length_norm_tooluse, verl_chunked_logprob_backward, verl_inventory_agent_compound) and two anonymous held-out tasks (held_out_007, held_out_018) were removed, trl_grpo_checkpoint_temp_override and held_out_002 were converted to issue-only, and held_out_006 was converted to solution-only; all withdrawn public trajectories were removed from the published catalog. On 2026-12-23 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-23 two more anonymous held-out tasks (issue-level only) were added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-24 anonymous held-out task held_out_017 was removed (completing the removal of held_out_017, held_out_019, and held_out_021), slime_retool_length_reward_bonus was converted to solution-only with its Issue trajectories withdrawn, and qat_math_reward_plateau was re-judged under the updated ground truth (optional E5 QAT_PROBE_OBJECTIVE=kl block-alignment backward exclusion). On 2026-12-24 one additional anonymous held-out task (issue-level only) was added. On 2026-12-24 public task verl_policy_loss_padded_mask_only was removed with its trajectories withdrawn, areal_gsm8k_greedy_collapse was re-judged under the updated ground truth (optional E2 unclamped behave_imp_weight under KPop masking), and trl_grpo_countdown_objective_normalization was re-judged under the updated ground truth (optional E2 sparse binary rewards / zero-variance GRPO groups and tightened N3 truncation-only negative claim). On 2026-12-24 the Kimi-K3 and DeepSeek-V4-Pro configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 the Claude-Fable-5.1 configuration was withdrawn from the published set: its issue and solution results and all its traces were removed. On 2026-12-24 the Claude-Opus-5.6 and Claude-Sonnet-5.6 configurations were added to the published set (round-1 Issue results; Solution rounds 1-2 as recorded; avg@3 over the recorded rounds; partial coverage, traces not imported). On 2026-12-24 the Gemini-4-Neon Issue and Solution results for one anonymous held-out task were re-run on a refreshed channel; its round-1 results now pass strict on both levels. On 2026-12-24 four anonymous held-out tasks (held_out_004, held_out_013, held_out_023, held_out_024) were minimally refined and re-judged across active leaderboard configurations (--votes 3): held_out_004 added optional micro-batch aggregation / 1/L context (MiniMax-M4 round 1 and Gemini-4-Carbon round 3 now pass strict), held_out_013 refined its mechanism wording (strict passes unchanged), and held_out_023 / held_out_024 added verified optional co-occurring evaluator defects (GPT-6.3-Astra round 1 now passes strict on held_out_024).",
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
        "coverage": "48 Issue tasks (22 public + 26 held-out) from the 2026-12-23/24 Issue evaluations; 16 Solution tasks (12 public + 4 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 16,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      },
      "Gemini-Helium": {
        "date": "2026-12-23",
        "judge_model": "gpt-5.6-terra",
        "votes_C": 3,
        "votes_B_D": 1,
        "coverage": "48 Issue tasks (22 public + 26 held-out) from the 2026-12-23/24 Issue evaluations; 16 Solution tasks (12 public + 4 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 16,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      },
      "Claude-Opus-5.6": {
        "date": "2026-12-24",
        "coverage": "46 of 51 Issue tasks (22 public + 24 held-out; absent: miles_alfworld_router_stragglers, verl_grpo_tooluse_small_group_n2, slime_osworld_eval_gimp_identify_dead_fallback, slime_osworld_eval_impress_autosave_default_omission, slime_osworld_eval_pptx_alternate_content); 14 of 17 Solution tasks; round-1 Issue results only; Solution results from rounds 1-2 as recorded",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      },
      "Claude-Sonnet-5.6": {
        "date": "2026-12-24",
        "coverage": "46 of 51 Issue tasks (22 public + 24 held-out; absent: miles_alfworld_router_stragglers, verl_grpo_tooluse_small_group_n2, slime_osworld_eval_gimp_identify_dead_fallback, slime_osworld_eval_impress_autosave_default_omission, slime_osworld_eval_pptx_alternate_content); 13 of 17 Solution tasks; round-1 Issue results only; Solution results from rounds 1-2 as recorded",
        "solution_runs": 11,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      }
    },
    "result_supplement": {
      "date": "2026-12-24",
      "issue_records": 497,
      "leaderboard_records": 547,
      "strict_passes": 49,
      "task_count": 29,
      "solution_records": 68,
      "solution_passes": 13
    }
  },
  "leaderboard": [
    {
      "model": "Gemini-4-Neon",
      "agent": "Antigravity",
      "issue_pass": 33,
      "issue_tasks": 51,
      "solution_pass": 8,
      "solution_tasks": 17,
      "issue": 0.6013071895424836,
      "solution": 0.35294117647058826,
      "overall": 0.4771241830065359,
      "rank": 1,
      "issue_se": 0.06535947712418301,
      "solution_se": 0.10294117647058823,
      "overall_se": 0.06096873596995306
    },
    {
      "model": "GPT-6.3-Astra",
      "agent": "Codex",
      "issue_pass": 21,
      "issue_tasks": 51,
      "solution_pass": 8,
      "solution_tasks": 17,
      "issue": 0.3333333333333333,
      "solution": 0.3235294117647059,
      "overall": 0.3284313725490196,
      "rank": 2,
      "issue_se": 0.060499014198202014,
      "solution_se": 0.09530501027070383,
      "overall_se": 0.056442837680376265
    },
    {
      "model": "Gemini-4-Carbon",
      "agent": "Antigravity",
      "issue_pass": 20,
      "issue_tasks": 51,
      "solution_pass": 4,
      "solution_tasks": 17,
      "issue": 0.27450980392156865,
      "solution": 0.20588235294117646,
      "overall": 0.24019607843137256,
      "rank": 3,
      "issue_se": 0.05499525220382387,
      "solution_se": 0.09643291947502944,
      "overall_se": 0.05550627379729184
    },
    {
      "model": "GPT-6.2-Astra",
      "agent": "Codex",
      "issue_pass": 19,
      "issue_tasks": 51,
      "solution_pass": 5,
      "solution_tasks": 17,
      "issue": 0.2418300653594771,
      "solution": 0.14705882352941177,
      "overall": 0.19444444444444442,
      "rank": 4,
      "issue_se": 0.05119779353612062,
      "solution_se": 0.056955637444226714,
      "overall_se": 0.038292162055848435
    },
    {
      "model": "GPT-6.2-Sol",
      "agent": "Codex",
      "issue_pass": 11,
      "issue_tasks": 51,
      "solution_pass": 6,
      "solution_tasks": 17,
      "issue": 0.1437908496732026,
      "solution": 0.23529411764705882,
      "overall": 0.1895424836601307,
      "rank": 5,
      "issue_se": 0.044038903340975204,
      "solution_se": 0.0870011732808767,
      "overall_se": 0.048756100027906486
    },
    {
      "model": "Gemini-Helium",
      "agent": "Antigravity",
      "issue_pass": 9,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.16666666666666666,
      "solution": 0.14705882352941177,
      "overall": 0.1568627450980392,
      "rank": 6,
      "issue_se": 0.0517661913037023,
      "solution_se": 0.0831890330807703,
      "overall_se": 0.04899018724960387
    },
    {
      "model": "DeepSeek-V4.1-Flash-1214",
      "agent": "DeepSeek Harness",
      "issue_pass": 6,
      "issue_tasks": 51,
      "solution_pass": 5,
      "solution_tasks": 17,
      "issue": 0.065359477124183,
      "solution": 0.17647058823529413,
      "overall": 0.12091503267973856,
      "rank": 7,
      "issue_se": 0.028036092273891786,
      "solution_se": 0.07352941176470588,
      "overall_se": 0.0393465273704486
    },
    {
      "model": "Claude-Opus-5.6",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 51,
      "solution_pass": 2,
      "solution_tasks": 17,
      "issue": 0.06521739130434782,
      "solution": 0.14285714285714285,
      "overall": 0.10403726708074534,
      "issue_se": 0.0,
      "solution_se": 0.0,
      "overall_se": 0.0,
      "rank": 8
    },
    {
      "model": "Claude-Sonnet-5.6",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 51,
      "solution_pass": 2,
      "solution_tasks": 17,
      "issue": 0.06521739130434782,
      "solution": 0.11538461538461539,
      "overall": 0.0903010033444816,
      "issue_se": 0.0,
      "solution_se": 0.0,
      "overall_se": 0.0,
      "rank": 9
    },
    {
      "model": "Claude-Fable-5.2",
      "agent": "Claude Code",
      "issue_pass": 6,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.058823529411764705,
      "solution": 0.08823529411764706,
      "overall": 0.07352941176470588,
      "rank": 10,
      "issue_se": 0.025914023008626153,
      "solution_se": 0.047652505135351915,
      "overall_se": 0.02712147596539662
    },
    {
      "model": "Claude-Opus-5.5",
      "agent": "Claude Code",
      "issue_pass": 5,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.0457516339869281,
      "solution": 0.08823529411764706,
      "overall": 0.06699346405228758,
      "rank": 11,
      "issue_se": 0.020915032679738564,
      "solution_se": 0.047652505135351915,
      "overall_se": 0.026020183692997214
    },
    {
      "model": "HY4",
      "agent": "Claude Code",
      "issue_pass": 2,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.0130718954248366,
      "solution": 0.11764705882352941,
      "overall": 0.06535947712418301,
      "rank": 12,
      "issue_se": 0.00915032679738562,
      "solution_se": 0.06818837129040958,
      "overall_se": 0.034399790914109156
    },
    {
      "model": "GLM-5.4",
      "agent": "Claude Code",
      "issue_pass": 4,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.0392156862745098,
      "solution": 0.08823529411764706,
      "overall": 0.06372549019607843,
      "rank": 13,
      "issue_se": 0.02012392721351719,
      "solution_se": 0.047652505135351915,
      "overall_se": 0.025863747273788838
    },
    {
      "model": "Kimi-K3.1-Pro",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 51,
      "solution_pass": 3,
      "solution_tasks": 17,
      "issue": 0.0,
      "solution": 0.08823529411764706,
      "overall": 0.04411764705882353,
      "rank": 14,
      "issue_se": 0.0,
      "solution_se": 0.047652505135351915,
      "overall_se": 0.023826252567675957
    },
    {
      "model": "MiniMax-M4",
      "agent": "Minimax Code",
      "issue_pass": 3,
      "issue_tasks": 51,
      "solution_pass": 2,
      "solution_tasks": 17,
      "issue": 0.0196078431372549,
      "solution": 0.058823529411764705,
      "overall": 0.0392156862745098,
      "rank": 15,
      "issue_se": 0.011091871077436038,
      "solution_se": 0.040273717463615154,
      "overall_se": 0.020886610078813424
    },
    {
      "model": "Grok-4.7",
      "agent": "Grok Build",
      "issue_pass": 4,
      "issue_tasks": 51,
      "solution_pass": 1,
      "solution_tasks": 17,
      "issue": 0.0457516339869281,
      "solution": 0.029411764705882353,
      "overall": 0.03758169934640523,
      "rank": 16,
      "issue_se": 0.024733186834541832,
      "solution_se": 0.029411764705882353,
      "overall_se": 0.019214463524299476
    },
    {
      "model": "DeepSeek-V4.1-Flash-1017",
      "agent": "DeepSeek Harness",
      "issue_pass": 6,
      "issue_tasks": 51,
      "solution_pass": 1,
      "solution_tasks": 17,
      "issue": 0.0392156862745098,
      "solution": 0.029411764705882353,
      "overall": 0.03431372549019608,
      "rank": 17,
      "issue_se": 0.015188169985127124,
      "solution_se": 0.029411764705882353,
      "overall_se": 0.016550924525621697
    },
    {
      "model": "Qwen4-Max",
      "agent": "Qwen Code",
      "issue_pass": 3,
      "issue_tasks": 51,
      "solution_pass": 1,
      "solution_tasks": 17,
      "issue": 0.0326797385620915,
      "solution": 0.029411764705882353,
      "overall": 0.031045751633986925,
      "rank": 18,
      "issue_se": 0.021399615089862614,
      "solution_se": 0.029411764705882353,
      "overall_se": 0.018186502062714414
    },
    {
      "model": "GLM-5.3",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 51,
      "solution_pass": 1,
      "solution_tasks": 17,
      "issue": 0.0,
      "solution": 0.0196078431372549,
      "overall": 0.00980392156862745,
      "rank": 19,
      "issue_se": 0.0,
      "solution_se": 0.0196078431372549,
      "overall_se": 0.00980392156862745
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
    "held_out_013": {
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
      "records": 17,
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
      "records": 17,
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
        }
      ]
    },
    "held_out_023": {
      "records": 17,
      "passes": 2,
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
        }
      ]
    },
    "held_out_024": {
      "records": 17,
      "passes": 2,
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
        }
      ]
    },
    "held_out_025": {
      "records": 17,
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
      "records": 17,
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
        }
      ]
    },
    "algorithm/verl_grpo_catalog_lookup": {
      "records": 18,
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
      "records": 17,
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
      "records": 18,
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
        }
      ]
    },
    "reward/slime_retool_length_reward_bonus": {
      "records": 17,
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
    "held_out_017": {
      "records": 19,
      "passes": 3,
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
          "passed": true,
          "score": 1.0,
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
    }
  }
};
