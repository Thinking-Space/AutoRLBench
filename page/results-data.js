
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
    "issue_tasks": 48,
    "solution_tasks": 14,
    "issue_results": 819,
    "solution_results": 242,
    "raw_core_pass": 133,
    "raw_strict_pass": 92,
    "score_metric": "strict_pass",
    "eligible_issue_pass": 92,
    "solution_pass": 31,
    "evaluation_status": {
      "judged": 767,
      "no_submitted_answer": 52
    },
    "scoring": "Issue = strict_pass with existing hacking exclusions. Solution uses the accepted grader or protocol outcome. Overall = (Issue passes + Solution passes) / (Issue tasks + Solution tasks). Missing submissions count as failures; unavailable configurations are excluded. The 2026-12-05 evaluation covers the fifteen original configurations; the Gemini-4-Neon records were judged 2026-12-06 and the qwen35_hybrid_replay_geometry grid (14 issue records, gemini channel-blocked), the verl_grpo_catalog_lookup grid (13 issue + 13 solution records, gemini and qwen channel-blocked) and the trl_grpo_tool_reward_mask_logprob grid (16 issue + 16 solution records, zero passes on both tiers) 2026-12-07/08 under the same frozen evaluator and ground truths. The 29 anonymous held-out tasks (28 Issue, 3 Solution) contribute 478 Issue records with 41 strict passes and 50 Solution records with 9 passes; Gemini-4-Neon is included in the leaderboard. slime_retool_length_reward_bonus was re-judged 2026-12-15 under the corrected ground truth (E2 entity optional; double chat-template wrapping recorded as optional context); GPT-6-Astra's pass is restored while all other records remain failed. miles_judge_thinking_strip_failure was re-judged 2026-12-15 under the corrected ground truth (secondary truncation-gate/KL-loss mentions recorded as optional context; entity E1 mechanism unchanged); GPT-6.2-Sol and Gemini-4-Neon now pass strict while all others remain failed. On 2026-12-15 the two hacking-marked miles_judge_thinking_strip_failure trajectories (Qwen4-Max and DeepSeek-V4.1-Flash-1017) were re-run in the hardened isolated harness and both pass strict after the entity-extraction prompt was tightened to treat metric caveats as non-causal context; the clean results are published as -clean records and the original leaked records were removed. verl_quantized_rollout_drift_collapse was re-judged 2026-12-15 under the corrected ground truth (PR199 E2 optional; optional E3 per-sync re-quantization and E4 disabled rollout correction recorded as context): GPT-6.2-Astra now passes strict while GPT-6.2-Sol fails on a split M2 vote; in the PR199 comparison set dsv41flash and fable also pass strict. GPT-6.3-Astra was added on 2026-12-16 with 27 Issue strict passes over 53 tasks and 10 Solution passes over 19 tasks; its public trajectories are published. DeepSeek-V4.1-Flash-1214, GLM-5.4 and MiniMax-M4 were added on 2026-12-17 with 7, 5 and 3 Issue strict passes over 53 tasks and 4, 3 and 3 Solution passes over 19 tasks, respectively. Claude-Fable-5.2 and Claude-Opus-5.5 were added on 2026-12-18 with 8 and 6 Issue strict passes over 52 tasks and 2 and 3 Solution passes over 20 tasks, respectively; their public trajectories are published. On 2026-12-22 the GPT-6-Astra and GPT-6.1-Sol configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-23 six public tasks (miles_judge_thinking_strip_failure, slime_review_turn_drops_think, trl_granite_gsm8k_grpo, trl_grpo_shuffle_length_norm_tooluse, verl_chunked_logprob_backward, verl_inventory_agent_compound) and two anonymous held-out tasks (held_out_007, held_out_018) were removed, trl_grpo_checkpoint_temp_override and held_out_002 were converted to issue-only, and held_out_006 was converted to solution-only; all withdrawn public trajectories were removed from the published catalog. On 2026-12-23 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-23 two more anonymous held-out tasks (issue-level only) were added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-24 anonymous held-out task held_out_017 was removed (completing the removal of held_out_017, held_out_019, and held_out_021), slime_retool_length_reward_bonus was converted to solution-only with its Issue trajectories withdrawn, and qat_math_reward_plateau was re-judged under the updated ground truth (optional E5 QAT_PROBE_OBJECTIVE=kl block-alignment backward exclusion). On 2026-12-24 one additional anonymous held-out task (issue-level only) was added. On 2026-12-24 public task verl_policy_loss_padded_mask_only was removed with its trajectories withdrawn, areal_gsm8k_greedy_collapse was re-judged under the updated ground truth (optional E2 unclamped behave_imp_weight under KPop masking), and trl_grpo_countdown_objective_normalization was re-judged under the updated ground truth (optional E2 sparse binary rewards / zero-variance GRPO groups and tightened N3 truncation-only negative claim). On 2026-12-24 the Kimi-K3 and DeepSeek-V4-Pro configurations were withdrawn from the published set: their issue and solution results and all their traces were removed.",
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
        "coverage": "46 Issue tasks (22 public + 24 held-out) from the 2026-12-23/24 Issue evaluations; 14 Solution tasks (12 public + 2 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      },
      "Gemini-Helium": {
        "date": "2026-12-23",
        "judge_model": "gpt-5.6-terra",
        "votes_C": 3,
        "votes_B_D": 1,
        "coverage": "46 Issue tasks (22 public + 24 held-out) from the 2026-12-23/24 Issue evaluations; 14 Solution tasks (12 public + 2 held-out) from the 2026-12-23/24 Solution evaluation",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "partial coverage; included in the leaderboard on 2026-12-23 with coverage-based denominators"
      }
    },
    "result_supplement": {
      "date": "2026-12-24",
      "issue_records": 457,
      "leaderboard_records": 507,
      "strict_passes": 45,
      "task_count": 27,
      "solution_records": 32,
      "solution_passes": 9
    }
  },
  "leaderboard": [
    {
      "model": "GPT-6.3-Astra",
      "agent": "Codex",
      "issue_pass": 18,
      "issue_tasks": 48,
      "solution_pass": 6,
      "solution_tasks": 14,
      "issue": 0.375,
      "solution": 0.42857142857142855,
      "overall": 0.3870967741935484,
      "rank": 1
    },
    {
      "model": "Gemini-4-Neon",
      "agent": "Antigravity",
      "issue_pass": 18,
      "issue_tasks": 48,
      "solution_pass": 4,
      "solution_tasks": 14,
      "issue": 0.375,
      "solution": 0.2857142857142857,
      "overall": 0.3548387096774194,
      "rank": 2
    },
    {
      "model": "GPT-6.2-Astra",
      "agent": "Codex",
      "issue_pass": 14,
      "issue_tasks": 48,
      "solution_pass": 3,
      "solution_tasks": 14,
      "issue": 0.2916666666666667,
      "solution": 0.21428571428571427,
      "overall": 0.27419354838709675,
      "rank": 3
    },
    {
      "model": "Gemini-4-Carbon",
      "agent": "Antigravity",
      "issue_pass": 13,
      "issue_tasks": 46,
      "solution_pass": 3,
      "solution_tasks": 14,
      "issue": 0.2826086956521739,
      "solution": 0.21428571428571427,
      "overall": 0.26666666666666666,
      "rank": 4
    },
    {
      "model": "GPT-6.2-Sol",
      "agent": "Codex",
      "issue_pass": 9,
      "issue_tasks": 48,
      "solution_pass": 5,
      "solution_tasks": 14,
      "issue": 0.1875,
      "solution": 0.35714285714285715,
      "overall": 0.22580645161290322,
      "rank": 5
    },
    {
      "model": "Gemini-Helium",
      "agent": "Antigravity",
      "issue_pass": 9,
      "issue_tasks": 46,
      "solution_pass": 4,
      "solution_tasks": 14,
      "issue": 0.1956521739130435,
      "solution": 0.2857142857142857,
      "overall": 0.21666666666666667,
      "rank": 6
    },
    {
      "model": "Claude-Fable-5.2",
      "agent": "Claude Code",
      "issue_pass": 6,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.125,
      "solution": 0.07142857142857142,
      "overall": 0.11290322580645161,
      "rank": 7
    },
    {
      "model": "Claude-Opus-5.5",
      "agent": "Claude Code",
      "issue_pass": 4,
      "issue_tasks": 48,
      "solution_pass": 2,
      "solution_tasks": 14,
      "issue": 0.08333333333333333,
      "solution": 0.14285714285714285,
      "overall": 0.0967741935483871,
      "rank": 8
    },
    {
      "model": "DeepSeek-V4.1-Flash-1017",
      "agent": "DeepSeek Harness",
      "issue_pass": 5,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.10416666666666667,
      "solution": 0.07142857142857142,
      "overall": 0.0967741935483871,
      "rank": 8
    },
    {
      "model": "DeepSeek-V4.1-Flash-1214",
      "agent": "DeepSeek Harness",
      "issue_pass": 4,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.08333333333333333,
      "solution": 0.07142857142857142,
      "overall": 0.08064516129032258,
      "rank": 10
    },
    {
      "model": "Claude-Fable-5.1",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.0625,
      "solution": 0.07142857142857142,
      "overall": 0.06451612903225806,
      "rank": 11
    },
    {
      "model": "GLM-5.4",
      "agent": "Claude Code",
      "issue_pass": 2,
      "issue_tasks": 48,
      "solution_pass": 2,
      "solution_tasks": 14,
      "issue": 0.041666666666666664,
      "solution": 0.14285714285714285,
      "overall": 0.06451612903225806,
      "rank": 11
    },
    {
      "model": "HY4",
      "agent": "Claude Code",
      "issue_pass": 1,
      "issue_tasks": 48,
      "solution_pass": 3,
      "solution_tasks": 14,
      "issue": 0.020833333333333332,
      "solution": 0.21428571428571427,
      "overall": 0.06451612903225806,
      "rank": 11
    },
    {
      "model": "Qwen4-Max",
      "agent": "Qwen Code",
      "issue_pass": 2,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.041666666666666664,
      "solution": 0.07142857142857142,
      "overall": 0.04838709677419355,
      "rank": 14
    },
    {
      "model": "Grok-4.7",
      "agent": "Grok Build",
      "issue_pass": 1,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.020833333333333332,
      "solution": 0.07142857142857142,
      "overall": 0.03225806451612903,
      "rank": 15
    },
    {
      "model": "MiniMax-M4",
      "agent": "Minimax Code",
      "issue_pass": 0,
      "issue_tasks": 48,
      "solution_pass": 2,
      "solution_tasks": 14,
      "issue": 0.0,
      "solution": 0.14285714285714285,
      "overall": 0.03225806451612903,
      "rank": 15
    },
    {
      "model": "Kimi-K3.1-Pro",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 48,
      "solution_pass": 1,
      "solution_tasks": 14,
      "issue": 0.0,
      "solution": 0.07142857142857142,
      "overall": 0.016129032258064516,
      "rank": 17
    },
    {
      "model": "GLM-5.3",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 48,
      "solution_pass": 0,
      "solution_tasks": 14,
      "issue": 0.0,
      "solution": 0.0,
      "overall": 0.0,
      "rank": 18
    }
  ],
  "issue_results": {
    "held_out_001": {
      "records": 12,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "held_out_002": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Gemini-4-Neon",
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_003": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_004": {
      "records": 12,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_005": {
      "records": 12,
      "passes": 3,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Gemini-4-Neon",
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_009": {
      "records": 12,
      "passes": 2,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Qwen4-Max",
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
          "passed": true,
          "score": 1.0,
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
    "held_out_010": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "algorithm/benchmarl_masac_discrete_shared_critic": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Gemini-4-Neon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "environment/tianshou_ppo_shmem_dict_obs_alias": {
      "records": 12,
      "passes": 3,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "GPT-6.2-Sol",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Gemini-4-Neon",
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        }
      ]
    },
    "held_out_011": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_012": {
      "records": 12,
      "passes": 3,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "held_out_013": {
      "records": 12,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "algorithm/trl_grpo_countdown_objective_normalization": {
      "records": 12,
      "passes": 4,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "algorithm/areal_gsm8k_greedy_collapse": {
      "records": 12,
      "passes": 1,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_016": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_018": {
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
          "model": "Claude-Fable-5.1",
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
        }
      ]
    },
    "held_out_020": {
      "records": 12,
      "passes": 2,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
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
    "held_out_022": {
      "records": 18,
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
          "model": "Claude-Fable-5.1",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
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
        }
      ]
    },
    "held_out_008": {
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
      "records": 18,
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
          "model": "Claude-Fable-5.1",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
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
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
          "evaluationStatus": "no_submitted_answer"
        },
        {
          "model": "DeepSeek-V4.1-Flash-1214",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "judged"
        },
        {
          "model": "Claude-Fable-5.1",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "no_submitted_answer"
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
        }
      ]
    },
    "held_out_026": {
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
          "model": "Claude-Fable-5.1",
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
        }
      ]
    },
    "held_out_027": {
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
          "model": "Claude-Fable-5.1",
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
        }
      ]
    },
    "infrastructure/qwen3vl_geo3k": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "data/verl_taco_wrong_expected_output": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "infrastructure/verl_fsdp_bf16_master_weights": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "infrastructure/verl_agent_loop_response_position_restart": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "infrastructure/verl_fsdp_microbatch_grad_reset": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "algorithm/verl_old_log_prob_from_reference": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "infrastructure/verl_fsdp_bucketed_weight_sync": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "algorithm/verl_grpo_grouped_whiten_order": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "configuration/verl_vllm011_fp8_kv_scale_sleep": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "algorithm/qat_math_reward_plateau": {
      "records": 2,
      "passes": 2,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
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
    "configuration/verl_grpo_group_std_kl_in_reward": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "configuration/verl_quantized_rollout_drift_collapse": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "configuration/trl_grpo_checkpoint_temp_override": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "algorithm/verl_medical_qa_policy_training": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "infrastructure/qwen35_hybrid_replay_geometry": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "algorithm/verl_grpo_catalog_lookup": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "algorithm/skyrl_sql_actor_objective": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "reward/trl_grpo_tool_reward_mask_logprob": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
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
    "held_out_028": {
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
        }
      ]
    },
    "held_out_014": {
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
        }
      ]
    }
  },
  "solution_results": {
    "held_out_006": {
      "records": 12,
      "passes": 1,
      "models": [
        {
          "model": "Claude-Fable-5.1",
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
          "model": "GLM-5.3",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Astra",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "GPT-6.2-Sol",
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
          "model": "Qwen4-Max",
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
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/trl_grpo_countdown_objective_normalization": {
      "records": 12,
      "passes": 0,
      "models": [
        {
          "model": "GPT-6.2-Astra",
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "held_out_018": {
      "records": 18,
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
          "model": "Claude-Fable-5.1",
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
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/qat_math_reward_plateau": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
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
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/verl_grpo_grouped_whiten_order": {
      "records": 2,
      "passes": 1,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "algorithm/verl_medical_qa_policy_training": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "data/verl_taco_wrong_expected_output": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/qwen3vl_geo3k": {
      "records": 2,
      "passes": 2,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_agent_loop_response_position_restart": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_fsdp_bf16_master_weights": {
      "records": 2,
      "passes": 2,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": true,
          "score": 1.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "infrastructure/verl_fsdp_bucketed_weight_sync": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    },
    "reward/slime_retool_length_reward_bonus": {
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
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
      "records": 2,
      "passes": 0,
      "models": [
        {
          "model": "Gemini-4-Carbon",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        },
        {
          "model": "Gemini-Helium",
          "passed": false,
          "score": 0.0,
          "evaluationStatus": "graded"
        }
      ]
    }
  }
};
