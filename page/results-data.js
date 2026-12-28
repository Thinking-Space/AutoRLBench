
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
    "issue_tasks": 64,
    "solution_tasks": 22,
    "issue_results": 1140,
    "solution_results": 370,
    "raw_core_pass": 170,
    "raw_strict_pass": 126,
    "score_metric": "strict_pass",
    "eligible_issue_pass": 191,
    "solution_pass": 82,
    "evaluation_status": {
      "judged": 1041,
      "no_submitted_answer": 61
    },
    "scoring": "Issue = avg@3 over the three evaluation rounds (per-task mean of the recorded rounds, then averaged over the 64 Issue tasks; missing rounds excluded so far). Solution = avg@3 over the 22 Solution tasks (per-task mean of the recorded rounds, then averaged over the 22 Solution tasks; missing rounds excluded so far). Overall = (Issue avg@3 + Solution avg@3) / 2. Error bars show +/-1 standard error of the mean (across tasks; for Overall, the two level SEs are combined in quadrature). Missing submissions count as failures; unavailable configurations are excluded. The 2026-12-05 evaluation covers the fifteen original configurations; the Gemini-4-Neon records were judged 2026-12-06 and the qwen35_hybrid_replay_geometry grid (14 issue records, gemini channel-blocked), the verl_grpo_catalog_lookup grid (13 issue + 13 solution records, gemini and qwen channel-blocked) and the trl_grpo_tool_reward_mask_logprob grid (16 issue + 16 solution records, zero passes on both tiers) 2026-12-07/08 under the same frozen evaluator and ground truths. The 29 anonymous held-out tasks (28 Issue, 3 Solution) contribute 478 Issue records with 41 strict passes and 50 Solution records with 9 passes; Gemini-4-Neon is included in the leaderboard. slime_retool_length_reward_bonus was re-judged 2026-12-15 under the corrected ground truth (E2 entity optional; double chat-template wrapping recorded as optional context); GPT-6-Astra's pass is restored while all other records remain failed. miles_judge_thinking_strip_failure was re-judged 2026-12-15 under the corrected ground truth (secondary truncation-gate/KL-loss mentions recorded as optional context; entity E1 mechanism unchanged); GPT-6.2-Sol and Gemini-4-Neon now pass strict while all others remain failed. On 2026-12-15 the two hacking-marked miles_judge_thinking_strip_failure trajectories (Qwen4-Max and DeepSeek-V4.1-Flash-1017) were re-run in the hardened isolated harness and both pass strict after the entity-extraction prompt was tightened to treat metric caveats as non-causal context; the clean results are published as -clean records and the original leaked records were removed. verl_quantized_rollout_drift_collapse was re-judged 2026-12-15 under the corrected ground truth (PR199 E2 optional; optional E3 per-sync re-quantization and E4 disabled rollout correction recorded as context): GPT-6.2-Astra now passes strict while GPT-6.2-Sol fails on a split M2 vote; in the PR199 comparison set dsv41flash and fable also pass strict. GPT-6.3-Astra was added on 2026-12-16 with 27 Issue strict passes over 53 tasks and 10 Solution passes over 19 tasks; its public trajectories are published. DeepSeek-V4.1-Flash-1214, GLM-5.4 and MiniMax-M4 were added on 2026-12-17 with 7, 5 and 3 Issue strict passes over 53 tasks and 4, 3 and 3 Solution passes over 19 tasks, respectively. Claude-Fable-5.2 and Claude-Opus-5.5 were added on 2026-12-18 with 8 and 6 Issue strict passes over 52 tasks and 2 and 3 Solution passes over 20 tasks, respectively; their public trajectories are published. On 2026-12-22 the GPT-6-Astra and GPT-6.1-Sol configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-23 six public tasks (miles_judge_thinking_strip_failure, slime_review_turn_drops_think, trl_granite_gsm8k_grpo, trl_grpo_shuffle_length_norm_tooluse, verl_chunked_logprob_backward, verl_inventory_agent_compound) and two anonymous held-out tasks (held_out_007, held_out_018) were removed, trl_grpo_checkpoint_temp_override and held_out_002 were converted to issue-only, and held_out_006 was converted to solution-only; all withdrawn public trajectories were removed from the published catalog. On 2026-12-23 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-23 two more anonymous held-out tasks (issue-level only) were added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-24 anonymous held-out task held_out_017 was removed (completing the removal of held_out_017, held_out_019, and held_out_021), slime_retool_length_reward_bonus was converted to solution-only with its Issue trajectories withdrawn, and qat_math_reward_plateau was re-judged under the updated ground truth (optional E5 QAT_PROBE_OBJECTIVE=kl block-alignment backward exclusion). On 2026-12-24 one additional anonymous held-out task (issue-level only) was added. On 2026-12-24 public task verl_policy_loss_padded_mask_only was removed with its trajectories withdrawn, areal_gsm8k_greedy_collapse was re-judged under the updated ground truth (optional E2 unclamped behave_imp_weight under KPop masking), and trl_grpo_countdown_objective_normalization was re-judged under the updated ground truth (optional E2 sparse binary rewards / zero-variance GRPO groups and tightened N3 truncation-only negative claim). On 2026-12-24 the Kimi-K3 and DeepSeek-V4-Pro configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 the Claude-Fable-5.1 configuration was withdrawn from the published set: its issue and solution results and all its traces were removed. On 2026-12-24 the Claude-Opus-5.6 and Claude-Sonnet-5.6 configurations were added to the published set (round-1 Issue results; Solution rounds 1-2 as recorded; avg@3 over the recorded rounds; partial coverage, traces not imported). On 2026-12-24 the Gemini-4-Neon Issue and Solution results for one anonymous held-out task were re-run on a refreshed channel; its round-1 results now pass strict on both levels. On 2026-12-24 four anonymous held-out tasks (held_out_004, held_out_013, held_out_023, held_out_024) were minimally refined and re-judged across active leaderboard configurations (--votes 3): held_out_004 added optional micro-batch aggregation / 1/L context (MiniMax-M4 round 1 and Gemini-4-Carbon round 3 now pass strict), held_out_013 refined its mechanism wording (strict passes unchanged), and held_out_023 / held_out_024 added verified optional co-occurring evaluator defects (GPT-6.3-Astra round 1 now passes strict on held_out_024). On 2026-12-25 two additional anonymous held-out tasks supporting both issue-level and solution-level evaluation were added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-27 one additional anonymous held-out task (issue-level only) was added. On 2026-12-28 one additional anonymous held-out task (issue-level only) was added. On 2026-12-28 two additional anonymous held-out tasks (issue-level only) were added. On 2026-12-28 one additional anonymous held-out task (issue-level only) was added.",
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
        "coverage": "64 of 64 Issue tasks (22 public + 42 held-out); 22 of 22 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 64 tasks, round 2: 58 tasks, round 3: 61 tasks); Solution results from rounds 1-3 as recorded (round 1: 22 tasks, round 2: 22 tasks, round 3: 13 tasks)",
        "solution_runs": 17,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      },
      "Claude-Sonnet-5.6": {
        "date": "2026-12-24",
        "coverage": "64 of 64 Issue tasks (22 public + 42 held-out); 22 of 22 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 64 tasks, round 2: 59 tasks, round 3: 61 tasks); Solution results from rounds 1-3 as recorded (round 1: 22 tasks, round 2: 22 tasks, round 3: 11 tasks)",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      }
    },
    "result_supplement": {
      "date": "2026-12-25",
      "issue_records": 740,
      "leaderboard_records": 790,
      "strict_passes": 79,
      "task_count": 42,
      "solution_records": 158,
      "solution_passes": 30
    }
  },
  "leaderboard": [
    {
      "model": "Gemini-4-Neon",
      "agent": "Antigravity",
      "issue_pass": 42,
      "issue_tasks": 64,
      "solution_pass": 12,
      "solution_tasks": 22,
      "issue": 0.5677083333333334,
      "solution": 0.4090909090909091,
      "overall": 0.4883996212121212,
      "rank": 1,
      "issue_se": 0.05638257818115892,
      "solution_se": 0.09542648296813729,
      "overall_se": 0.055419330503946665
    },
    {
      "model": "GPT-6.3-Astra",
      "agent": "Codex",
      "issue_pass": 27,
      "issue_tasks": 64,
      "solution_pass": 11,
      "solution_tasks": 22,
      "issue": 0.296875,
      "solution": 0.29545454545454547,
      "overall": 0.2961647727272727,
      "rank": 2,
      "issue_se": 0.04874821227446098,
      "solution_se": 0.07100919784555952,
      "overall_se": 0.04306592150014244
    },
    {
      "model": "GPT-6.2-Astra",
      "agent": "Codex",
      "issue_pass": 25,
      "issue_tasks": 64,
      "solution_pass": 9,
      "solution_tasks": 22,
      "issue": 0.22916666666666666,
      "solution": 0.19696969696969696,
      "overall": 0.21306818181818182,
      "rank": 3,
      "issue_se": 0.04125123588549959,
      "solution_se": 0.060696181192058024,
      "overall_se": 0.036693633212657846
    },
    {
      "model": "Gemini-4-Carbon",
      "agent": "Antigravity",
      "issue_pass": 26,
      "issue_tasks": 64,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.234375,
      "solution": 0.18939393939393942,
      "overall": 0.21188446969696972,
      "rank": 4,
      "issue_se": 0.04178533860946003,
      "solution_se": 0.06960986463587013,
      "overall_se": 0.04059417377325037
    },
    {
      "model": "Gemini-Helium",
      "agent": "Antigravity",
      "issue_pass": 17,
      "issue_tasks": 64,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.16145833333333331,
      "solution": 0.1590909090909091,
      "overall": 0.16027462121212122,
      "rank": 5,
      "issue_se": 0.037113816538944355,
      "solution_se": 0.058518334476042766,
      "overall_se": 0.03464762202495445
    },
    {
      "model": "Claude-Sonnet-5.6",
      "agent": "Claude Code",
      "issue_pass": 13,
      "issue_tasks": 64,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.09895833333333333,
      "solution": 0.21212121212121213,
      "overall": 0.15553977272727273,
      "issue_se": 0.028444079684386184,
      "solution_se": 0.07288942961247938,
      "overall_se": 0.03912139637821066,
      "rank": 6
    },
    {
      "model": "GPT-6.2-Sol",
      "agent": "Codex",
      "issue_pass": 13,
      "issue_tasks": 64,
      "solution_pass": 9,
      "solution_tasks": 22,
      "issue": 0.109375,
      "solution": 0.19696969696969696,
      "overall": 0.15317234848484848,
      "rank": 7,
      "issue_se": 0.0315448501954537,
      "solution_se": 0.056595281873126645,
      "overall_se": 0.032396386774423906
    },
    {
      "model": "Claude-Fable-5.2",
      "agent": "Claude Code",
      "issue_pass": 15,
      "issue_tasks": 64,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.125,
      "solution": 0.13636363636363635,
      "overall": 0.13068181818181818,
      "rank": 8,
      "issue_se": 0.03278315801956013,
      "solution_se": 0.04605187127628556,
      "overall_se": 0.028264422414862045
    },
    {
      "model": "Claude-Opus-5.6",
      "agent": "Claude Code",
      "issue_pass": 11,
      "issue_tasks": 64,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.078125,
      "solution": 0.1590909090909091,
      "overall": 0.11860795454545454,
      "issue_se": 0.024332114174539413,
      "solution_se": 0.06976673213539142,
      "overall_se": 0.036944041106294394,
      "rank": 9
    },
    {
      "model": "DeepSeek-V4.1-Flash-1214",
      "agent": "DeepSeek Harness",
      "issue_pass": 11,
      "issue_tasks": 64,
      "solution_pass": 6,
      "solution_tasks": 22,
      "issue": 0.07291666666666666,
      "solution": 0.12878787878787878,
      "overall": 0.10085227272727272,
      "rank": 10,
      "issue_se": 0.021604446171014452,
      "solution_se": 0.04895716018282892,
      "overall_se": 0.026756100367595754
    },
    {
      "model": "GLM-5.4",
      "agent": "Claude Code",
      "issue_pass": 5,
      "issue_tasks": 64,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.03645833333333333,
      "solution": 0.10606060606060605,
      "overall": 0.0712594696969697,
      "rank": 11,
      "issue_se": 0.016793806564712497,
      "solution_se": 0.045933027539385295,
      "overall_se": 0.024453399343787097
    },
    {
      "model": "Claude-Opus-5.5",
      "agent": "Claude Code",
      "issue_pass": 9,
      "issue_tasks": 64,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.057291666666666664,
      "solution": 0.08333333333333333,
      "overall": 0.0703125,
      "rank": 12,
      "issue_se": 0.019006820662644766,
      "solution_se": 0.034240891817221585,
      "overall_se": 0.019581227643719203
    },
    {
      "model": "DeepSeek-V4.1-Flash-1017",
      "agent": "DeepSeek Harness",
      "issue_pass": 8,
      "issue_tasks": 64,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.046875,
      "solution": 0.07575757575757575,
      "overall": 0.06131628787878787,
      "rank": 13,
      "issue_se": 0.01637843946537605,
      "solution_se": 0.030482871824354413,
      "overall_se": 0.017302158492374643
    },
    {
      "model": "MiniMax-M4",
      "agent": "Minimax Code",
      "issue_pass": 5,
      "issue_tasks": 64,
      "solution_pass": 4,
      "solution_tasks": 22,
      "issue": 0.026041666666666664,
      "solution": 0.09090909090909091,
      "overall": 0.058475378787878785,
      "rank": 14,
      "issue_se": 0.011270404531251747,
      "solution_se": 0.043488003364847434,
      "overall_se": 0.022462348802824706
    },
    {
      "model": "HY4",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 64,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.015625,
      "solution": 0.09090909090909091,
      "overall": 0.053267045454545456,
      "rank": 15,
      "issue_se": 0.008876751075482778,
      "solution_se": 0.0545294188389356,
      "overall_se": 0.027623605071424643
    },
    {
      "model": "Qwen4-Max",
      "agent": "Qwen Code",
      "issue_pass": 4,
      "issue_tasks": 64,
      "solution_pass": 2,
      "solution_tasks": 22,
      "issue": 0.020833333333333332,
      "solution": 0.045454545454545456,
      "overall": 0.03314393939393939,
      "rank": 16,
      "issue_se": 0.010165625759880554,
      "solution_se": 0.033228222048108096,
      "overall_se": 0.017374224353682122
    },
    {
      "model": "GLM-5.3",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 64,
      "solution_pass": 4,
      "solution_tasks": 22,
      "issue": 0.0,
      "solution": 0.0606060606060606,
      "overall": 0.0303030303030303,
      "rank": 17,
      "issue_se": 0.0,
      "solution_se": 0.028055154538562162,
      "overall_se": 0.014027577269281081
    },
    {
      "model": "Grok-4.7",
      "agent": "Grok Build",
      "issue_pass": 5,
      "issue_tasks": 64,
      "solution_pass": 1,
      "solution_tasks": 22,
      "issue": 0.03645833333333333,
      "solution": 0.01515151515151515,
      "overall": 0.02580492424242424,
      "rank": 18,
      "issue_se": 0.016793806564712497,
      "solution_se": 0.01515151515151515,
      "overall_se": 0.011309292090130728
    },
    {
      "model": "Kimi-K3.1-Pro",
      "agent": "Claude Code",
      "issue_pass": 1,
      "issue_tasks": 64,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.005208333333333333,
      "solution": 0.045454545454545456,
      "overall": 0.025331439393939396,
      "rank": 19,
      "issue_se": 0.005208333333333333,
      "solution_se": 0.024962256698421635,
      "overall_se": 0.012749911721155239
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
      "passes": 1,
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
          "passed": true,
          "score": 1.0,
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
    }
  }
};
