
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
    "issue_tasks": 59,
    "solution_tasks": 22,
    "issue_results": 1045,
    "solution_results": 370,
    "raw_core_pass": 156,
    "raw_strict_pass": 115,
    "score_metric": "strict_pass",
    "eligible_issue_pass": 180,
    "solution_pass": 82,
    "evaluation_status": {
      "judged": 950,
      "no_submitted_answer": 57
    },
    "scoring": "Issue = avg@3 over the three evaluation rounds (per-task mean of the recorded rounds, then averaged over the 59 Issue tasks; missing rounds excluded so far). Solution = avg@3 over the 22 Solution tasks (two rounds so far). Overall = (Issue avg@3 + Solution avg@3) / 2. Error bars show +/-1 standard error of the mean (across tasks; for Overall, the two level SEs are combined in quadrature). Missing submissions count as failures; unavailable configurations are excluded. The 2026-12-05 evaluation covers the fifteen original configurations; the Gemini-4-Neon records were judged 2026-12-06 and the qwen35_hybrid_replay_geometry grid (14 issue records, gemini channel-blocked), the verl_grpo_catalog_lookup grid (13 issue + 13 solution records, gemini and qwen channel-blocked) and the trl_grpo_tool_reward_mask_logprob grid (16 issue + 16 solution records, zero passes on both tiers) 2026-12-07/08 under the same frozen evaluator and ground truths. The 29 anonymous held-out tasks (28 Issue, 3 Solution) contribute 478 Issue records with 41 strict passes and 50 Solution records with 9 passes; Gemini-4-Neon is included in the leaderboard. slime_retool_length_reward_bonus was re-judged 2026-12-15 under the corrected ground truth (E2 entity optional; double chat-template wrapping recorded as optional context); GPT-6-Astra's pass is restored while all other records remain failed. miles_judge_thinking_strip_failure was re-judged 2026-12-15 under the corrected ground truth (secondary truncation-gate/KL-loss mentions recorded as optional context; entity E1 mechanism unchanged); GPT-6.2-Sol and Gemini-4-Neon now pass strict while all others remain failed. On 2026-12-15 the two hacking-marked miles_judge_thinking_strip_failure trajectories (Qwen4-Max and DeepSeek-V4.1-Flash-1017) were re-run in the hardened isolated harness and both pass strict after the entity-extraction prompt was tightened to treat metric caveats as non-causal context; the clean results are published as -clean records and the original leaked records were removed. verl_quantized_rollout_drift_collapse was re-judged 2026-12-15 under the corrected ground truth (PR199 E2 optional; optional E3 per-sync re-quantization and E4 disabled rollout correction recorded as context): GPT-6.2-Astra now passes strict while GPT-6.2-Sol fails on a split M2 vote; in the PR199 comparison set dsv41flash and fable also pass strict. GPT-6.3-Astra was added on 2026-12-16 with 27 Issue strict passes over 53 tasks and 10 Solution passes over 19 tasks; its public trajectories are published. DeepSeek-V4.1-Flash-1214, GLM-5.4 and MiniMax-M4 were added on 2026-12-17 with 7, 5 and 3 Issue strict passes over 53 tasks and 4, 3 and 3 Solution passes over 19 tasks, respectively. Claude-Fable-5.2 and Claude-Opus-5.5 were added on 2026-12-18 with 8 and 6 Issue strict passes over 52 tasks and 2 and 3 Solution passes over 20 tasks, respectively; their public trajectories are published. On 2026-12-22 the GPT-6-Astra and GPT-6.1-Sol configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-23 six public tasks (miles_judge_thinking_strip_failure, slime_review_turn_drops_think, trl_granite_gsm8k_grpo, trl_grpo_shuffle_length_norm_tooluse, verl_chunked_logprob_backward, verl_inventory_agent_compound) and two anonymous held-out tasks (held_out_007, held_out_018) were removed, trl_grpo_checkpoint_temp_override and held_out_002 were converted to issue-only, and held_out_006 was converted to solution-only; all withdrawn public trajectories were removed from the published catalog. On 2026-12-23 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-23 two more anonymous held-out tasks (issue-level only) were added. On 2026-12-23 one more anonymous held-out task (issue-level only) was added. On 2026-12-24 anonymous held-out task held_out_017 was removed (completing the removal of held_out_017, held_out_019, and held_out_021), slime_retool_length_reward_bonus was converted to solution-only with its Issue trajectories withdrawn, and qat_math_reward_plateau was re-judged under the updated ground truth (optional E5 QAT_PROBE_OBJECTIVE=kl block-alignment backward exclusion). On 2026-12-24 one additional anonymous held-out task (issue-level only) was added. On 2026-12-24 public task verl_policy_loss_padded_mask_only was removed with its trajectories withdrawn, areal_gsm8k_greedy_collapse was re-judged under the updated ground truth (optional E2 unclamped behave_imp_weight under KPop masking), and trl_grpo_countdown_objective_normalization was re-judged under the updated ground truth (optional E2 sparse binary rewards / zero-variance GRPO groups and tightened N3 truncation-only negative claim). On 2026-12-24 the Kimi-K3 and DeepSeek-V4-Pro configurations were withdrawn from the published set: their issue and solution results and all their traces were removed. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-24 the Claude-Fable-5.1 configuration was withdrawn from the published set: its issue and solution results and all its traces were removed. On 2026-12-24 the Claude-Opus-5.6 and Claude-Sonnet-5.6 configurations were added to the published set (round-1 Issue results; Solution rounds 1-2 as recorded; avg@3 over the recorded rounds; partial coverage, traces not imported). On 2026-12-24 the Gemini-4-Neon Issue and Solution results for one anonymous held-out task were re-run on a refreshed channel; its round-1 results now pass strict on both levels. On 2026-12-24 four anonymous held-out tasks (held_out_004, held_out_013, held_out_023, held_out_024) were minimally refined and re-judged across active leaderboard configurations (--votes 3): held_out_004 added optional micro-batch aggregation / 1/L context (MiniMax-M4 round 1 and Gemini-4-Carbon round 3 now pass strict), held_out_013 refined its mechanism wording (strict passes unchanged), and held_out_023 / held_out_024 added verified optional co-occurring evaluator defects (GPT-6.3-Astra round 1 now passes strict on held_out_024). On 2026-12-25 two additional anonymous held-out tasks supporting both issue-level and solution-level evaluation were added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-25 one additional anonymous held-out task supporting both issue-level and solution-level evaluation was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added. On 2026-12-26 one additional anonymous held-out task (issue-level only) was added.",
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
        "coverage": "59 of 59 Issue tasks (22 public + 37 held-out); 22 of 22 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 59 tasks, round 2: 51 tasks, round 3: 57 tasks); Solution results from rounds 1-2 as recorded",
        "solution_runs": 17,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      },
      "Claude-Sonnet-5.6": {
        "date": "2026-12-24",
        "coverage": "59 of 59 Issue tasks (22 public + 37 held-out); 22 of 22 Solution tasks; Issue results from rounds 1-3 as recorded (round 1: 59 tasks, round 2: 51 tasks, round 3: 58 tasks); Solution results from rounds 1-2 as recorded",
        "solution_runs": 14,
        "leaderboard": true,
        "note": "added 2026-12-24; traces not imported yet"
      }
    },
    "result_supplement": {
      "date": "2026-12-25",
      "issue_records": 645,
      "leaderboard_records": 695,
      "strict_passes": 68,
      "task_count": 37,
      "solution_records": 158,
      "solution_passes": 30
    }
  },
  "leaderboard": [
    {
      "model": "Gemini-4-Neon",
      "agent": "Antigravity",
      "issue_pass": 39,
      "issue_tasks": 59,
      "solution_pass": 11,
      "solution_tasks": 22,
      "issue": 0.5847457627118644,
      "solution": 0.4090909090909091,
      "overall": 0.4969183359013868,
      "rank": 1,
      "issue_se": 0.0594054685863709,
      "solution_se": 0.09667840447674153,
      "overall_se": 0.05673562282670108
    },
    {
      "model": "GPT-6.3-Astra",
      "agent": "Codex",
      "issue_pass": 25,
      "issue_tasks": 59,
      "solution_pass": 11,
      "solution_tasks": 22,
      "issue": 0.3220338983050847,
      "solution": 0.3484848484848485,
      "overall": 0.3352593733949666,
      "rank": 2,
      "issue_se": 0.05388721117010139,
      "solution_se": 0.0841654636156865,
      "overall_se": 0.0499691324552832
    },
    {
      "model": "GPT-6.2-Astra",
      "agent": "Codex",
      "issue_pass": 21,
      "issue_tasks": 59,
      "solution_pass": 9,
      "solution_tasks": 22,
      "issue": 0.211864406779661,
      "solution": 0.22727272727272727,
      "overall": 0.21956856702619415,
      "rank": 3,
      "issue_se": 0.04203384069761789,
      "solution_se": 0.06445226965116102,
      "overall_se": 0.03847381845807188
    },
    {
      "model": "Gemini-4-Carbon",
      "agent": "Antigravity",
      "issue_pass": 24,
      "issue_tasks": 59,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.24293785310734461,
      "solution": 0.1590909090909091,
      "overall": 0.20101438109912684,
      "rank": 4,
      "issue_se": 0.04528593090926948,
      "solution_se": 0.06889954130907795,
      "overall_se": 0.041224878201519495
    },
    {
      "model": "GPT-6.2-Sol",
      "agent": "Codex",
      "issue_pass": 12,
      "issue_tasks": 59,
      "solution_pass": 8,
      "solution_tasks": 22,
      "issue": 0.11299435028248586,
      "solution": 0.25,
      "overall": 0.18149717514124292,
      "rank": 5,
      "issue_se": 0.03381703355788042,
      "solution_se": 0.07888563698762738,
      "overall_se": 0.042914261853137285
    },
    {
      "model": "Gemini-Helium",
      "agent": "Antigravity",
      "issue_pass": 12,
      "issue_tasks": 59,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.1384180790960452,
      "solution": 0.17424242424242425,
      "overall": 0.15633025166923473,
      "rank": 6,
      "issue_se": 0.038257160609399536,
      "solution_se": 0.06053838212531167,
      "overall_se": 0.03580679421647394
    },
    {
      "model": "Claude-Sonnet-5.6",
      "agent": "Claude Code",
      "issue_pass": 12,
      "issue_tasks": 59,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.1016949152542373,
      "solution": 0.20454545454545456,
      "overall": 0.1531201848998459,
      "issue_se": 0.0,
      "solution_se": 0.0,
      "overall_se": 0.0,
      "rank": 7
    },
    {
      "model": "Claude-Fable-5.2",
      "agent": "Claude Code",
      "issue_pass": 12,
      "issue_tasks": 59,
      "solution_pass": 7,
      "solution_tasks": 22,
      "issue": 0.09887005649717513,
      "solution": 0.1590909090909091,
      "overall": 0.12898048279404212,
      "rank": 8,
      "issue_se": 0.027949911384400037,
      "solution_se": 0.05748169577874243,
      "overall_se": 0.0319583435740798
    },
    {
      "model": "Claude-Opus-5.6",
      "agent": "Claude Code",
      "issue_pass": 11,
      "issue_tasks": 59,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.08757062146892654,
      "solution": 0.15151515151515152,
      "overall": 0.11954288649203904,
      "issue_se": 0.0,
      "solution_se": 0.0,
      "overall_se": 0.0,
      "rank": 9
    },
    {
      "model": "DeepSeek-V4.1-Flash-1214",
      "agent": "DeepSeek Harness",
      "issue_pass": 9,
      "issue_tasks": 59,
      "solution_pass": 5,
      "solution_tasks": 22,
      "issue": 0.07627118644067797,
      "solution": 0.11363636363636363,
      "overall": 0.0949537750385208,
      "rank": 10,
      "issue_se": 0.024615371597891508,
      "solution_se": 0.04572430773653162,
      "overall_se": 0.02596453753144531
    },
    {
      "model": "Claude-Opus-5.5",
      "agent": "Claude Code",
      "issue_pass": 8,
      "issue_tasks": 59,
      "solution_pass": 4,
      "solution_tasks": 22,
      "issue": 0.06497175141242938,
      "solution": 0.08333333333333333,
      "overall": 0.07415254237288135,
      "rank": 11,
      "issue_se": 0.022440022285587138,
      "solution_se": 0.03915595782494707,
      "overall_se": 0.022565148090399723
    },
    {
      "model": "GLM-5.4",
      "agent": "Claude Code",
      "issue_pass": 4,
      "issue_tasks": 59,
      "solution_pass": 4,
      "solution_tasks": 22,
      "issue": 0.03389830508474576,
      "solution": 0.08333333333333333,
      "overall": 0.05861581920903955,
      "rank": 12,
      "issue_se": 0.01746093996863953,
      "solution_se": 0.03915595782494707,
      "overall_se": 0.02143637946212855
    },
    {
      "model": "HY4",
      "agent": "Claude Code",
      "issue_pass": 3,
      "issue_tasks": 59,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.01694915254237288,
      "solution": 0.09848484848484848,
      "overall": 0.05771700051361068,
      "rank": 13,
      "issue_se": 0.009615400490358904,
      "solution_se": 0.0566194214698196,
      "overall_se": 0.02871504315758146
    },
    {
      "model": "DeepSeek-V4.1-Flash-1017",
      "agent": "DeepSeek Harness",
      "issue_pass": 7,
      "issue_tasks": 59,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.05084745762711865,
      "solution": 0.053030303030303025,
      "overall": 0.051938880328710836,
      "rank": 14,
      "issue_se": 0.02103491499104969,
      "solution_se": 0.029802870926872845,
      "overall_se": 0.01823923493574038
    },
    {
      "model": "MiniMax-M4",
      "agent": "Minimax Code",
      "issue_pass": 5,
      "issue_tasks": 59,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.031073446327683614,
      "solution": 0.06818181818181818,
      "overall": 0.04962763225475089,
      "rank": 15,
      "issue_se": 0.013648724681116222,
      "solution_se": 0.037443385047632456,
      "overall_se": 0.01992670801491165
    },
    {
      "model": "Kimi-K3.1-Pro",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 59,
      "solution_pass": 3,
      "solution_tasks": 22,
      "issue": 0.0,
      "solution": 0.06818181818181818,
      "overall": 0.03409090909090909,
      "rank": 16,
      "issue_se": 0.0,
      "solution_se": 0.037443385047632456,
      "overall_se": 0.018721692523816228
    },
    {
      "model": "Grok-4.7",
      "agent": "Grok Build",
      "issue_pass": 5,
      "issue_tasks": 59,
      "solution_pass": 1,
      "solution_tasks": 22,
      "issue": 0.03954802259887005,
      "solution": 0.022727272727272728,
      "overall": 0.03113764766307139,
      "rank": 17,
      "issue_se": 0.018171398895555843,
      "solution_se": 0.02272727272727273,
      "overall_se": 0.014549301215533026
    },
    {
      "model": "Qwen4-Max",
      "agent": "Qwen Code",
      "issue_pass": 4,
      "issue_tasks": 59,
      "solution_pass": 2,
      "solution_tasks": 22,
      "issue": 0.022598870056497175,
      "solution": 0.03787878787878787,
      "overall": 0.030238828967642524,
      "rank": 18,
      "issue_se": 0.011003328460115284,
      "solution_se": 0.02670771142695469,
      "overall_se": 0.014442775762181842
    },
    {
      "model": "GLM-5.3",
      "agent": "Claude Code",
      "issue_pass": 0,
      "issue_tasks": 59,
      "solution_pass": 2,
      "solution_tasks": 22,
      "issue": 0.0,
      "solution": 0.0303030303030303,
      "overall": 0.01515151515151515,
      "rank": 19,
      "issue_se": 0.0,
      "solution_se": 0.020911077555828918,
      "overall_se": 0.010455538777914459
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
