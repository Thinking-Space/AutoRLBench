
<p align="center">
  <a href="https://thinking-space.github.io/AutoRLBench/"><img src="assets/logo.png" alt="AutoRLBench" width="360"></a>
</p>

<!-- <p align="center">
  <a href="https://thinking-space.github.io/AutoRLBench/"><img alt="Website" src="https://img.shields.io/badge/Website-thinking--space.github.io-4285F4?logo=googlechrome&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-0.1-FFB000?logo=trophy&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/#tasks"><img alt="Tasks" src="https://img.shields.io/badge/Tasks-6%20types-00C853?logo=stack&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/contribute.html"><img alt="Contribute" src="https://img.shields.io/badge/Contribute-a%20run-7B1FA2?logo=git-pull-request&logoColor=white"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-D22128?logo=apache&logoColor=white"></a>
  <a href="README_zh.md"><img alt="Chinese (Simplified)" src="https://img.shields.io/badge/Chinese-Simplified-E74C3C"></a>
</p> -->



<p align="center">
  <a href="https://thinking-space.github.io/AutoRLBench/">
    <img alt="Homepage" src="https://img.shields.io/badge/Homepage-4F46E5?style=for-the-badge&logo=githubpages&logoColor=white">
  </a>
  <a href="https://x.com/HBX_hbx/status/2123058076014272788">
    <img alt="Post" src="https://img.shields.io/badge/Post-000000?style=for-the-badge&logo=x&logoColor=white">
  </a>
  <a href="https://thinking-space.github.io/AutoRLBench/contribute.html">
    <img alt="Contribute" src="https://img.shields.io/badge/Contribute-0891B2?style=for-the-badge&logo=git&logoColor=white">
  </a>
  <a href="https://github.com/Thinking-Space/AutoRLBench">
    <img alt="GitHub" src="https://img.shields.io/badge/GitHub-24292F?style=for-the-badge&logo=github&logoColor=white">
  </a>
  <a href="https://thinking-space.github.io/AutoRLBench/blog.html">
    <img alt="Blog" src="https://img.shields.io/badge/Blog-7C3AED?style=for-the-badge&logo=rss&logoColor=white">
  </a>
</p>



A benchmark and open call for valuable, reproducible RL runs. Each task is a real training run that went wrong. The agent has to find the root cause (**issue**) and, where a repaired run exists, fix it and rerun (**solution**).

<p align="center"><img src="assets/ai-trains-ai.jpeg" alt="AI Trains AI" width="480"></p>

## 🚀 News 
- **17 Nov 2026** — We’ve just updated the AutoRLBench [blog](https://thinking-space.github.io/AutoRLBench/blog.html) with what we learned from evaluating agents on real RL training failures.
- **2 Nov 2026** — We release the first version of the task list: 18 tasks, 13 of which support solution-level evaluation.
- **24 Oct 2026** — Call for contributions officially open, and Kimi-K3.1-Pro added to the leaderboard.
- **19 Oct 2026** — GitHub repo and website released.

## Leaderboard

The public catalog contains 23 tasks. The leaderboard covers 51 Issue tasks and 17 Solution tasks. Issue / Solution scores are avg@3: the per-task mean over three evaluation rounds (missing rounds skipped), averaged over the 51 Issue / 17 Solution tasks. Overall = (Issue + Solution) / 2.

| # | Model | Agent | Issue Score | Solution Score | Overall |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Gemini-4-Neon | Antigravity | 58.2 % | 29.4 % | **43.8 %** |
| 2 | GPT-6.3-Astra | Codex | 31.4 % | 32.4 % | **31.9 %** |
| 3 | Gemini-4-Carbon | Antigravity | 27.5 % | 23.5 % | **25.5 %** |
| 4 | Gemini-Helium | Antigravity | 16.7 % | 23.5 % | **20.1 %** |
| 5 | GPT-6.2-Astra | Codex | 24.2 % | 14.7 % | **19.4 %** |
| 6 | GPT-6.2-Sol | Codex | 14.4 % | 23.5 % | **19.0 %** |
| 7 | DeepSeek-V4.1-Flash-1214 | DeepSeek Harness | 6.5 % | 17.6 % | **12.1 %** |
| 8 | Claude-Opus-5.6 | Claude Code | 6.5 % | 16.7 % | **11.6 %** |
| 9 | Claude-Sonnet-5.6 | Claude Code | 6.5 % | 12.5 % | **9.5 %** |
| 10 | Claude-Fable-5.2 | Claude Code | 7.2 % | 8.8 % | **8.0 %** |
| 11 | Claude-Opus-5.5 | Claude Code | 5.2 % | 8.8 % | **7.0 %** |
| 12 | HY4 | Claude Code | 1.3 % | 11.8 % | **6.5 %** |
| 13 | GLM-5.4 | Claude Code | 3.9 % | 8.8 % | **6.4 %** |
| 14 | Kimi-K3.1-Pro | Claude Code | 0.0 % | 8.8 % | **4.4 %** |
| 15 | Grok-4.7 | Grok Build | 4.6 % | 2.9 % | **3.8 %** |
| 16 | MiniMax-M4 | Minimax Code | 1.3 % | 5.9 % | **3.6 %** |
| 17 | DeepSeek-V4.1-Flash-1017 | DeepSeek Harness | 3.9 % | 2.9 % | **3.4 %** |
| 18 | Qwen4-Max | Qwen Code | 3.3 % | 2.9 % | **3.1 %** |
| 19 | GLM-5.3 | Claude Code | 0.0 % | 2.0 % | **1.0 %** |

## Tasks

Six types, one representative task each. The types come from where in the RL pipeline the failure lives:

<table>
<tr>
<td width="50%" valign="top">
<a href="tasks/configuration/trl_grpo_checkpoint_temp_override/">
<img src="assets/task-configuration.jpeg" alt="Configuration" width="100%">
</a>
<strong>Configuration</strong> · issue<br>
<a href="tasks/configuration/trl_grpo_checkpoint_temp_override/"><b>Checkpoint generation defaults silently override GRPO rollout temperature</b></a><br>
The checkpoint's generation_config overrides GRPOConfig temperature=1.0 and top_p=1.0 to 0.6 and 0.95, quietly collapsing rollout diversity.
</td>
<td width="50%" valign="top">
<a href="tasks/reward/slime_retool_length_reward_bonus/">
<img src="assets/task-reward.jpeg" alt="Reward" width="100%">
</a>
<strong>Reward</strong> · solution<br>
<a href="tasks/reward/slime_retool_length_reward_bonus/"><b>Length bonus reward hack</b></a><br>
An unconditional length bonus teaches the policy to write longer, not better.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/data/verl_taco_wrong_expected_output/">
<img src="assets/task-data.jpeg" alt="Data" width="100%">
</a>
<strong>Data</strong> · issue · solution<br>
<a href="tasks/data/verl_taco_wrong_expected_output/"><b>Native wrong expected outputs</b></a><br>
About 40% of TACO training rows bundle expected outputs that fail their own tests, so correctly solved rollouts still score 0.
</td>
<td width="50%" valign="top">
<a href="tasks/algorithm/verl_grpo_grouped_whiten_order/">
<img src="assets/task-algorithm.jpeg" alt="Algorithm" width="100%">
</a>
<strong>Algorithm</strong> · issue · solution<br>
<a href="tasks/algorithm/verl_grpo_grouped_whiten_order/"><b>GRPO advantage gather misaligns prompts while KL straight-through squares sequence ratios</b></a><br>
Standardized advantages are gathered in the forward sort order, and the KL straight-through branch squares the sequence-summed log-ratio: forward loss looks clean while backward gradients swamp the update.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/environment/tianshou_ppo_shmem_dict_obs_alias/">
<img src="assets/task-environment.jpeg" alt="Environment" width="100%">
</a>
<strong>Environment</strong> · issue<br>
<a href="tasks/environment/tianshou_ppo_shmem_dict_obs_alias/"><b>Shared-memory Dict observations returned as views: PPO stores obs equal to obs_next and ends in NaN</b></a><br>
Shared-memory Dict observations remain views of the worker buffer, so PPO stores each transition with obs equal to obs_next and eventually diverges with NaN policy outputs.
</td>
<td width="50%" valign="top">
<a href="tasks/infrastructure/verl_fsdp_bf16_master_weights/">
<img src="assets/task-infrastructure.jpeg" alt="Infrastructure" width="100%">
</a>
<strong>Infrastructure</strong> · issue · solution<br>
<a href="tasks/infrastructure/verl_fsdp_bf16_master_weights/"><b>bf16 master weights round away AdamW updates</b></a><br>
The launcher sets the FSDP actor to bf16, so lr-sized AdamW updates round away and learning stalls at 0.4655 against 0.5580.
</td>
</tr>
</table>

## How a task works

```text
prepare ──▶ agent ──▶ [rerun] ──▶ verifier
  │           │          │            │
  │           │          │            └─ issue:    structured GT: verdict + entities + atomic mechanisms (evidence non-blocking)
  │           │          │               solution: a metric threshold on the rerun's logs
  │           │          └─ solution only: the harness re-runs the experiment on the agent's
  │           │             workspace, per the task's run_spec.json
  │           └─ reads instruction.md and a writable copy of workspace/
  └─ fetches pinned models and datasets (the only stage with network)
```

Each stage runs in its own container from the same prebuilt image. Oracles and verifiers are mounted only into the verifier stage.

At the solution level the agent repairs the workspace and submits `report.md` — it does **not** launch training itself. The harness clears the task's log roots, re-runs the experiment on the repaired workspace, and grades only that fresh run. No `report.md`, no rerun and no grading: the task scores 0.

Issue evaluation uses the shared [structured evaluator](autorlbench/issue_eval/README.md).
Each task keeps its original `oracle.md` and a hidden `ground_truth.json`. The primary
`score` and pass rates use `strict_pass` (0/1): correct verdict, every independent
defect's required entities and mechanisms found, no endorsed contradictory claim,
and no unrelated independent root-cause attribution (FP = 0). Evidence never
blocks a correct diagnosis. Detailed diagnostics remain in the result JSON. Mechanism/negative checks use three votes;
entity extraction and evidence use one. The default model is `gpt-5.6-terra`.
`--extract-model` overrides extraction; `--issue-votes 1` enables a quick check.
No heuristic fallback is used. API failures are invalid evaluations; missing answers
are capability zeros. Hidden GT and the evaluator are staged only into the verifier.

Reevaluate a saved answer without running an Agent:

```bash
python3 -m autorlbench.issue_eval \
  --ground-truth tasks/data/verl_taco_wrong_expected_output/evaluations/issue/ground_truth.json \
  --answer /path/to/agent_answer.md --result /path/to/review/result.json --votes 3
```

## Repository layout

| Path | Contents |
| --- | --- |
| [`tasks/`](tasks/) | Benchmark tasks, grouped by type |
| [`autorlbench/`](autorlbench/) | Evaluation harness: task loader, validator, runtimes, agent adapters, CLI |
| [`ENVIRONMENTS.md`](ENVIRONMENTS.md) | The eight fixed shared environment images every task runs in |
| [`skills/package-task/`](skills/package-task/) | Agent skill that turns a raw task into a task |
| [`skills/validate-task/`](skills/validate-task/) | Agent skill that reviews a task's experiment, evidence, and grading |
| [`tests/`](tests/) | Harness unit tests |
| [`page/`](page/) | Website source, deployed to GitHub Pages |

## Task layout

```text
tasks/<type>/<task_id>/
├── README.md               # summary, difficulty, reference solution, verification
├── task.toml               # metadata and environment image
├── run_spec.json            # harness rerun command, environment, timeout, and log roots
├── workspace/              # the run as the agent sees it: code, config, logs, metrics
├── environment/prepare.sh  # fetches pinned models and datasets (only stage with network)
└── evaluations/
    ├── issue/              # instruction.md · oracle.md · ground_truth.json · verifier/
    └── solution/           # instruction.md · oracle/ · verifier/ (grader_spec.json)
```

## Quick start

The fastest way to run an evaluation is to hand it to an AI agent. Clone this repo, open your agent in it, and paste this one line:

```text
Read skills/harbor-evaluate/SKILL.md and follow it to evaluate <model> with agent <agent> on <task-root> at the issue level — e.g. tasks/reward/trl_gsm8k_threaded_reward_order with agent codex.
```

The agent picks up the [harbor-evaluate skill](skills/harbor-evaluate/SKILL.md) and runs the whole flow for you: environment and credential setup, launching and monitoring the trial, validity checks on each `report.json`, and score aggregation. Swap `issue` for `solution` to evaluate repairs instead.

To drive the harness yourself:

```bash
# Validate a task
python3 -m autorlbench validate tasks/reward/slime_retool_length_reward_bonus

# Rerun a task's experiment on its original workspace (prepare + run_spec.json,
# no agent, no verifier) — for task submitters to confirm their environment works
python3 -m autorlbench rerun tasks/reward/slime_retool_length_reward_bonus

# Run an agent through Harbor (pip install harbor)
python3 -m autorlbench harbor-evaluate tasks/reward --evaluation-level issue \
  --judge-model gpt-5.6-terra --issue-votes 3 --agent codex --model <model>
```

`harbor-evaluate` records each run under `outputs/harbor-evaluate/<task_id>/<agent>-<model>/<timestamp>/`: the command as an executable `command.sh`, the effective Harbor command, a live `prepare.log` and `harbor.log` (both `tail -f`-able while the run is going), and the final `report.json`. Only stage-start lines go to the terminal; everything else lands in those log files.

`rerun` is the submitter-side environment check: the framework pulls the digest-pinned shared image, launches prepare and rerun containers from it, runs `prepare.sh`, and then starts the experiment that the task-root `run_spec.json` declares — no agent, no verifier, no report gate. Each run records itself under `outputs/rerun/<task_id>/<timestamp>/` in the same layout as `harbor-evaluate`: the command as an executable `command.sh`, live `tail -f`-able `prepare.log` and `rerun.log`, the final `report.json`, the experiment's logs under `results/`, and the workspace copy. For contribution review, a few training steps in `rerun.log` are enough to show that the image and `prepare.sh` can start the experiment; the experiment's own exit code is not judged, since a buggy run is expected to fail.

Run `python3 -m autorlbench --help` for every option. The issue verifier calls an OpenAI-compatible judge through `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

## Contributing

We welcome both problematic runs and healthy reference runs. Bring the issue materials, or add the repaired run when it exists; an agent does the packaging — inside a clone of this repository, using the [package-task](skills/package-task/SKILL.md) skill. Every task runs in one of the eight fixed shared images in [ENVIRONMENTS.md](ENVIRONMENTS.md): run your buggy run in one of them and ship that run's artifacts. There is no custom-image exception. The final contribution gate is the [validate-task](skills/validate-task/SKILL.md) review, including the startup rerun logs. Contribute **two valid tasks** and you become a co-author on the benchmark paper. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [contribution guide](https://thinking-space.github.io/AutoRLBench/contribute.html).

## License

Apache-2.0. Each task's workspace keeps the license of its upstream code.
