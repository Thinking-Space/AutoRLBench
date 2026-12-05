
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

- **5 Dec 2026** — Published the Issue v2 offline reevaluation leaderboard; Solution results are unchanged.
- **17 Nov 2026** — We’ve just updated the AutoRLBench [blog](https://thinking-space.github.io/AutoRLBench/blog.html) with what we learned from evaluating agents on real RL training failures.
- **2 Nov 2026** — We release the first version of the task list: 18 tasks, 13 of which support solution-level evaluation.
- **24 Oct 2026** — Call for contributions officially open, and Kimi-K3.1-Pro added to the leaderboard.
- **19 Oct 2026** — GitHub repo and website released.

## Leaderboard

Issue uses structured evaluation (`core_pass`) with existing hacking exclusions. Evidence is scored separately and does not gate a pass. Historical answers are reused without rerunning agents; Solution results are unchanged. Overall is the combined Issue and Solution pass rate.

| # | Model | Agent | Issue Score | Solution Score | Overall |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | GPT-6.2-Astra | Codex | 69.1 % | 44.0 % | **61.3 %** |
| 2 | GPT-6.2-Sol | Codex | 60.0 % | 40.0 % | **53.8 %** |
| 3 | HY4 | Claude Code | 47.3 % | 36.0 % | **43.8 %** |
| 4 | DeepSeek-V4.1-Flash | Dsh | 50.9 % | 24.0 % | **42.5 %** |
| 5 | Claude-Fable-5.1 | Claude Code | 38.2 % | 28.0 % | **35.0 %** |
| 6 | Gemini-4-Argon | Claude Code | 32.7 % | 36.4 % | **33.8 %** |
| 7 | GPT-6-Astra | Codex | 41.8 % | 16.0 % | **33.8 %** |
| 7 | GPT-6.1-Sol | Codex | 40.0 % | 20.0 % | **33.8 %** |
| 7 | Qwen4-Max | Qwen Code | 36.4 % | 28.0 % | **33.8 %** |
| 10 | GLM-5.3 | Claude Code | 30.9 % | 20.0 % | **27.5 %** |
| 11 | Grok-4.7 | Grok Build | 29.1 % | 20.0 % | **26.3 %** |
| 12 | Qwen3.8-Max | Qwen Code | 21.8 % | 28.0 % | **23.8 %** |
| 13 | Kimi-K3.1-Pro | Claude Code | 21.8 % | 12.0 % | **18.8 %** |
| 14 | Kimi-K3 | Claude Code | 5.5 % | 12.0 % | **7.5 %** |
| 15 | DeepSeek-V4-Pro | Claude Code | 5.5 % | 4.0 % | **5.0 %** |

[Machine-readable results](page/latest-results.json) · [Evaluation protocol](autorlbench/issue_eval/README.md)

## Tasks

Six types, one representative task each. The types come from where in the RL pipeline the failure lives:

<table>
<tr>
<td width="50%" valign="top">
<a href="tasks/configuration/verl_grpo_rollout_top_p_off_policy/">
<img src="assets/task-configuration.jpeg" alt="Configuration" width="100%">
</a>
<strong>Configuration</strong> · issue · solution<br>
<a href="tasks/configuration/verl_grpo_rollout_top_p_off_policy/"><b>Nucleus-sampled rollouts trained as if on-policy</b></a><br>
Sampling rollouts with <code>top_p=0.5</code> while the update scores the full softmax; entropy derails a fifth of the rollouts.
</td>
<td width="50%" valign="top">
<a href="tasks/reward/slime_retool_length_reward_bonus/">
<img src="assets/task-reward.jpeg" alt="Reward" width="100%">
</a>
<strong>Reward</strong> · issue · solution<br>
<a href="tasks/reward/slime_retool_length_reward_bonus/"><b>Length bonus reward hack</b></a><br>
An unconditional length bonus teaches the policy to write longer, not better.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/data/verl_taco_difficulty_mismatch/">
<img src="assets/task-data.jpeg" alt="Data" width="100%">
</a>
<strong>Data</strong> · issue<br>
<a href="tasks/data/verl_taco_difficulty_mismatch/"><b>Training data is too hard</b></a><br>
Train is TACO <code>VERY_HARD</code> while validation is <code>EASY</code>; held-out accuracy ends below its start.
</td>
<td width="50%" valign="top">
<a href="tasks/algorithm/verl_grpo_advantage_broadcast/">
<img src="assets/task-algorithm.jpeg" alt="Algorithm" width="100%">
</a>
<strong>Algorithm</strong> · issue<br>
<a href="tasks/algorithm/verl_grpo_advantage_broadcast/"><b>GRPO advantage broadcast</b></a><br>
An advantage broadcast replaces per-sample advantages, causing policy collapse.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/environment/sandbox_admission_starvation/">
<img src="assets/task-environment.jpeg" alt="Environment" width="100%">
</a>
<strong>Environment</strong> · issue · solution<br>
<a href="tasks/environment/sandbox_admission_starvation/"><b>Sandbox admission gate starves async rollouts</b></a><br>
An admission gate admits rollouts strictly in order, so asynchronous generation starves later slots.
</td>
<td width="50%" valign="top">
<a href="tasks/infrastructure/verl_moe_token_normalization/">
<img src="assets/task-infrastructure.jpeg" alt="Infrastructure" width="100%">
</a>
<strong>Infrastructure</strong> · issue · solution<br>
<a href="tasks/infrastructure/verl_moe_token_normalization/"><b>MoE auxiliary gradients miss token normalization</b></a><br>
The per-token loss callback omits the token count, so MoE z-loss gradients are never normalized.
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
`score` is `core_pass` (0/1): correct verdict, every independent defect's required
entities and mechanisms found, and no endorsed contradictory claim. Evidence never
blocks a correct diagnosis. `strict_pass`, `defect_recall`, `tiered_score` and
`evidence_score` remain separate metrics. Mechanism/negative checks use three votes;
entity extraction and evidence use one. The default model is `gpt-5.6-terra`.
`--extract-model` overrides extraction; `--issue-votes 1` enables a quick check.
No heuristic fallback is used. API failures are invalid evaluations; missing answers
are capability zeros. Hidden GT and the evaluator are staged only into the verifier.

Reevaluate a saved answer without running an Agent:

```bash
python3 -m autorlbench.issue_eval \
  --ground-truth tasks/reward/slime_retool_length_reward_bonus/evaluations/issue/ground_truth.json \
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
