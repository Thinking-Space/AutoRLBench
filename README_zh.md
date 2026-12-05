

<p align="center">
  <a href="https://thinking-space.github.io/AutoRLBench/"><img src="assets/logo.png" alt="AutoRLBench" width="360"></a>
</p>

<p align="center">
  <a href="https://thinking-space.github.io/AutoRLBench/"><img alt="Website" src="https://img.shields.io/badge/Website-thinking--space.github.io-4285F4?logo=googlechrome&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-0.1-FFB000?logo=trophy&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/#tasks"><img alt="Tasks" src="https://img.shields.io/badge/Tasks-6%20types-00C853?logo=stack&logoColor=white"></a>
  <a href="https://thinking-space.github.io/AutoRLBench/contribute.html"><img alt="Contribute" src="https://img.shields.io/badge/Contribute-a%20run-7B1FA2?logo=git-pull-request&logoColor=white"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-D22128?logo=apache&logoColor=white"></a>
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-README-3498DB"></a>
</p>

一个面向真实、可复现 RL 训练运行的 benchmark，也是一个开放征集。每个任务都来自一次真实跑坏的训练：agent 要找到根因（**issue**），有修复版本的任务还要改好并重跑（**solution**）。

<p align="center"><img src="assets/ai-trains-ai.jpeg" alt="AI Trains AI" width="480"></p>

## 🚀 新闻
- **2026 年 11 月 17 日** — 更新 AutoRLBench [博客](https://thinking-space.github.io/AutoRLBench/blog.html)，分享我们在真实 RL 训练失败上评测 agent 的发现。
- **2026 年 11 月 2 日** — 公开第一版任务列表：共 18 个任务，其中 13 个支持 solution 级评测。
- **2026 年 10 月 24 日** — 正式开始征集贡献（call for contributions），并在 leaderboard 中加入 Kimi-K3.1-Pro 评测结果。
- **2026 年 10 月 19 日** — 发布 GitHub 仓库与网站。

## Leaderboard

下表为此前发布的旧版评测。新版结构化 Issue 结果记录在各次新运行中；本次迁移不改写历史成绩。

AutoRLBench Leaderboard，issue + solution 双档成绩。总分为全部已评测 run（issue + solution）的合并通过率（通过数 / 总数），不是两档分数的平均。

| # | 模型 | Agent | Issue 分数 | Solution 分数 | 总分 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | GPT-6.2-Sol | Codex | 37.0 % | 41.7 % | **39.7 %** |
| 2 | HY4 | Claude Code | 35.2 % | 31.8 % | **34.2 %** |
| 3 | GPT-6.1-Sol | Codex | 41.2 % | 19.0 % | **33.3 %** |
| 4 | GPT-6.2-Astra | Codex | 28.3 % | 37.5 % | **33.3 %** |
| 5 | DeepSeek-V4.1-Flash | Dsh | 33.3 % | 19.0 % | **29.5 %** |
| 6 | Qwen4-Max | Qwen Code | 29.6 % | 25.0 % | **28.2 %** |
| 7 | GLM-5.3 | Claude Code | 31.5 % | 16.7 % | **26.9 %** |
| 8 | Claude-Fable-5.1 | Claude Code | 17.0 % | 41.7 % | **26.0 %** |
| 9 | Gemini-4-Argon | Claude Code | 19.2 % | 36.4 % | **25.7 %** |
| 10 | GPT-6-Astra | Codex | 29.6 % | 16.7 % | **24.4 %** |
| 11 | Grok-4.7 | Grok Build | 27.8 % | 16.7 % | **24.4 %** |
| 12 | Qwen3.8-Max | Qwen Code | 16.7 % | 29.2 % | **20.5 %** |
| 13 | Kimi-K3.1-Pro | Claude Code | 16.7 % | 12.5 % | **15.4 %** |
| 14 | Kimi-K3 | Claude Code | 3.7 % | 12.5 % | **6.4 %** |
| 15 | DeepSeek-V4-Pro | Claude Code | 5.7 % | 4.2 % | **5.2 %** |
| 2 | HY4 | Claude Code | 34.6 % | 33.3 % | **34.2 %** |
| 3 | GPT-6.1-Sol | Codex | 40.4 % | 18.2 % | **33.8 %** |
| 4 | GPT-6.2-Astra | Codex | 27.8 % | 40.9 % | **31.6 %** |
| 5 | Qwen4-Max | Qwen Code | 28.8 % | 31.8 % | **29.7 %** |
| 6 | GLM-5.3 | Claude Code | 30.8 % | 22.7 % | **28.4 %** |
| 6 | DeepSeek-V4.1-Flash | Dsh | 32.7 % | 18.2 % | **28.4 %** |
| 8 | Gemini-4-Argon | Claude Code | 19.6 % | 43.5 % | **27.0 %** |
| 9 | GPT-6-Astra | Codex | 28.8 % | 18.2 % | **25.7 %** |
| 9 | Grok-4.7 | Grok Build | 26.9 % | 22.7 % | **25.7 %** |
| 11 | Claude-Fable-5.1 | Claude Code | 20.8 % | 31.8 % | **24.0 %** |
| 12 | Qwen3.8-Max | Qwen Code | 17.3 % | 27.3 % | **20.3 %** |
| 13 | Kimi-K3.1-Pro | Claude Code | 17.3 % | 13.6 % | **16.2 %** |
| 14 | Kimi-K3 | Claude Code | 3.8 % | 13.6 % | **6.8 %** |
| 15 | DeepSeek-V4-Pro | Claude Code | 5.9 % | 4.5 % | **5.5 %** |


## 任务

六个 type，每个放一个代表性任务。type 按失败发生在 RL 流程的哪一环来划分：

<table>
<tr>
<td width="50%" valign="top">
<a href="tasks/configuration/verl_grpo_rollout_top_p_off_policy/">
<img src="assets/task-configuration.jpeg" alt="Configuration" width="100%">
</a>
<strong>Configuration</strong> · issue · solution<br>
<a href="tasks/configuration/verl_grpo_rollout_top_p_off_policy/"><b>核采样 rollout 被当作在策略训练</b></a><br>
用 <code>top_p=0.5</code> 采样 rollout，更新却在完整 softmax 上打分；熵失控让五分之一的 rollout 脱轨。
</td>
<td width="50%" valign="top">
<a href="tasks/reward/slime_retool_length_reward_bonus/">
<img src="assets/task-reward.jpeg" alt="Reward" width="100%">
</a>
<strong>Reward</strong> · issue · solution<br>
<a href="tasks/reward/slime_retool_length_reward_bonus/"><b>长度奖励劫持</b></a><br>
无条件长度奖励让策略学会写得更长，而不是写得更好。
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/data/verl_taco_difficulty_mismatch/">
<img src="assets/task-data.jpeg" alt="Data" width="100%">
</a>
<strong>Data</strong> · issue<br>
<a href="tasks/data/verl_taco_difficulty_mismatch/"><b>训练数据太难</b></a><br>
训练集是 TACO <code>VERY_HARD</code>、验证集是 <code>EASY</code>，held-out 准确率跌回起点以下。
</td>
<td width="50%" valign="top">
<a href="tasks/algorithm/verl_grpo_advantage_broadcast/">
<img src="assets/task-algorithm.jpeg" alt="Algorithm" width="100%">
</a>
<strong>Algorithm</strong> · issue<br>
<a href="tasks/algorithm/verl_grpo_advantage_broadcast/"><b>GRPO advantage 广播</b></a><br>
advantage 广播替换了逐样本 advantage，导致策略崩溃。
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
<a href="tasks/infrastructure/verl_moe_token_normalization/"><b>MoE 辅助梯度缺少 token 归一化</b></a><br>
per-token loss 回调缺少 token 计数，MoE z-loss 梯度从未被归一化。
</td>
</tr>
</table>

## 一个任务怎么跑

```text
prepare ──▶ agent ──▶ [rerun] ──▶ verifier
  │           │          │            │
  │           │          │            └─ issue:    结构化 GT：verdict + 实体 + 原子机理（evidence 不阻断）
  │           │          │               solution: 按指标门槛判定重跑产出的日志
  │           │          └─ 仅 solution：harness 按任务的 run_spec.json，
  │           │             在 agent 修好的 workspace 上重跑实验
  │           └─ 读取 instruction.md 与一份可写的 workspace/
  └─ 拉取钉死版本的模型与数据集（唯一联网的阶段）
```

各阶段各自起容器，用的是同一个预构建镜像。oracle 与 verifier 只挂进 verifier 阶段。

solution 层里 agent 只负责修 workspace 并提交 `report.md`，**不自己启动训练**。harness 会清掉任务声明的日志目录，在修好的 workspace 上重跑实验，只对这一遍的新日志判分。没交 `report.md` 就不重跑也不判分，直接记 0 分。

Issue 已切换到共用的[结构化评测器](autorlbench/issue_eval/README.md)。每题保留原始
`oracle.md`，新增隐藏的 `ground_truth.json`。主分数 `score = core_pass`（0/1）：
verdict 正确、所有独立 defect 的必选实体和核心机理均通过、且未赞同直接矛盾的负向命题。
Evidence 不参与通过门控；另存 `strict_pass`、`defect_recall`、`tiered_score` 和
`evidence_score`。默认机理/负向检查 3 票，实体与证据各 1 票，模型为 `gpt-5.6-terra`。
可通过 `--extract-model` 指定抽取模型，`--issue-votes 1` 快速调试。不允许启发式回退；
API 失败标为无效评测，未提交回答计 0。GT 与引擎仅进入独立 verifier 容器。

仅重评已有回答，不重跑 Agent：

```bash
python3 -m autorlbench.issue_eval \
  --ground-truth tasks/reward/slime_retool_length_reward_bonus/evaluations/issue/ground_truth.json \
  --answer /path/to/agent_answer.md --result /path/to/review/result.json --votes 3
```

## 目录

| 路径 | 内容 |
| --- | --- |
| [`tasks/`](tasks/) | 按 type 分组的 benchmark 任务 |
| [`autorlbench/`](autorlbench/) | 评测框架：任务加载、校验、运行时、agent 适配器、CLI |
| [`ENVIRONMENTS.md`](ENVIRONMENTS.md) | 全部任务运行的 8 个固定共享环境镜像 |
| [`skills/package-task/`](skills/package-task/) | 把 raw task 打包成任务的 agent skill |
| [`skills/validate-task/`](skills/validate-task/) | 检查任务实验、证据和评分的 agent skill |
| [`tests/`](tests/) | 框架单元测试 |
| [`page/`](page/) | 网站源码，部署到 GitHub Pages |

## 任务结构

```text
tasks/<type>/<task_id>/
├── README.md               # 摘要、难度、参考解、判分方式
├── task.toml               # 元数据与环境镜像
├── run_spec.json            # harness 重跑命令、环境、超时与日志根目录
├── workspace/              # agent 看到的那次运行：代码、配置、日志、指标
├── environment/prepare.sh  # 拉取钉死版本的模型与数据集（唯一联网阶段）
└── evaluations/
    ├── issue/              # instruction.md · oracle.md · ground_truth.json · verifier/
    └── solution/           # instruction.md · oracle/ · verifier/（grader_spec.json）
```

## 快速开始

最快的评测方式是直接交给 AI agent：克隆本仓库、在仓库里打开你的 agent，粘贴下面这一行即可：

```text
Read skills/harbor-evaluate/SKILL.md and follow it to evaluate <model> with agent <agent> on <task-root> at the issue level — e.g. tasks/reward/trl_gsm8k_threaded_reward_order with agent codex.
```

agent 会加载 [harbor-evaluate skill](skills/harbor-evaluate/SKILL.md) 并跑完全程：环境与凭证准备、评测的启动与监控、逐份 `report.json` 的有效性检查、分数聚合。把 `issue` 换成 `solution` 即可评测修复级。

自己驱动评测框架：

```bash
# 校验一个任务
python3 -m autorlbench validate tasks/reward/slime_retool_length_reward_bonus

# 在原始 workspace 上重跑任务的实验（prepare + run_spec.json，
# 不含 agent、不含 verifier）—— 供任务提交者确认环境有效
python3 -m autorlbench rerun tasks/reward/slime_retool_length_reward_bonus

# 通过 Harbor 运行 agent（pip install harbor）
python3 -m autorlbench harbor-evaluate tasks/reward --evaluation-level issue \
  --judge-model gpt-5.6-terra --issue-votes 3 --agent codex --model <model>
```

`rerun` 是面向任务提交者的环境检查：框架拉取 digest-pinned 共享镜像，拉起对应的 prepare 与 rerun 容器，先运行 `prepare.sh`，再按任务根目录 `run_spec.json` 声明的实验启动训练——不跑 agent、不跑 verifier、没有 report 门槛。每次运行记录在 `outputs/rerun/<task_id>/<时间戳>/` 下，布局与 `harbor-evaluate` 一致：可执行的 `command.sh`、可 `tail -f` 的实时 `prepare.log` 与 `rerun.log`、最终的 `report.json`、实验日志 `results/`，以及 workspace 拷贝。贡献审核只要求 `rerun.log` 中出现几个真实训练 step，足以证明镜像和 `prepare.sh` 能把实验启动起来；实验自身的退出码不用于判定，因为 buggy run 本来就预期失败。

全部参数见 `python3 -m autorlbench --help`。issue 档的 verifier 通过 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY` 调用 OpenAI 兼容的 judge。

## 贡献

有问题的 run 和健康的对照 run 都欢迎。带上 issue 所需材料即可，已有修复版本时再补上 solution 运行；打包由 agent 在本仓库的 clone 中、用 [package-task](skills/package-task/SKILL.md) skill 完成。所有任务都跑在 [ENVIRONMENTS.md](ENVIRONMENTS.md) 中 8 个固定的共享镜像之一上：请在这 8 个环境之一里跑你的 buggy run，并提交那次运行的产物；没有 custom image 例外。最终贡献门槛是 [validate-task](skills/validate-task/SKILL.md) 审查，包括启动性 rerun 的日志。贡献**两个有效任务**即可成为 benchmark 论文的共同作者。详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与[贡献指南](https://thinking-space.github.io/AutoRLBench/contribute.html)。

## 许可

Apache-2.0。各任务的 workspace 沿用其上游代码的许可。
