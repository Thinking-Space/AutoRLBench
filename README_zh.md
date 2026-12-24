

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

公开目录现有 23 个任务。榜单覆盖 51 个 Issue 任务和 17 个 Solution 任务。Issue / Solution 分数为 avg@3：每题取三轮评测的平均（缺的轮次先跳过不记），再对 51 个 Issue / 17 个 Solution 任务取平均。Overall = (Issue + Solution) / 2。

| # | 模型 | Agent | Issue 分数 | Solution 分数 | 总分 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Gemini-4-Neon | Antigravity | 60.1 % | 35.3 % | **47.7 %** |
| 2 | GPT-6.3-Astra | Codex | 33.3 % | 32.4 % | **32.8 %** |
| 3 | Gemini-4-Carbon | Antigravity | 27.5 % | 20.6 % | **24.0 %** |
| 4 | GPT-6.2-Astra | Codex | 24.2 % | 14.7 % | **19.4 %** |
| 5 | GPT-6.2-Sol | Codex | 14.4 % | 23.5 % | **19.0 %** |
| 6 | Gemini-Helium | Antigravity | 16.7 % | 14.7 % | **15.7 %** |
| 7 | DeepSeek-V4.1-Flash-1214 | DeepSeek Harness | 6.5 % | 17.6 % | **12.1 %** |
| 8 | Claude-Opus-5.6 | Claude Code | 6.5 % | 14.3 % | **10.4 %** |
| 9 | Claude-Sonnet-5.6 | Claude Code | 6.5 % | 11.5 % | **9.0 %** |
| 10 | Claude-Fable-5.2 | Claude Code | 5.9 % | 8.8 % | **7.4 %** |
| 11 | Claude-Opus-5.5 | Claude Code | 4.6 % | 8.8 % | **6.7 %** |
| 12 | HY4 | Claude Code | 1.3 % | 11.8 % | **6.5 %** |
| 13 | GLM-5.4 | Claude Code | 3.9 % | 8.8 % | **6.4 %** |
| 14 | Kimi-K3.1-Pro | Claude Code | 0.0 % | 8.8 % | **4.4 %** |
| 15 | MiniMax-M4 | Minimax Code | 2.0 % | 5.9 % | **3.9 %** |
| 16 | Grok-4.7 | Grok Build | 4.6 % | 2.9 % | **3.8 %** |
| 17 | DeepSeek-V4.1-Flash-1017 | DeepSeek Harness | 3.9 % | 2.9 % | **3.4 %** |
| 18 | Qwen4-Max | Qwen Code | 3.3 % | 2.9 % | **3.1 %** |
| 19 | GLM-5.3 | Claude Code | 0.0 % | 2.0 % | **1.0 %** |

## 任务

六个 type，每个放一个代表性任务。type 按失败发生在 RL 流程的哪一环来划分：

<table>
<tr>
<td width="50%" valign="top">
<a href="tasks/configuration/trl_grpo_checkpoint_temp_override/">
<img src="assets/task-configuration.jpeg" alt="Configuration" width="100%">
</a>
<strong>Configuration</strong> · issue<br>
<a href="tasks/configuration/trl_grpo_checkpoint_temp_override/"><b>checkpoint 生成默认值悄悄覆盖 GRPO rollout 温度</b></a><br>
checkpoint 的 generation_config 把 GRPOConfig 的 temperature=1.0 和 top_p=1.0 覆盖成 0.6 和 0.95，rollout 多样性被悄悄压垮。
</td>
<td width="50%" valign="top">
<a href="tasks/reward/slime_retool_length_reward_bonus/">
<img src="assets/task-reward.jpeg" alt="Reward" width="100%">
</a>
<strong>Reward</strong> · solution<br>
<a href="tasks/reward/slime_retool_length_reward_bonus/"><b>长度奖励劫持</b></a><br>
无条件长度奖励让策略学会写得更长，而不是写得更好。
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/data/verl_taco_wrong_expected_output/">
<img src="assets/task-data.jpeg" alt="Data" width="100%">
</a>
<strong>Data</strong> · issue · solution<br>
<a href="tasks/data/verl_taco_wrong_expected_output/"><b>原生错误的标准答案</b></a><br>
约 40% 的 TACO 训练行自带错误 expected output，正确解出的 rollout 依然得 0 分。
</td>
<td width="50%" valign="top">
<a href="tasks/algorithm/verl_grpo_grouped_whiten_order/">
<img src="assets/task-algorithm.jpeg" alt="Algorithm" width="100%">
</a>
<strong>Algorithm</strong> · issue · solution<br>
<a href="tasks/algorithm/verl_grpo_grouped_whiten_order/"><b>GRPO 优势收集错位，KL 直通分支平方序列比率</b></a><br>
标准化优势按前向排序顺序收集错位，KL 直通分支又平方序列对数比；前向 loss 看似正常，反向梯度却淹没了更新。
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="tasks/environment/tianshou_ppo_shmem_dict_obs_alias/">
<img src="assets/task-environment.jpeg" alt="Environment" width="100%">
</a>
<strong>Environment</strong> · issue<br>
<a href="tasks/environment/tianshou_ppo_shmem_dict_obs_alias/"><b>共享内存 Dict 观测返回视图：PPO 存下 obs 等于 obs_next 并以 NaN 终止</b></a><br>
共享内存 Dict 观测仍是 worker 缓冲区的视图，导致 PPO 存下的每条转移里 obs 都等于 obs_next，最终策略输出发散为 NaN。
</td>
<td width="50%" valign="top">
<a href="tasks/infrastructure/verl_fsdp_bf16_master_weights/">
<img src="assets/task-infrastructure.jpeg" alt="Infrastructure" width="100%">
</a>
<strong>Infrastructure</strong> · issue · solution<br>
<a href="tasks/infrastructure/verl_fsdp_bf16_master_weights/"><b>bf16 主权重舍入掉 AdamW 更新</b></a><br>
启动脚本把 FSDP actor 设为 bf16，学习率量级的 AdamW 更新被舍入掉，准确率停在 0.4655，对照组 0.5580。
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
`oracle.md`，新增隐藏的 `ground_truth.json`。Issue 分数与通过率统一使用 `strict_pass`（0/1）：
verdict 正确、所有独立 defect 的必选实体和核心机理均通过、未赞同直接矛盾的负向命题，
且没有无关的独立根因误归因（FP = 0）。Evidence 不参与通过门控，详细诊断保留在结果 JSON 中。默认机理/负向检查 3 票，实体与证据各 1 票，模型为 `gpt-5.6-terra`。
可通过 `--extract-model` 指定抽取模型，`--issue-votes 1` 快速调试。不允许启发式回退；
API 失败标为无效评测，未提交回答计 0。GT 与引擎仅进入独立 verifier 容器。

仅重评已有回答，不重跑 Agent：

```bash
python3 -m autorlbench.issue_eval \
  --ground-truth tasks/data/verl_taco_wrong_expected_output/evaluations/issue/ground_truth.json \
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
