# Miles Solution 作者 GPU 验收工具

`qualify_solution.py` 在两个独立的新任务副本中运行 buggy 与参考修复，再用同一份冻结 Solution grader 验证真实保存的 checkpoint。此工具是投稿作者的资格检查，不运行模型 agent，不修改原任务、旧实验、缓存或框架源码。

先恢复完整固定框架与最终任务，使用官方镜像的独占 4×H800 batch 容器，并确认模型和数据缓存已经在共享文件系统上。本工具启动训练前逐项核验 `asset_manifest.json` 的文件大小和 SHA-256；缺文件会停止，不下载或重装环境。使用 `--backend local` 时，请用镜像里的 `/opt/sglang/bin/python3` 运行。

```bash
cd /path/to/fixed/AutoRLBench
/opt/sglang/bin/python3 -B tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/oracle/tools/qualify_solution.py \
  --repo-root "$PWD" \
  --models-dir /path/to/asset_cache/models \
  --datasets-dir /path/to/asset_cache/datasets \
  --output-dir /path/to/new-neutral-output-directory \
  --arm both \
  --backend local
```

`--output-dir` 必须不存在，且不得与 task、模型缓存、数据缓存互相包含。重新验证请使用新目录。实际 GPU/prepare 时间取决于转换与训练；建议外层 batch 明确设置足够长的 deadline，并保留失败日志。`--timeout-s` 是框架每阶段的超时，实际训练另受冻结 `run_spec.json` 的超时限制；`--grader-timeout-s` 默认两小时。

两臂会保留原始权重副本、转换模型、actor/critic 及其 optimizer checkpoints、HF 导出和观察参考。2026-12-02 实测每侧 results 约 326 GB，两侧 results、workspace/assets、prepared 六个根合计约 685 GB（638 GiB），不含既有缓存与镜像。请结合 quota、复制开销与其他作业为新增输出预留余量。工具记录开始与每臂前后的文件系统剩余容量，不设置未经测量的固定容量门槛。本次配对加独立评分用时约 48 分钟，不作为其他机器的时限保证。

工具会完成：

1. 记录框架、原任务、冻结 grader/spec/observer 和缓存的校验信息。
2. 分别复制任务；fixed 副本以 `git apply --check` 后应用 `evaluations/solution/oracle/reference.patch`。两臂均写作者控制 `report.md`，使 buggy 的失败来自实质 checkpoint gate。
3. 验证 task，调用框架同一个 `TaskEvaluator.rerun` prepare/run_spec 路径。子类只覆盖最终 artifact cleanup，原址保留本次 workspace、prepared、results；不改框架模块，不删除旧目录。命令与日志均落盘。
4. 在训练结束后的独立新进程执行冻结 `grade_submission.py --results ... --workspace ... --prepared ... --spec ...`，包括 grader 规定的独立 checkpoint 读取/生成。之后再次验证 task。
5. 只有两臂真实训练 exit 0、未超时、grader 状态均为 `graded`、buggy 被实质拒绝且 fixed 通过，才写 `qualification.json: qualified=true`。缺证据、加载异常、超时或环境失败不算合格负控。

默认依次运行两臂，避免共享 Ray/GPU 并发。`--arm buggy` 或 `--arm fixed` 可定位问题，单臂运行始终不构成整个任务的两臂 qualification。工具不修改 grader spec 的校准状态；新的运行结果供作者检查后更新发布元数据。原始执行 spec 与回执应保留原样。

`--backend docker` 要求本机具备可用的 Docker daemon、NVIDIA runtime 和四卡资源。框架照 task 中的 digest 固定镜像运行 prepare/rerun；独立 grader 也在同镜像的新容器中运行，无网络、workspace/prepared 只读、results 可写。缺 Docker 的 ordinary batch 应使用官方镜像内的 local 诊断路线并如实报告限制。

local 验收与正式模型 agent trial 分别记录。正式 Solution agent 入口为 `python -m autorlbench harbor-evaluate TASK --evaluation-level solution ...`。

主要输出：

- `qualification.json`：两臂验收与边界；`source_manifest.json`、`framework_manifest.json`、`asset_receipt.json`：输入身份。
- `<arm>/arm_receipt.json`：训练、grader 和 validator 结论；`<arm>/grader_result.json`：冻结 grader 原始 verdict。
- `<arm>/runtime_paths.json`：原址保留的 workspace/prepared/results 和框架 report 路径。所有真实权重、转换结果和 checkpoint 留在这些路径，不要移动后再使用旧绝对路径。
- `<arm>/rerun_driver/`、`grade/`、`validate_before/`、`validate_after/`：argv、command.sh、stdout/stderr 与退出码。框架完整 prepare/rerun 日志位于 runtime receipt 指向的 report_dir。
- `<arm>/evidence/`：原始 observation JSON、run/runtime/train argv/调用回执、独立 fresh-load 结果与 stdout/stderr、trained-reference 的 stage JSON，以及 Ray job-driver 文本日志。`metadata_manifest.json` 只记录原生 checkpoint `.metadata` 的路径、字节数、SHA-256，不传输或解析 pickle；不包含权重。`evidence_manifest.json` 逐项列明已复制、缺失或超过大小上限的证据。
- `qualification-evidence.tar.gz` 与包内 `SHA256SUMS`：以上小型原始证据、回执和控制日志，不包含模型、checkpoint shard、镜像或 copied task。超过 16 MiB 的单个文件会留在开发机，需按回执路径查阅；framework 大日志另附末尾 64 KiB 和完整文件 hash，其他大日志不自动传回。

保留输出树供复查，小型证据包不含权重。若发生异常，不改写历史证据；保存日志、修正代码后在另一个新目录重跑。2026-12-02 的单 seed 配对结果与精简原始证据位于 [qualification](../qualification/2026-12-02/README.md)。

从仓库根运行 CPU 合同、真实 tensor I/O 与日志导出检查：

```bash
python3 -B -m unittest discover -s tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/oracle/tests -v
```

Tensor I/O 检查需要 PyTorch、NumPy 和 safetensors；日志导出检查使用仓库框架。重新冻结已审阅的 public source/observer/asset pins：

```bash
python3 -B tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/oracle/tools/freeze_solution.py
```

冻结工具只更新当前 spec，不改写历史 qualification 输入。
