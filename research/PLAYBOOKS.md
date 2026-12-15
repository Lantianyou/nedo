# NeDO 研究操作手册

每轮先写一句可以被推翻的预测，标明对照、改动、目标量、护栏和停止条件。把提交、等结果和判断分开。调度器负责设备，研究者负责解释结果。正式晋级沿用 [AGENTS.md](../AGENTS.md) 的标准。

## 认领一个问题（Vercel Board）

任务、认领、依赖、线程与历史全部直接使用官方 [Vercel Board](https://vercel.com/docs/board)（`@vercel/board` / `vb`），不再自建本地数据库。`just board` 是 `vb` 的薄封装，会自动读取 `~/.local/share/nedo/board.json`（或 `BOARD_URL` / `NEDO_BOARD_SCOPE`）中的团队与默认频道（`nedo`）。

```bash
just board whoami
just board tasks nedo
task_id=$(just board tasks create nedo "EquivOptV5 output-head ablation: compare no-RMS vs bounded radial gain." --label kind=research --as solver-a)
just board tasks claim "$task_id" --as solver-a
```

- 列出待办与全部任务：`just board tasks nedo` / `just board tasks nedo --state all`。打开官方 Web Inspector：`just board inspect`。
- 依赖与去重：独立验证用 `just board tasks create nedo "Audit cold & native results" --needs "$task_id" --idempotency-key audit-v5`；多个依赖可重复传 `--needs`。
- 租约与结案：Vercel 托管 Board 单次认领租约上限 5 分钟，token 由 `vb` 自动保存在 `~/.config/board/claims/`，不会打印到终端。续租用 `just board tasks renew "$task_id" --as solver-a`，让出用 `release`，等待人工介入用 `block "$task_id" "reason"`，结案用 `complete "$task_id" "decision and evidence"`。
- 关联集群作业：提交 Batch 时传 `--task "$task_id"`，执行器会在 `nedo` 频道幂等登记并持有对应的集群执行任务（`--kind running` 避免 5 分钟租约过期），并在父任务线程中回复派发与完成证据，同时创建带 `--needs` 依赖的 `kind=review` 复核任务。研究主线自身的长期任务也建议用 `--kind running` 登记，避免每 5 分钟手工 `renew`。集群的运行目录和 GPU 租约仍独立保存在 NFS，禁止因 Board 认领到期而重发训练。

## 集群优先单卡执行（`just gpu-run`）与多卡并行测试

本机 `alan`（NVIDIA GB10）仅作桌面与控制端；**包括所有 subagent 在内，所有 GPU 测试、profiling、评测与原型验证默认直接上 23 卡 RTX 4090 集群并尽可能多卡并行**，不要先在 CPU 上试再切 GPU，也不要默认占用本机 GB10（仅在明确要求时传 `--local` 或 `NEDO_GPU_TARGET=local`）：

```bash
# 在 1 张自动加锁的空闲 RTX 4090 上运行任意脚本 / 模块 / 命令（自动快照未提交改动，不污染工作树）
just gpu-run -c "import torch; print(torch.cuda.get_device_name(0))"

# 多卡 work-stealing 并行跑 GPU 单测或全量快测（默认最多借 8 张空闲 RTX 4090）
just test-gpu
just test-gpu --max-gpus 12 tests/test_official_lopt_models.py
just test-fast
```

- **Dirty worktree 零摩擦**：`sync_sha.sh --snapshot` 使用临时 `GIT_INDEX_FILE` 将未提交改动打包为内容寻址的临时 commit 快照并同步到 `/data/shared/checkouts/<sha>`，不会修改 `HEAD`、暂存区或工作树；subagent 在独立 worktree 里无需反复临时提交即可直接上集群空卡。
- **优先借评测卡、不足再借空闲 DDP 卡**：优先调度 `gpu-131`/`gpu-133` 空闲评测卡，自动避开已加锁训练 lane 与排队中的作业，遇并发抢卡自动换卡（无轮询 sleep）。

## 通用多卡批量实验（`just batch-run`）与共享资产

所有多架构/多种子训练、配对冷评、原生轨迹评测和诊断批量实验，均使用仓库内置的动态工作池调度器：

```bash
just batch-run research/demo/manifest.json --plan
just verify-diff
just batch-run research/demo/manifest.json --task "$task_id" --max-gpus 22 --collect-dir ~/.local/share/nedo/reviews/demo
```

- **动态工作窃取（work stealing）**：不必把点数凑成与空卡数相等。40 个点遇到 12 张空卡会立即起 12 个 worker，任一卡跑完立刻接下一个点；遇并发占卡（`busy`）自动归队重派；再次提交同一清单只派发没有尝试记录的点。已失败、超时或已开始但没有终态的点均保留。使用新的 `--replicate` 区分有意重复，`--force` 只允许全新批次。
- **防呆护栏（dirty 检查 / 断连恢复 / 卡死检测 / 验收分离）**：默认拒绝在 dirty 工作树上直接跑 `HEAD`（开发态传 `--snapshot` 打包脏工作树，或显式 `--allow-dirty-head`）；远端 worker 独立会话并忽略 `SIGHUP`，遇到 SSH 断连（`rc=255`）自动基于 `lease` 文件锁重连回收 `exit.json` 而不重复派发；可配 `--stall-timeout`（或在 manifest 中设 `stall_timeout`）提前终止无日志输出的卡死 GPU 内核；且调度层始终区分 `execution_status` 与科学验收（禁止按幸存者子集评分）。
- **Manifest 格式**：支持点数组，或带公共默认字段的对象（`name`、`script` 或 `module`、`common_args`、`out_flag`、`env`、`timeout`、`points`）。参数支持 `{out}`、`{name}`、`{slot}` 占位符；默认自动追加 `--out <nfs_point_dir>`（设 `"out_flag": null` 可关闭）。
- **自动同步与汇总**：默认调用 `sync_sha.sh`（同步并在 `gpu-130`/`gpu-131`/`gpu-133` 并行刷新 NFS 目录缓存，避免新 checkout 的跨节点负缓存 `ENOENT`）；结束后原子写入 `/data/shared/runs/unified/batch/<job>/summary.json` 与 `results.jsonl`，传 `--collect-dir` 自动流式拉回轻量日志与结果（跳过 `*.pt`）。
- **共享参考资产**：跨会话复用的只读权重、固定官方源码与参考快照统一放在 `/data/shared/assets/`（例如 `/data/shared/assets/official_nedo_5f9e94f`），禁止跨会话依赖 `/tmp/`。

### 长任务与断连恢复

长训练包括单点辅助任务都用 `batch-run`。需要独立官方入口时，在清单中调用仓库中的启动脚本，让它把目标文件写到 `{out}` 下。交互式 `gpu-run` 的退出码和日志尾部不足以证明远端训练完成。提交前固定并保存清单、原始 Git 提交号、计划中的任务号和所有覆盖选项，特别是 `--name`、`--replicate` 与默认 `--timeout`。

```bash
REV=$(git rev-parse HEAD)
just batch-run "$MANIFEST" --ref "$REV" --plan > "$RUN/plan.json"
just batch-run "$MANIFEST" --ref "$REV" --collect-dir "$RUN/initial"
```

本地进程退出或连接丢失时，可以从另一个终端独立执行以下命令。它只读取原批次，在共享文件系统上等候退出记录，超时后可再次执行。不会同步代码、占用 GPU、重发任务、修改远端记录或结算看板。若覆盖过计划选项，恢复时也必须带上同样的选项。核对任务号与原计划一致。

```bash
just batch-run "$MANIFEST" --ref "$REV" --reconcile --wait-exit 10800 --collect-dir "$RUN/recovered"
```

| 调度器退出码 | 证据含义 | 后续动作 |
| --- | --- | --- |
| 0 | 所有任务的启动记录与成功退出记录匹配 | 另行核验产物、物理门槛和训练日志 |
| 1 | 任务均有终态，至少一项失败或超时 | 保留失败原因，不按成功子集评分 |
| 2 | `pending` 等待记录，或 `unknown` 无法读取 | 先恢复读取。先前派发日志与目录均表明从未启动时，可重新提交原清单补齐缺项 |
| 3 | `invalid` 记录损坏或身份冲突 | 保留证据，禁止混合和覆盖 |
| 4 | 镜像传输或校验失败 | 任务状态单独保留，换空目录重新只读回收 |

只在全部任务都有可核验终态时发布本地目录。镜像以逐点退出记录重建汇总，把下载到的调度汇总保留为 `dispatch-summary.json` 和 `dispatch-results.jsonl`。轻量镜像不包含权重，单独读取登记的编号权重并校验摘要。下游验收需检查调度器退出码及实际产物，不能仅等待本地进程消失。若断连后原派发器已退出，`--reconcile` 不会替它启动尚在队列的点。

## 迭代节奏与多 Agent 并行约定

- **并行省时间是第一要义**：开发迭代直接用 `just check-changed`（改动测试文件并行上集群 GPU）与 `just test-gpu` / `just gpu-run`，不再先在 CPU 慢试再切 GPU；集群正式提交前跑 `just verify-diff`；晋级或开 PR 前跑 `just check`（CPU 测试与多卡集群 GPU 测试并发执行）。
- **消除空卡期与主线程瓶颈**：给实现/审计子 agent 分配独立 `worktree` 或只读分析目录，并要求其直接通过 `just gpu-run` / `just test-gpu` / `just batch-run` 使用集群 RTX 4090，产出结构化摘要与短结论。
- **训练框架上卡前必带三项快测不变量**（直接随 `just test-gpu` / `just check-changed` 在集群跑通）：(1) 发散/NaN 样本 reset 后梯度与状态历史逐比特清零；(2) warm-start 零初始化分支与原模型输出恒等；(3) 单步反传所有可训练分支梯度有限且非零。
- **结案**：`just board tasks nedo --label kind=review` 认领生成的复核任务，核对输出，执行 `just log-exp --exp-id NAME --metrics-json PATH --hypothesis "prediction" --decision DISCARD` 或满足正式晋级条件后选择 `KEEP`，最后用 `just board tasks complete REVIEW_ID "decision and evidence path" --as reviewer` 结案。

## 设计依据

- [Vercel Board](https://vercel.com/blog/introducing-vercel-board)（`@vercel/board` / `vb`）原生承担研究任务板、线程记录、认领租约与依赖关系，可跨工作树和机器协作。
- Lauren Tan 的 P Stack 提供[固定对照](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/hillclimb.md)、[验证共同前提](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-attack-the-premise/SKILL.md)和[固化验证工具](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-build-the-lever/SKILL.md)三种研究习惯。
