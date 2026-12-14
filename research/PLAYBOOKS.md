# NeDO 研究操作手册

每轮先写一句可以被推翻的预测，标明对照、改动、目标量、护栏和停止条件。把提交、等结果和判断分开。调度器负责设备，研究者负责解释结果。正式晋级沿用 [AGENTS.md](../AGENTS.md) 的标准。

## 认领一个问题（Vercel Board）

任务、认领、依赖、线程与历史全部直接使用官方 [Vercel Board](https://vercel.com/docs/board)（`@vercel/board` / `vb`），不再自建本地数据库。`just board` 是 `vb` 的薄封装，会自动读取 `~/.local/share/nedo/board.json`（或 `BOARD_URL` / `NEDO_BOARD_SCOPE`）中的团队与默认频道（`nedo`）。

```bash
just board whoami
just board tasks nedo
task_id=$(just board tasks create nedo "W8 membrane K8, vary only normal stiffness. Check displacement, gap and contact." --label kind=research --as solver-a)
just board tasks claim "$task_id" --as solver-a
```

- 列出待办与全部任务：`just board tasks nedo` / `just board tasks nedo --state all`。打开官方 Web Inspector：`just board inspect`。
- 依赖与去重：独立验证用 `just board tasks create nedo "Compare capture with eager" --needs "$task_id" --idempotency-key graph-parity`；多个依赖可重复传 `--needs`。
- 租约与结案：Vercel 托管 Board 单次认领租约上限 5 分钟，token 由 `vb` 自动保存在 `~/.config/board/claims/`，不会打印到终端。续租用 `just board tasks renew "$task_id" --as solver-a`，让出用 `release`，等待人工介入用 `block "$task_id" "reason"`，结案用 `complete "$task_id" "decision and evidence"`。
- 关联集群作业：提交 Sweep 或 Batch 时传 `--task "$task_id"`，执行器会在 `nedo` 频道幂等登记并持有对应的集群执行任务（`--kind running` 避免 5 分钟租约过期），并在父任务线程中回复派发与完成证据，同时创建带 `--needs` 依赖的 `kind=review` 复核任务。研究主线自身的长期任务也建议用 `--kind running` 登记，避免每 5 分钟手工 `renew`。集群的训练意图、运行目录和 GPU 租约仍独立保存在 NFS，禁止因 Board 认领到期而重发训练。

## 集群优先单卡执行（`just gpu-run`）与多卡并行测试

本机 `alan`（NVIDIA GB10）仅作桌面与控制端；**包括所有 subagent 在内，所有 GPU 测试、profiling、评测与原型验证默认直接上 23 卡 RTX 4090 集群并尽可能多卡并行**，不要先在 CPU 上试再切 GPU，也不要默认占用本机 GB10（仅在明确要求时传 `--local` 或 `NEDO_GPU_TARGET=local`）：

```bash
# 在 1 张自动加锁的空闲 RTX 4090 上运行任意脚本 / 模块 / 命令（自动快照未提交改动，不污染工作树）
just gpu-run scripts/bench_hoi.py probes
just gpu-run -c "import torch; print(torch.cuda.get_device_name(0))"

# 多卡 work-stealing 并行跑 GPU 单测或全量快测（默认最多借 8 张空闲 RTX 4090）
just test-gpu
just test-gpu --max-gpus 12 tests/test_kernels.py tests/test_npco.py
just test-fast
```

- **Dirty worktree 零摩擦**：`sync_sha.sh --snapshot` 使用临时 `GIT_INDEX_FILE` 将未提交改动打包为内容寻址的临时 commit 快照并同步到 `/data/shared/checkouts/<sha>`，不会修改 `HEAD`、暂存区或工作树；subagent 在独立 worktree 里无需反复临时提交即可直接上集群空卡。
- **优先借评测卡、不足再借空闲 DDP 卡**：优先调度 `gpu-131`/`gpu-133` 空闲评测卡，自动避开已加锁训练 lane 与排队中的 DDP 作业，遇并发抢卡自动换卡（无轮询 sleep）。

## 通用多卡批量实验（`just batch-run`）与共享资产

当实验不是 `UnifiedSolver` 单超参 Sweep（例如多架构/多种子训练、批量评测或自定义研究脚本）时，直接使用仓库内置的动态工作池调度器，不要手写全量占位脚本：

```bash
just batch-run research/demo/manifest.json --plan
just verify-diff
just batch-run research/demo/manifest.json --task "$task_id" --max-gpus 22 --collect-dir ~/.local/share/nedo/reviews/demo
```

- **动态工作窃取（work stealing）**：不必把点数凑成与空卡数相等。40 个点遇到 12 张空卡会立即起 12 个 worker，任一卡跑完立刻接下一个点；遇并发占卡（`busy`）自动归队重派；再次提交同一清单只派发没有尝试记录的点。已失败、超时或已开始但没有终态的点均保留。使用新的 `--replicate` 区分有意重复，`--force` 只允许全新批次。
- **防呆护栏（dirty 检查 / 断连恢复 / 卡死检测 / 验收分离）**：默认拒绝在 dirty 工作树上直接跑 `HEAD`（开发态传 `--snapshot` 打包脏工作树，或显式 `--allow-dirty-head`）；远端 worker 独立会话并忽略 `SIGHUP`，遇到 SSH 断连（`rc=255`）自动基于 `lease` 文件锁重连回收 `exit.json` 而不重复派发；可配 `--stall-timeout`（或在 manifest 中设 `stall_timeout`）提前终止无日志输出的卡死 GPU 内核；且调度层始终区分 `execution_status` 与科学验收（统一用 `nedo.benchmark.acceptance` 做五轴固定分母验收，禁止自写幸存者子集统计）。
- **Manifest 格式**：支持点数组，或带公共默认字段的对象（`name`、`script` 或 `module`、`common_args`、`out_flag`、`env`、`timeout`、`points`）。参数支持 `{out}`、`{name}`、`{slot}` 占位符；默认自动追加 `--out <nfs_point_dir>`（设 `"out_flag": null` 可关闭）。
- **自动同步与汇总**：默认调用 `sync_sha.sh`（同步并在 `gpu-130`/`gpu-131`/`gpu-133` 并行刷新 NFS 目录缓存，避免新 checkout 的跨节点负缓存 `ENOENT`）；结束后原子写入 `/data/shared/runs/unified/batch/<job>/summary.json` 与 `results.jsonl`，传 `--collect-dir` 自动流式拉回轻量日志与结果（跳过 `*.pt`）。
- **共享参考资产**：跨会话复用的只读权重、基线代码和固定评测清单统一放在 `/data/shared/assets/`（附 `inputs.sha256` 与索引 `README.md`，例如 `/data/shared/assets/tiny_nedo_ref/`），禁止跨会话依赖 `/tmp/`。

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
- **消除空卡期与主线程瓶颈**：规划或第一波编码期间即可先派发零代码改动的强基线占满集群；给实现/审计子 agent 分配独立 `worktree` 或只读分析目录，并要求其直接通过 `just gpu-run` / `just test-gpu` / `just batch-run` 使用集群 RTX 4090，产出结构化摘要与短结论，避免主 agent 单线吞吐全部日志。
- **训练框架上卡前必带三项快测不变量**（直接随 `just test-gpu` / `just check-changed` 在集群跑通）：(1) 发散/NaN 样本 reset 后梯度与状态历史逐比特清零；(2) warm-start 零初始化分支与原模型输出恒等；(3) 单步反传所有可训练分支梯度有限且非零。
- **外部简化模拟器切换门槛**：快速外部模拟器仅用于排错和架构初筛；一旦候选在简化器上连续两轮满足目标且零样本不退化，应尽早切回 `UnifiedSolver` 原生训练与评测闭环。

## 单变量筛查薄壳锁死

预测为薄壳法向刚度过大抑制弯曲。固定 W8、参考、场景、种子、K 和步长。先看位移比是否向 1 靠近，同时检查能量差、爆炸和穿透。当前代码的 `alpha_n=1` 关闭法向衰减，`.07` 对应原始默认值。降低法向刚度也会触及模量下限，曲线可能出现平台。

```bash
just sweep shell-w8 --param alpha_n=1,.3,.1,.07,.05,.03,.01,.001 --scenes membrane --K 8 --plan
just verify-diff
just sweep shell-w8 --param alpha_n=1,.3,.1,.07,.05,.03,.01,.001 --scenes membrane --K 8 --task "$task_id"
```

`--plan` 只检查本地参数。正式提交同步已提交 SHA，校验共享权重、认证参考和场景摘要，返回内容 ID 与 T3 运行 ID。默认权重为 `w8_preres4k_k6_15/weights_ema_002000.pt`。用 `--ckpt` 指定共享目录下固定编号的权重。每个参数值独占一个进程，进程内部按顺序执行场景、K 和完整 A/B 协议。以下选项可独立使用。

| 目的 | 选项和解释 |
|---|---|
| 更换机制 | 每次只选 `alpha_n`、`gamma_max`、`init_step`、`n_cg` 之一。原样对照用 `--param baseline`。只有 baseline 支持 `--backend fused`。Python 干预要求 eager，实际后端不符或未调用目标函数会报错 |
| 检查迁移 | `--scenes membrane,buckling,large_dt,4way --K 8,15,30` 或显式场景 ID。先检查每个场景的适用性和参考是否就绪。调用次数只能证明进入函数，仍须核对目标自由度上的数值变化 |
| 分配设备 | 默认 `--pool auto --max-gpus 8`，整组优先借空闲 DDP，余数给评测卡。训练敏感期用 `--pool eval`，专门计时可用 `--pool ddp`。上限不保证可用卡数。保留延迟卡，匹配到排队训练后停止往对应设备投新点，在跑的点可能推迟训练 |
| 控制开销 | `--timeout 300` 限单点秒数。`--stop-on-pass` 在某个参数的所有行通过后不再投新点，已启动的工作仍结束。部分覆盖不能做全量对比。手动软取消用 `just sweep-cancel JOB` |
| 复用与复测 | 同 SHA、权重内容、场景与参考、参数、K、后端、种子、重复编号复用结果。改名无效。用不同的 `--replicate` 明确复测意图，`--seed` 改变随机种子。相同任务的执行选项固定 |
| 交接 | 默认 T3 持久执行。`--review` 另请 T3 agent 只读分析，建议留在工作流结果中，研究负责人仍需结案。`--direct` 可在前台运行，不能同时要求自动复核 |

## 连续两次失败时验证共同前提

1. 两个残差权重都没有改善位移时，先查训练日志的 `residual_eligible`、`residual_active_rate` 与 `grad_effective_rate`。若活动自由点没有支持，测掩码和实际修正。若有修正但无有效梯度，查反传和族权重。一次只改变其中一项。
2. 两次能量下降而大步长旋转仍错时，单独看 `rotation_deg`。用相同 K 比较 `large_dt` 和 `4way`，检查刚性约束能量是否掩盖了软转动误差，再决定是否为旋转监督分配 DDP。
3. 如果门禁判断一致而原始量波动，做同配置独立复测并报告分歧。重复出现的诊断应写入通用命令和回归测试。不要为某个候选修改锁定评测。

## 训练和 checkpoint 交接

以下示例仅展示短跑接线。正式训练从已有对照保留完整参数。用 `--screen-scene`、`--screen-k` 对准待解决的问题。

```bash
just preflight --funnel -- --families proc_cloth --steps 100 --screen-scene spec_membrane_lock --screen-k 8
just verify-diff
just queue-screen cloth_probe_01 any-4gpu -- --families proc_cloth --steps 100 --screen-scene spec_membrane_lock --screen-k 8
```

- 直接启动用 `just train-screen NAME auto -- ...`。普通 `train` 和 `queue-add` 也会预检，但不自动筛选。CPU 复用 `GeneralistConfig`（支持 YAML `--config` 预设与 CLI 覆盖），可用 `just preflight --network-config PATH` 检查已保存的 JSON 网络配置。CPU 兼容性不保证 CUDA Graph、显存或实际梯度正常。确需 eager 才用 `NEDO_ALLOW_EAGER=1`。
- 训练按代码、配置、初始化权重内容、资源规格和 `NEDO_REPLICATE` 去重。输出名必须唯一。有意重复用新名字和明确的 `NEDO_REPLICATE`。提交中断时先核对 `just queue-list`、`just status`、共享运行目录及 `.training-intents`，保留状态不明的预约，避免重复训练。
- 每个 checkpoint 首次筛选失败后重建求解器完整重测，确认失败才拒绝。通过后异步评测所属套件。自动筛选默认只淘汰 checkpoint。指定 `--screen-patience` 才会按连续淘汰次数请求停训。见[训练信号及筛选细节](../docs/CHECKPOINT_SCREENING.md)。

## 恢复与结案

服务端已开启 Workflows 时，`just install-workflow` 可幂等安装或升级两个定义和独立驱动。定义在 `~/.t3/workflows/`，驱动在 `~/.local/share/nedo/runtime/`。集群工作进程仍来自实验提交的 SHA。工作流使用有限次自动重试，不靠 agent 睡眠轮询。

| 情况 | 操作 |
|---|---|
| 追查状态 | `t3 workflow list` 和 `t3 workflow show RUN_ID` 查看持久步骤。`just sweep-status JOB` 查看点数和最近错误。服务端证据存于 `~/.local/share/nedo/sweeps/JOB/` |
| 暂停或断线 | 资源解锁或故障排除后用 `t3 workflow resume RUN_ID`。已落盘的点不会重算。软取消后若工作流已暂停，也要恢复一次以收尾。外部作业释放卡且队列无人触发时用 `just queue-dispatch` |
| 训练已接收，T3 启动失败 | `just follow-training NAME` 重连。评测进程已退出且有错误时用 `just retry-bench NAME`，再恢复暂停的收集步骤。查 `auto_bench/outcome.json` 和 `bench_*/decision.json` 区分筛选拒绝与执行错误 |
| 计时 | 同一提交和 GPU 型号，固定输入，用不同重复编号和并行上限。执行 `just compare-sweeps CONTROL_JOB CANDIDATE_JOB ...`。该命令拒绝缓存、缺行和不同配置，比较逐点判定及数值偏差 |
| 结案 | `just board tasks nedo --label kind=review` 认领生成的复核任务，核对输出，执行 `just log-exp --exp-id NAME --metrics-json PATH --hypothesis "prediction" --decision DISCARD` 或满足正式晋级条件后选择 KEEP。用 `just board tasks complete REVIEW_ID "decision and evidence path" --as reviewer` 结案 |

`wall_s` 从登记计划算到结果汇总。`setup_s` 单列同步和预检。累计进程秒数包含加载与编译。分别报告首条结果、全批完成和 Vercel Board 线程（`just board read TASK_ID`）中从就绪到最终复核的时间。统计空卡时要区分没有就绪工作、等待依赖、就绪但没派发和执行失败。只把有匹配任务和可用设备的重叠时间视为可能挽回的排队时间。

## 设计依据

- [Vercel Board](https://vercel.com/blog/introducing-vercel-board)（`@vercel/board` / `vb`）原生承担研究任务板、线程记录、认领租约与依赖关系，可跨工作树和机器协作。
- [T3 Workflows](https://t3.codes/docs/workflows) 负责持久步骤和重试，共享存储记录实际执行证据。GPU 分配沿用 NeDO 的 NFS 租约和设备锁。
- Lauren Tan 的 P Stack 提供[固定对照](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/hillclimb.md)、[验证共同前提](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-attack-the-premise/SKILL.md)和[固化验证工具](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-build-the-lever/SKILL.md)三种研究习惯。
