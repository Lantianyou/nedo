# NeDO 研究操作手册

每轮先写一句可以被推翻的预测，标明对照、改动、目标量、护栏和停止条件。把提交、等结果和判断分开。调度器负责设备，研究者负责解释结果。正式晋级沿用 [PROGRAM.md](PROGRAM.md) 的标准。

## 认领一个问题

在同一台 T3 服务端上，所有 worktree 共用 `~/.local/share/nedo/board.sqlite`。在服务端运行以下命令。打开新的 worktree 时应选择包含当前工具的基线。历史 SHA 里的旧提交器不会自动升级。

```bash
just board list
just board add shell-w8-k8 "W8 membrane K8, vary only normal stiffness. Check displacement, gap and contact."
token=$(just board claim solver-a shell-w8-k8 | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
```

- 相同 ID 和说明可重复登记。发现同一个 CUDA Graph 捕获错误时，复用一张任务卡和一个最小复现。独立验证可用 `just board add graph-parity "Compare capture with eager on frozen input" --needs graph-repro`，前提是已登记 `graph-repro`。多个依赖可重复传 `--needs`。如果验证依赖研究结论，把依赖指向对应的 `review-…`。
- 认领默认有效 300 秒。可用 `--seconds` 指定 1 至 3600 秒，`just board renew "$token"` 从当前时间起延长至 300 秒。主动让出用 `release`，缺前提用 `block "$token" "reason"`，补齐后 `reopen ID`。令牌过期即失去结案权。令牌只在本地使用，不贴进讨论、日志或提交。
- Sweep 的 `--claim "$token"` 将认领交给执行器，提交成功后无需续租。训练会按运行名登记独立任务，原假设卡可关联返回的运行名和结果。任务板只在同一服务端用户下共享。集群的训练意图、运行目录和 GPU 租约独立保存，禁止因认领到期而重发训练。

## 单变量筛查薄壳锁死

预测为薄壳法向刚度过大抑制弯曲。固定 W8、参考、场景、种子、K 和步长。先看位移比是否向 1 靠近，同时检查能量差、爆炸和穿透。当前代码的 `alpha_n=1` 关闭法向衰减，`.07` 对应原始默认值。降低法向刚度也会触及模量下限，曲线可能出现平台。

```bash
just sweep shell-w8 --param alpha_n=1,.3,.1,.07,.05,.03,.01,.001 --scenes membrane --K 8 --plan
just verify-diff
just sweep shell-w8 --param alpha_n=1,.3,.1,.07,.05,.03,.01,.001 --scenes membrane --K 8 --claim "$token"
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

- 直接启动用 `just train-screen NAME auto -- ...`。普通 `train` 和 `queue-add` 也会预检，但不自动筛选。CPU 复用训练解析器和模型配置，可用 `just preflight --config PATH` 检查已保存的网络。CPU 兼容性不保证 CUDA Graph、显存或实际梯度正常。确需 eager 才用 `NEDO_ALLOW_EAGER=1`。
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
| 结案 | `just board list` 认领生成的 `review-JOB`，核对输出，执行 `just log-exp --exp-id NAME --metrics-json PATH --hypothesis "prediction" --decision DISCARD` 或满足正式晋级条件后选择 KEEP。更新假设记录，用 `just board complete "$review_token" "decision and evidence path"` 结案 |

`wall_s` 从登记计划算到结果汇总。新版 `setup_s` 单列同步和预检。累计进程秒数包含加载与编译。分别报告首条结果、全批完成和 `just board history ID` 中从就绪到最终复核的时间。统计空卡时要区分没有就绪工作、等待依赖、就绪但没派发和执行失败。只把有匹配任务和可用设备的重叠时间视为可能挽回的排队时间。

## 设计依据

- [Vercel Board](https://vercel.com/blog/introducing-vercel-board) 的依赖、认领和租约机制在本机 SQLite 上实现。单台服务端可以跨 worktree 协作，无需外部账号。
- [T3 Workflows](https://t3.codes/docs/workflows) 负责持久步骤和重试，共享存储记录实际执行证据。GPU 分配沿用 NeDO 的 NFS 租约和设备锁。
- Lauren Tan 的 P Stack 提供[固定对照](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/hillclimb.md)、[验证共同前提](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-attack-the-premise/SKILL.md)和[固化验证工具](https://github.com/cursor/plugins/blob/main/pstack/skills/principle-build-the-lever/SKILL.md)三种研究习惯。
