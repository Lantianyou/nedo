# Checkpoint 筛选与训练诊断

## 先试已有权重

在包含这组改动的已提交版本上执行。集群命令同步当前 SHA，应先完成 `just verify-diff <base>` 和 `just check`。每次使用新的运行名，传入带步数的固定权重。

```bash
just screen-cluster w8_probe_01 /data/shared/runs/unified/w8_preres4k_k6_15/weights_ema_002000.pt
# 仅在显式需要本机排查时使用（默认一律优先集群 `just screen-cluster` 或 `just gpu-run`）：
just screen ./weights_ema_002000.pt ./outputs/w8/screen.json --ref-cache ./refs
```

默认使用第一行（集群空闲 RTX 4090 评测卡），结果在 `/data/shared/runs/unified/screens/w8_probe_01/`；第二行仅作为本机显式回退。默认场景为 `extreme_stiff_1e8_coupled`，K 为 30。可分别通过集群命令的第 3、4 个位置参数或本机的 `--scene`、`--k` 指定其他场景和预算。筛选要求缓存里有匹配场景哈希和能量约定的已认证参考，缺失或损坏时会报错。命令成功表示生成了有效诊断，是否通过见 `screen.json` 的 `passed` 字段。独立筛选不写正式账本，也不启动全量评测。

## 接入训练

沿用原训练参数，把启动命令改为 `just train-screen <name> <lane> -- ...` 或 `just queue-screen <name> <target> -- ...`。以下为短跑接线示例。

```bash
just train-screen proc_probe_01 auto -- --families proc_cloth,rod --steps 600 --save-every 150 --log-every 25 --hessian-features diag3x3 --krylov-dim 4 --sa-amg-cotrain --sa-amg-nn-residual 0.55
```

- 默认每 250 步及结束时保存。指定 `--save-every` 时以实际保存为准。普通 `just train` 和 `just queue-add` 沿用原保存间隔，不启用自动筛选。
- rank 0 完成权重文件的原子替换后才发布 `auto_bench/*.ready`，优先选编号 EMA，无 EMA 则选编号原始权重。评测进程只读取共享目录里的通知，训练进程无需 SSH，也不等评测。
- 用 `--screen-scene` 对准实验要解决的物理问题，`--screen-k` 指定预算。默认场景针对极高刚度，不能代表所有任务。全套评测仍采用原有 K=15、30 两档，用其他 K 筛选属于额外的开发标准。
- 单项按原顺序运行 A、B。动态 Tier 1/2 场景中，自由点的逐帧路程非负。若已走路程超过整段参考路程的上限并留出 0.001 的位移比余量，本条轨迹可提前判失败。前缀路程偏小不会触发淘汰。任何首次失败都重建求解器并完整重跑该场景 A+B。两次都失败才淘汰该 checkpoint。两次结果不一致时记录 `disagreement` 并放行。GPU 重复执行可能产生不同轨迹，复核无法消除误判风险。
- 通过后由独立任务跑所属完整套件，Core 使用 `standard`，Extended 使用 `extended`。完整套件按原流程记录，`full.json` 汇总两档硬门禁。单项筛选与晋级均不构成 KEEP 判定，仍需完整对照和护栏检查。
- `--screen-patience` 默认为 0，淘汰 checkpoint 后训练继续。显式设为 N 时，连续 N 个 checkpoint 确认失败才写 `auto_bench/stop.json`。通过或评测错误会清零计数。rank 0 每 5 步检查一次，通过已有集合通信在所有 rank 同步结束。
- 训练目录下的 `bench_<六位步数>/` 保存 `screen.first.json`（如有初次否决）、`screen.json`、`decision.json` 及晋级后的 `bench_summary.json` 和 `full.json`。在 `decision.json` 查看从发布到最终筛选决定的 `feedback_s`、引擎 SHA 和权重哈希。
- 每次提交选择一台评测机，使用 scout 卡池并避开训练租约和延迟专卡。若该机缺卡、缺参考或进程失败，检查 `auto_bench/*.error.json`、`auto_bench.log`、`bench_*/screen.log` 和 `bench_*/full.json`。进程在训练结束并处理完通知后退出，长时间无通知则在 24 小时后退出。原进程退出后运行 `just retry-bench <name>` 从原 SHA 重试未完成的工作。

## 读训练信号

所有训练都会在 `train.jsonl` 中记录累计 `updates`、`skipped` 和分物理族的窗口统计。梯度与残差计数在日志边界汇总所有 rank。原有 loss 等字段仍是 rank 0 的值。

| 字段 | 含义 |
|---|---|
| `grad_effective_rate` | 该族梯度有限、加权前 L2 范数大于 1e-12、参与了有效更新的 rank 批次数除以该族总 rank 批次数。无法衡量族间梯度抵消或最终参数变化量 |
| `grad_invalid`、`grad_zero` | 缺失或非有限损失与非有限梯度计为 invalid。有限但范数不超过阈值计为 zero |
| `residual_eligible` | 至少一个自由点具有非零软模态支持的调用次数 |
| `residual_active_rate` | 学习残差使物理步数值发生改变的次数除以共训练调用次数。无调用时为空。输出为零时仍可能有梯度 |
| `residual_bypassed` | 无平面支持时跳过残差 PCG 的次数。物理基步和历史更新保留 |
| `backward_bypassed` | 该批所有样本、所有展开步的自由点均无残差支持，省去整族反传的 rank 批次数 |

当前 `--sa-amg-cotrain` 需要正的残差系数和 Krylov 维数，只接入 `proc_cloth`。实际路由见 `config.json` 的 `residual_families`。其他族可以正常贡献梯度。

全局没有有效梯度时跳过优化器和 EMA。默认连续 32 步没有更新，或最近完整 100 步内至少 90% 跳步时，所有 rank 提前退出，原因写入 `early_stop.json`。单个族或单个 rank 梯度为零不会单独触发。通过 `--max-inactive-steps` 和 `--max-skip-fraction` 调整，分别设 0 可关闭对应保护。
