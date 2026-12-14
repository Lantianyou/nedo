# Official NeDO 实验的记录与验收

训练程序的退出码描述执行结果。判断训练是否需要复查，请读取 `training_status` 并独立回放。判断评测是否完整，请运行 `acceptance`。两个检查都不会自动给出 KEEP。

## 回放训练

在仓库根目录执行以下命令。环境变量 `TRAIN` 指向单个训练点目录，里面应有 `meta.json`、`attempts.jsonl`、`train.jsonl`、`summary.json` 和最后一个编号权重。

```bash
.venv/bin/python -m research.official_lopt.training_log "$TRAIN"
```

- 每个训练段使用新的输出目录。恢复训练时提供原来的 `--resume` 和相同的模型、课程、步数与调度配置。恢复点、来源摘要和起始重置数写入新段。新的计数只覆盖当前段，不能替中断前的记录背书。
- `attempts.jsonl` 每次尝试一行。`selected` 与 `proposal_energy` 按位置对应。被官方接口过滤的提议记为 `null`。接口没有暴露能量、位置和尺度检查各自的失败原因，因此统一标为 `invalid_proposal`。
- `nonfinite_gradient` 表示该批梯度非有限，已产生提议的槽位全部重置。`bad_edges` 表示优化器已经接收该提议，帧末检查才触发重置。`horizon` 表示片段正常结束。每个窗口都核对四类重置之和与官方池计数。
- `accepted` 是整个窗口参与更新的样本数。`optimizer_steps` 统计实际调用次数。`loss_mean` 先对每次更新的接受样本求均值，再对更新求均值。`energy_per_selected_on_updates` 用这些更新中所有选中样本数作分母。两者都衡量提议后的能量，不表示能量下降量。
- `accepted_energy` 给出接受样本的分位数。`peak_proposal` 包含梯度失败批次的有效提议。上下文依次是槽位、衣物、更新前帧号、更新前迭代号、迭代预算。窗口新峰值附带历史更新在自由顶点各坐标上的 RMS 和模型输出的三轴尺度，固定点不参与 RMS。峰值观测只能定位异常，归因仍需对照实验。
- 元数据记录实际配置、随机种子、EMA 衰减、各优化器的参数名和源码摘要。`--curriculum official` 仍按命令行重设学习率和训练长度，比较配方时应核对配置与分组。发布权重与同配方重训对照是两个不同基线。

## 验收评测

将官方发布权重的原生结果、候选原生结果、冷启动结果分别放在三个独立目录。原生结果来自 `native.py`，冷启动结果来自 `matched_eval.py cold`。同一场景只能有一份记录。所有候选记录须固定同一编号权重、步数和 `online` 或 `ema` 选择。

```bash
.venv/bin/python -m research.official_lopt.acceptance \
  --training "$TRAIN" --weights "$WEIGHTS" --weights-kind "$KIND" --step "$STEP" \
  --baseline-native "$RELEASE_NATIVE" --native "$CANDIDATE_NATIVE" --cold "$COLD"
```

- 原生路径要求双方各 15 场景。验收重读原始结果与逐检查点指标，复算峰值，校验官方源码、场景、后端、保存帧编号和权重身份。`kick` 只由原生联合动力学覆盖。坐标有限性在生成时检查，离线阶段不重建完整轨迹。所有峰值只覆盖实际检查点。
- 冷启动要求 14 场景各 8 个固定输入，逐帧核对初始能量、梯度与各 K 的终点指标。终点能量不增不能说明中间每一步都单调。输出保留每场景的绝对梯度、相对梯度、末端能量和最差梯度。缺失的物理量不会补零。
- 两个离线命令的退出码为 `2` 时证据无效或不完整，`1` 时需复查，`0` 时未触发该检查列出的复查项。训练镜像可能没有权重，独立回放会标注 `weights_verified=false`。联合验收会独立计算 `--weights` 的摘要并与日志核对。
- 复查项包括训练异常、仅有恢复段、边长超限、观测到四面体翻转、候选碰撞对丢弃，以及默认 K 的终点能量上升。基线也受检查。对照场景的物理峰值增加列在 `larger_maxima`。没有统一的穿透深度通过阈值，不能据此宣布物理安全或性能胜出。
- 旧版 `report.py` 只用于诊断存活场景的交集。`eval_official.py` 使用各自历史，`matched_eval.py eval` 使用捐赠模型历史，两者均不能代替上述验收。旧训练记录缺失的逐步证据不可从均值恢复。
