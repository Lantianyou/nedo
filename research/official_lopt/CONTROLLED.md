# 固定输入训练

要测量同一组问题上的单步学习效果，请用[登记入口](EXPERIMENT.md)和[受控样例](controlled_pilot.json)。两臂分别初始化、计算梯度、更新模型和 EMA。某一臂拒绝提议或触发重置时，两臂的下一批问题仍来自同一份记录。要研究模型自身误差的累积，请另做闭环实验。

## 为什么要保存物理输入

闭环训练用 `split-v1` 固定每步选中的槽位。不同模型触发重置的时机可以改变槽位内容和后续取样。在[一次 10,000 步对照](VALIDATION.md)中，槽位顺序完全一致，8,837 步的实际输入不同。

仅固定运动序列、位置和网络历史也不够。[断点恢复实验](DETERMINISM.md)发现，重建模型时顶点质量可能有末位差异，逐件重查人体接触还会得到不同的最近面。因此 `controlled-fixed-stream-v2` 同时保存以下输入。

- 每个片段的网格、运动序列、材料、时间步长、固定点、接触开关和迭代预算。
- 每帧的位置、速度、上次速度、惯性目标、顶点质量、人体接触、布料接触对和参考位置。
- 每次尝试的候选位置、历史梯度、历史位移、尺度、槽位顺序及接触刚度。

同一帧的多个迭代共用一份帧记录。录制和训练之间以文件及分层张量摘要校验内容。训练器在建立求解器前恢复质量，直接载入保存的接触，清空梯度缓存。在计算每个批次前复核当前帧和历史的摘要。新入口拒绝缺少物理输入的旧版流。

## 两种来源

登记入口选择 `donor`，使用锁定的官方发布权重生成历史。现场包含模型已做过若干次迭代的状态。这种分布由发布权重决定，无法代表候选模型长期运行时的分布。单独诊断还可选 `cold`，每次使用新的零历史问题。

登记入口只接受短程 `pilot`，每个种子最多 512 步。这个上限控制镜像、重算和缓存成本。每步存储量随几何规模和接触数变化。固定输入仍允许后续浮点运算产生差异，逐位回放请用[确定性诊断](DETERMINISM.md)。

## 单独排查

下列命令在集群生成流、用两种架构分别训练，再在共享路径上验证原始字节和每步记录。正式的成对实验使用登记入口，以自动固定配方、回收文件并追加扰动测试。

```bash
just check-main-sync
just verify-diff
EXP=/data/shared/runs/unified/controlled-$(date +%s)
MODULE=research.official_lopt.controlled
just gpu-run --timeout 300 -- python -m "$MODULE" record \
  --out "$EXP/stream" --steps 16 --source donor --seed 317
for ARCH in equiv_v4 equiv_v5
do
  just gpu-run --timeout 420 -- python -m "$MODULE" train \
    --stream "$EXP/stream" --arch "$ARCH" --width 32 --depth 1 \
    --out "$EXP/$ARCH" --log-every 4 --save-every 16
done
just gpu-run --timeout 180 -- python -m "$MODULE" audit \
  "$EXP/equiv_v4" "$EXP/equiv_v5" --stream-manifest "$EXP/stream" --verify-stream-bytes
```

已取回完整目录时可用本地 `.venv/bin/python` 运行同一条 `audit` 命令。若要在 Python 中复核，可调用 `controlled_stream.audit_runs`。检查 `all_same_exposure`、`all_weights_changed`、`all_weights_verified`、`stream_manifest_verified` 和各组 `review_reasons`。结果保留首次差异及计数。退出码 0 表示所请求的检查通过，1 表示需要复查，2 表示证据无效。单独运行未提供流文件时无法验证原流，登记入口要求流文件和编号权重均在场。
