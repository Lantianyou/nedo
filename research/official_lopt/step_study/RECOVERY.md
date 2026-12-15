# 极简学习优化器的冷启动和末步修正

这是兼容 `equiv_minimal` 已有权重的可选研究模型。主线的模型工厂、检查点校验和官方求解器保持原样。模型增加 11 个参数，5 个用于末步，6 个用于冷启动。推理用原始 K 次网络提议与 K 次物理梯度。训练小模块时使用程序化四面体的真实梯度，不用官方场景作标签。测试场景参与了边界选择，第四轮的结果属于开发数据。

## 如何接入

用原始加载器校验并加载一份 11,667 参数的主线 FP32 模型，在循环开始前包一层。权重固定在 [staged_weights.json](staged_weights.json)，包含供消融用的常数对照。每个求解问题都在重置历史之前记录是否缺少历史。必须在每步调用模型前明确选择当前阶段，索引从零开始。以下代码针对官方的逐步求解接口，假定已由同一网络创建 solver，且已设置约束与控制量。

```python
from research.official_lopt.step_study.boundary import BoundaryMinimal

net = BoundaryMinimal(base).eval()
# 使用 net 构造 solver，关闭整段迭代共用的 CUDA Graph。
cold = state.history is None
solver.prepare(state, control)
k = solver.config.iterations
while state.iteration < k:
    net.select_step(state.iteration, k, cold=cold)
    solver.accept(state, solver.iterate(state, control, compute_energy=False))
solver.finish(state)
```

建议在 `torch.inference_mode()` 下运行。单网格和同阶段、同预算的打包网格共享同一前向计算。每个 solver 使用各自的网络实例。阶段由 Python 设置，直接复用单次捕获的迭代图会把阶段固定住。目前仅验证了分步执行，不能用一次前向捕获代替完整部署。实际调用见 [boundary_eval.py](boundary_eval.py) 和 [staged_eval.py](staged_eval.py)。

## 机制

1. 主线首步无法从归一化梯度恢复绝对梯度大小。第二步已有两次梯度和上次实际位移，可以测量上一步引起的放大。以自由分量上的梯度范数比的对数和当前梯度与上次位移的余弦为输入，两个仿射输出经 sigmoid 决定混合权重和保留比例。在原提议与部分撤销上次位移之间插值，并按同一权重在原累计尺度与修正尺度的对数间插值。尺度下限为 −20。原求解器继续只写入投影后的真实位移。历史全零、上次位移为零或当前梯度为零时停用回退。
2. 回退仅在没有历史、K 为 3 到 15 的第二步生效。门偏置在第二轮按开发数据减 8。直接在每一步使用会混淆换帧和同一问题中的梯度增长。
3. K 至少为 10 时，末步以两次位移的夹角、当前梯度与提议的夹角、梯度和位移范数的对数变化为特征，学习统一的半步到整步倍率。末步保留网络产生的累计尺度。固定点从统计中排除。额外计算只涉及网格内约简和小矩阵运算，范数积用 FP64 避免 FP32 溢出。没有额外试探或按场景决定参数。
4. 各项均只依赖内积、范数和标量加权，保留 O(3) 等变性与正梯度缩放不变性。不同训练种子单独配对，报告配对对数比均值的指数。连续轨迹的 4 对重复先在种子内取几何均值。

## 复核

四轮的预测和停止条件见 [第一轮](HISTORY.md)、[第二轮](CONFIRM.md)、[第三轮](STAGED.md)、[第四轮](BOUNDARY.md)。[上一轮物理试探](README.md)单独计费，本轮没有启用。第三轮首次运行曾因名称碰撞混入旧试探，作业 `f1b95dacf9ad4b4d` 作废。修复后重新运行全部 45 个点。验收要求旧路径的两个试探倍率全程为 1。

复跑最后一轮时使用以下命令。集群需保留 [200k](weights.json)、[40k 频率 1/3](confirm_weights.json) 和 [40k 频率 1/8](sparse.json) 中列出的检查点。输出目录须为空。脚本依赖断言，不能启用 Python 的优化模式。

```bash
set -euo pipefail
S=research/official_lopt/step_study
OUT=$(mktemp -d "$HOME/.local/share/nedo/reviews/boundary-XXXXXXXX")
just check-main-sync
just verify-diff
just batch-run "$S/boundary.json" --snapshot --refill-on-completion --collect-dir "$OUT/raw"
.venv/bin/python "$S/boundary_readout.py" "$OUT"
```

下表的每一行对应一个独立快照。按原始 `--ref` 和 `--reconcile` 回收已有结果可免去训练与重测。训练头和优化算法的浮点归约可能有波动，因此直接复评时采用随代码保存的固定参数。第二和第三轮读取上层目录中第一轮的拟合记录校验来源。

| 阶段 | 清单 | 快照 | 运行编号前缀 |
| --- | --- | --- | --- |
| 逐种子拟合与冷评 | history.json | 5b63c66df6e183258449eb98c393f21ac9b00d0d | fc2498e579cfc040 |
| 共享头与收紧门控 | confirm.json | ec6974b092c883d17d3ca1825d144f963b07e7dd | ca3c766c08bdf926 |
| 分阶段消融，修复后 | staged.json | 94028937d5a49aaf51221dc6f5925a6554f8ee07 | 48d21695ce69831a |
| 预算修订及重复 | boundary.json | d52df766df38c8fad05756077db7c847fbbad8a9 | 3422851e9b8b3df8 |

[fit.py](fit.py) 用每份模型 512 个训练样本拟合，256 个留出样本只评估。共享头取 6 份末次参数的算术均值，再收紧门控。[terminal_fit.py](terminal_fit.py) 由 `just gpu-run --include-latency --timeout 360 -- research/official_lopt/step_study/terminal_fit.py` 调用，统一拟合末步头与常数头，训练和留出各 768 个样本。留出集上的梯度范数几何均值相对全步分别为 0.838 和 0.859。

冷评中的能量上升阈值为 1e−6 乘以 max(1, |E₀|)。所有倍率组使用同一批官方起点，修改材料会改变与初态匹配的程度，倍率不等于系统条件数。连续评测保持每条轨迹自己的状态，关闭 CUDA Graph，计时不作部署吞吐结论。对官方发布模型的正式比较仍应遵守 [官方实验协议](../README.md)。

## 开发结果与限制

最终 33 份检查点按配方各自统计。在 14 场的默认 K 冷评中，20 万步 1/3 组、4 万步 1/3 组、4 万步 1/8 组分别为原模型的 0.429、0.414、0.413 倍，所有训练种子的总体值均下降。比值是同种子每场 8 个起点的配对几何均值。20 万步组的质量比梁和刚度比梁分别为 0.084 与 0.451。去掉增益最大的 teapot-flat，13 场仍为 0.603。4 万步 1/8 组最坏绝对梯度从 37,893 增至 56,179，出现在 teapot-random。

在 6 个 20 万步种子上，每根梁各跑 4 对独立轨迹，每条 240 帧。连续刚度梁的比值为 0.788，按训练种子配对的 95% t 区间为 [0.746, 0.831]。24 对全部改善，但峰值从 4.39 增至 5.92。质量梁为 0.990 [0.806, 1.216]，6 个种子中 3 个改善。96 条轨迹没有翻转与坏边。

冻结后用 512 个全新程序化四面体、4 个共享起点的预算、6 份长训权重做额外检查。12,288 个配对终点的梯度范数几何均值比为 0.845，原模型重复为 1.001。出现 1 个新的能量回升样本，种子 722103、样本 343、K=5。作业前缀为 `ad94878a95b3314e`，快照为 `8250c2b94348824ac91ee22a926a74daaa659a16`。使用独立空输出目录复跑。

```bash
just batch-run "$S/fresh.json" --snapshot --refill-on-completion --collect-dir "$OUT/fresh/raw"
.venv/bin/python "$S/fresh_readout.py" "$OUT/fresh"
```

决策为 SCOUT。正式主线替换仍缺少原生图内阶段选择和完整的 15 场重复验收。现有证据支持短预算冷启动和刚度梁的平均残差下降，不能证明质量梁的连续稳定性改善，也不能据此断言墙钟时间下降。
