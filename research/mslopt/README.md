# NeDO-MS 第一轮实验

第二轮的梯度响应预测、CUDA Graph 和压缩实验见 [无线搜索推理实验](STARTUP.md)。第三轮专门研究 [从初始梯度能否决定第一步距离](FIRST_STEP.md)。

**研究候选，未晋级。** 当前优先复验 A9，使用 NeDO 1208 初始化，宽度 192，三尺度。若只关心简化布料模拟器前 8 步，也保留了 1205 版本。推理默认保留线搜索、步幅上限和可行域投影。生产求解器的默认模式不变。

## 模型及边界

- 在 96 通道主干上复制通道并分摊下游权重，扩至 192。粗层只使用网格连通性。两个新增残差分支的末层从零开始，原模型决定初始行为。A9 共 596,550 个参数，其中 148,224 个可训练。
- 冻结主干和方向读出。每帧前 5 个更新只让新增分支改变三个坐标方向的对数步长。之后恢复主干映射并保留已接受的实际位移、梯度与步长历史。A10 以两个细图邻域分支匹配参数量。
- 只用 24×24 单层布料训练。每个种子 500 次更新，批大小 16，AdamW 学习率从 1e-4 降至 5e-6。W=1 的残差目标用两次额外梯度探测近似 Hessian 向量积，只用于训练。接触切换或非保守力可能破坏近似。
- 原生推理使用 UnifiedSolver 的直接更新路径。无接触的单域布料、四面体跳过刚度 AMG 初始化和迭代 Hessian 请求，多域和接触情况回到完整物理求值。物理梯度仍是必要输入。评测单独重算初末能量与残差，测时只包含同步后的帧求解。
- 训练种子为 41、73、107。四面体仅对本轮适配训练为零样本。未跑锁定 Core 13、Extended 10、HOI 或生产接触验证。简化模拟器只更换初态时仍沿用同一组拓扑，不能据此推断任意几何泛化。

## 结果

表中是逐初态、逐训练种子配对后取中位数的相对梯度残差比。1 表示与基线相同，越小越好。K 是求解步数。新初态批次有 80 个布料样本和 64 个四面体样本，原生评测各 32 个初态。三次训练共享物理初态，不能把三次重复算作三倍独立场景。

| A9 1208 宽 192 | 基线 | K5 | K8 | K15 | K20 | K30 |
|---|---|---:|---:|---:|---:|---:|
| 简化布料 | 1208 | 0.819 | 0.880 | 0.931 | 0.916 | 0.931 |
| 简化四面体 | 1208 | 0.861 | 1.008 | 1.026 | 0.974 | 0.982 |
| 简化布料 | Tiny V3 | 0.931 | 1.101 | 0.934 | 0.842 | 0.674 |
| 简化四面体 | Tiny V3 | 0.838 | 0.819 | 0.393 | 0.246 | 0.184 |
| 简化布料 | A10 1208 | 1.000 | 1.000 | 0.999 | 0.997 | 1.000 |
| 简化四面体 | A10 1208 | 0.987 | 1.001 | 0.981 | 1.007 | 0.985 |
| 原生布料 | 1208 | 0.906 | 0.999 | 1.005 | 0.996 | 0.959 |
| 原生四面体 | 1208 | 0.983 | 0.999 | 0.984 | 1.017 | 1.001 |

简化布料 K8 相对 1208 的配对 bootstrap 95% 区间为 0.859–0.918，四面体为 0.959–1.029。每个拓扑与时间步组合只有两个独立批次，区间仅供描述。四面体 K15 的绝对残差 p95 从 0.418 升至 0.663。A10 基本打平 A9，暂无证据证明粗网格本身带来独立收益。

在前一批 144 个新初态上，A9 1205 宽 192 的布料 K8 相对 1205 为 0.879，相对 Tiny V3 为 0.982，相对宽 96 为 0.987。到 K30 对 1208 则为 1.159，四面体为 1.124。在第三批初态上，该模型布料 K8 对 Tiny V3 为 1.006。1205 与 1208 分别偏向早期和后期，尚无单个模型在两个环境、两类问题和全部步数上稳定领先。

从头训练的对照包含 4 档宽度（32、64、96、192）、4 种结构和 3 个种子，每次 2,000 步。修正异常样本重置后重新跑齐全部 48 点，早期试跑不计入。宽度增加没有稳定改善 K30，6,912 条评测轨迹有一次硬失败。仅训练前五步却一直开启粗层也出现失稳。失败轨迹从失败步起计为 1e6，单独列出硬失败与能量回升。

### 原生成本与风险

- 在 1208 复验中，A9 的 5,760 个 K30 迭代均调用梯度快速路径并执行线搜索，AMG 构造、V-cycle、PCG 和有限差分探测均为零。限幅计数表示进入限幅逻辑的次数。直接路径的耗时与原版接近。
- 比较 K5、8、15、20、30 中第一次残差不超过 1% 且能量未升的独立预算。布料 A9 为 57/96，原版为 19/32，纯数值为 25/32。四面体依次为 62/96、20/32、26/32。未达标的时间记为无穷。纯数值 K30 仍能取得显著更低的残差。
- 同时关闭搜索和全局限幅后，960 条预算记录中有 110 条末能量高于初始值。只将连续搜索限制到两次试探，四面体 K30 拒步从 260 增至 335。两种设置均不推荐作为默认值。
- 另一次同批复验用可选的 `--reuse-energy` 复用同帧上一步已接受的能量。仅用于无接触、无耦合、物理参数在帧内不变的直接推理，拒步和换帧后重新计算。K30 合计能量调用 18,229 → 12,941，布料和四面体的中位帧耗时分别为 140.3 → 116.0 ms、121.4 → 106.1 ms。这项节省同样适用于原版。跨 GPU 测时和并行归约存在波动，布料 1% 命中从 58/96 变为 57/96。复用默认关闭。
- 另取每族 5 个初态，连续推进 12 帧，每帧 20 步。A9 1208 默认模式的 360 帧没有爆炸、固定点漂移或末能量回升，5 个布料帧的残差仍高于帧初。启用复用后四面体达标数从 106/180 变为 105/180。各模型沿自己的轨迹推进，后续帧的输入状态不同。

结论保持 SCOUT。下一阶段优先在原生困难样本上训练步长与接受概率，并保留等参数细图对照。只有通过正式守护集、无退化和爆炸，且收益超过 5.23% 噪声门槛，才考虑晋级。

## 运行

在仓库根目录使用共享环境。模型包中的 `ckpts/SHA256SUMS` 可用 `(cd ckpts && sha256sum -c SHA256SUMS)` 核验。以下示例用种子 41，其余种子同样可用。

```python
import torch
from nedo.network.multiscale import MultiScaleOptimizer
from nedo.solver import UnifiedSolver

payload = torch.load("ckpts/ms1208_a9_w192_seed41.pt", map_location="cpu", weights_only=True)
cfg = payload["model_config"]
net = MultiScaleOptimizer(**{k: cfg[k] for k in ("width", "levels", "fusion", "depth", "initial_scale")})
net.load_state_dict(payload["state_dict"], strict=True)
solver = UnifiedSolver(None, direct_model=net.cuda().eval())
```

在授权 CUDA 运行环境上，可用下面的命令重放单模型或重训。原生迭代使用 `CoupledSystemOracle(..., prefer_direct=True)`。Tiny 参考网络只在简化模拟器对比。

```bash
export PYTHONPATH=src
INPUTS=/data/shared/assets/tiny_nedo_ref
(cd "$INPUTS" && sha256sum -c inputs.sha256)
.venv/bin/python research/mslopt/unified_eval.py --device cuda --inputs "$INPUTS" \
  --variant ms --checkpoint ckpts/ms1208_a9_w192_seed41.pt --width 192 --levels 3 \
  --fusion early_scale --seed 2280151 --count 32 --ks 5,8,15,20,30 --out /tmp/ms-native
.venv/bin/python research/mslopt/batched.py --device cuda --inputs "$INPUTS" \
  --variant a9 --width 192 --seed 41 --init 1208 --freeze-backbone --first-five \
  --residual-loss --steps 500 --lr 0.0001 --min-lr 0.000005 --batch 16 \
  --eval-offset 14000000 --out /tmp/ms-train
```

集群复验使用仓库调度器与 Board 父任务。确认组重训 1205 对照，研究时该对照复用了前一批权重。宽度扫描可把 `confirm` 改为 `scale`。

```bash
.venv/bin/python research/mslopt/manifests.py confirm --out /tmp/ms-plan
just batch-run /tmp/ms-plan/confirm1.json --plan
just check-main-sync && just verify-diff
just batch-run /tmp/ms-plan/confirm1.json --task "$BOARD_TASK" --collect-dir /tmp/ms-confirm
.venv/bin/python research/mslopt/paired.py /tmp/ms-confirm --refs /tmp/ms-confirm/refs \
  --split-init --draws 5000 --out /tmp/ms-confirm.json
```

随附实验包保存了原始行、运行参数和报告。解压后令 `R` 指向包内 `results` 目录，可无 GPU 重算最新结果。

```bash
.venv/bin/python research/mslopt/paired.py "$R/late" --refs "$R/late/refs" \
  --split-init --draws 5000 --out /tmp/ms-late.json
.venv/bin/python research/mslopt/native_report.py "$R/native8" "$R/npco8" \
  --baseline 1208_ls --out /tmp/ms-native8.json
.venv/bin/python research/mslopt/native_report.py "$R/elastic" --prefix reuse8_ \
  --baseline 1208_ls --out /tmp/ms-reuse8.json
.venv/bin/python research/mslopt/native_report.py "$R/elastic" --prefix roll8_ \
  --baseline 1208_ls --out /tmp/ms-roll8.json
```

原生补跑保留了调度记录。一次连接中断后按成功退出事件恢复了 15 个点，并单独重跑 NPCO。复用实验的 8 个目录创建失败点用原清单续跑，最终收齐 18 个成功事件。两组均按样本键、初态元数据和初始梯度核对配对。
