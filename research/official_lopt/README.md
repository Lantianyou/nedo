# Official NeDO 实验可信度

[2026-12-14 的同权重 A/A 验证](VALIDATION.md) 发现官方发布基线存在物理越限。
[确定性回放与分歧定位](DETERMINISM.md) 提供建模、固定帧、独立进程推理和官方训练前缀的检查。
[单次数值扰动测试](PERTURBATION.md) 按原始顶点编号追踪帧间误差和下一步的逐轮响应。

结论的范围由观测决定。这里把四个问题分开，每个问题都有可以推翻结论的证据。

| 要回答的问题 | 固定的条件 | 哪些结果会阻止下结论 |
| --- | --- | --- |
| 同一个已准备好的问题能否逐步重放 | 几何、接触、历史、权重、精度、原语顺序 | 初态变化、梯度不符、重复时逐步摘要分叉 |
| 两份给定权重在相同输入上谁收敛更好 | 同一批冻结帧、各自重建的冷启动求解器、默认迭代预算 | 任一帧缺失、初始量不匹配、残差无定义、重复波动、场景或尾部回退 |
| 真实部署能否稳定运行 | 官方完整场景、运行时、推理后端、原有记录与检查边界 | 任何一次执行失败、越限、丢对、翻转或峰值不稳定，基线同样受检 |
| 两次训练有没有看到相同数据 | 逐步样本内容、材料、边界条件、帧号、迭代号和槽位顺序 | 任一暴露指纹不同，或缺少逐步证据 |

从训练开始请使用[成对实验登记与验收](EXPERIMENT.md)，命令为 `python -m research.official_lopt.experiment`。已有固定检查点的正式评测入口是 `python -m research.official_lopt.study`。结果只针对指定检查点，不能据此声称架构、训练方法、速度或跨种子的普遍优势。任何路径都不会自动给出 KEEP。

## 先登记，再运行，最后从原始记录验收

从包含实现的已提交版本，在仓库根目录执行。以下命令用同一份发布权重独立运行两臂，作为 A/A 自检。每个研究使用全新的输出目录，先在实验记录中独立保存打印的摘要和代码提交号。

```bash
just check-main-sync
just verify-diff
STUDY=$(mktemp -d)/control
LOCK=$(.venv/bin/python -m research.official_lopt.study plan --out "$STUDY")
printf '%s\n' "$LOCK"
just batch-run "$STUDY/batch.json" --collect-dir "$STUDY/results"
.venv/bin/python -m research.official_lopt.study audit \
  --registration "$STUDY/registration.json" --lock "$LOCK" \
  --results "$STUDY/results" > "$STUDY/report.json"
```

断连或回收失败时，按[长任务恢复流程](../PLAYBOOKS.md#长任务与断连恢复)只读重建本地镜像。保留原登记和原始失败记录。

做 A/B 时，在登记命令上显式加 `--weights "$CLUSTER_WEIGHTS" --sha256 "$SHA256" --kind ema --step 10000`，或按事前约定选 `online`。路径须为各节点可见的绝对路径。摘要应来自选定的编号权重。先确定选择规则和重复次数，再看结果。当选了多个候选、步数或种子，保留所有登记和失败记录，用独立留出集再验证。当前场景已经被研究使用，不能作为未知分布的证明。

- 每轮 15 个配对任务，默认至少 3 轮。每个任务在同一块卡上用两个独立进程跑完整原生轨迹，轮换两臂顺序。除联合动力学场景 `kick` 外还要在同卡重建两套 FP32 求解器，禁用融合路径和 TF32，跑 8 个固定冷启动问题。原生轨迹、冻结帧和诊断路径的结果分开存放。
- 登记约束 Git 版本、实验源码、协议、指标、权重字节、步号、权重分支和任务全集。每个任务在加载前写入独占的 `attempt.json`，结束才封存逐文件摘要。验收重建预期任务与命令，校验调度事件、退出状态、运行环境和原始文件，逐行复算结果。成功退出只表示任务执行完毕。
- 在原登记对应的代码版本验收。采集失败可重新镜像原目录，不能用重跑的输出拼补。超时、缓存重用、混批、额外任务、缺记录、同名覆盖或更换版本都会拒收。保留无效批次，修好问题后重新登记。摘要可以发现无意混用或改写，无法抵御同时改写原始数据与全部凭据的行为，也无法发现未登记或未披露的其他批次。

### 计算规则

对每个冻结帧，在自由顶点上计算梯度二范数。取该场景官方默认 K 的终点范数除以初始范数。总分为全部 14 × 8 个比值取对数、平均后再指数化，越小越好。每帧权重相同，不裁剪、不删异常、不先对每个场景做算术平均。任一初始范数不大于 `1e-12` 或终点为零时保留观测，停止相对胜负判定。场景、布料、四面体和总计各自报告绝对梯度、最差值和能量上升次数。各 K 数据保留在原始记录中。

重复单位是一次执行。112 个相关帧不能当作 112 次独立试验。以下保守筛查规则采用仓库 5.23% 的噪声界限，同时将它作为重复波动的工程警戒线。它没有针对每一个物理量做统计标定，三轮通过也无法保证低概率故障不存在。

1. 缺失或校验错误返回 `invalid`，退出码 2，不计算幸存子集分数。
2. 完整证据中，任意一臂在任意检查点最大边比超过 50、坏边占比超过 5%、有可观测的碰撞对丢弃或四面体翻转，返回 `unsafe`。保留全部触发项。测量只覆盖官方检查点和最后一次查询的丢对计数。
3. 分母或比值不适用返回 `undefined`。同场景同一臂的原生最大边比、冷启动相对或绝对梯度几何均值，若重复间最大值超过最小值的 1.0523 倍，返回 `unstable`。A/A 合并两臂检查，最多得到 `control_only`。
4. A/B 按场景比较两臂跨重复的最坏原生峰值。冷启动则逐轮逐场景检查相对和绝对梯度几何均值、最差绝对梯度和能量上升帧数。任一增加返回 `regression`。能量上升次数相同不代表每帧都单调，仍需查看原始轨迹。
5. 最差候选总分除以最好基线总分，严格小于 0.9477 才能进入 `eligible_for_review`，否则为 `inconclusive`。仅 `control_only` 和 `eligible_for_review` 退出码为 0，其他完整但受阻的结论退出码为 1。人工复核仍要查看训练、失败记录和适用场景。

## 定位首次分歧

```bash
just gpu-run -- python -m research.official_lopt.reference --scene basketball --iterations 20 --repeats 3
```

固定冻结输入，先运行一次官方 `prepare`，再复制状态回放。参考路径复用官方 Warp 函数，对弹性、接触、缝合和四面体散射按原语编号串行累加。每次迭代与同一输入的并行梯度核对，相对二范数误差超过 `1e-5` 就失败。依次比较输入、梯度、更新、位置和历史摘要。只用于诊断，不进入生产分数或吞吐测量。它没有固定跨进程的几何构建、碰撞检测和整段长轨迹，不能用来证明原生路径逐位确定。

## 回放训练

默认 `--sampling split-v1` 用种子、绝对步号、槽位生成无放回随机顺序。额外重置消耗的随机数只影响官方样本池。要还原官方共享随机流需显式传 `--sampling official`。二者属于不同训练协议。恢复要求采样模式、代码、数据、模型、调度和配置一致，保留官方池状态、动作队列与随机数状态。完整检查点额外保存已准备的人体接触、布料接触对和梯度缓存，恢复时记录重算差异并用保存的现场重建指针。已验证的逐位一致性范围见[恢复对照](DETERMINISM.md#研究训练的断点恢复)。

每次选中一批时记录 `exposure_sha256`。指纹覆盖有序槽位、实际运动与衣物张量、材质、接触选项、帧号和迭代号。换样本后重新计算，模型自行演化的状态不属于输入指纹。用 `training_log "$LEFT" --pair "$RIGHT"` 对比两个完整同范围的 v2 日志，查看首次槽位、暴露和重置分歧以及不同步数。相同暴露也要另行核对训练配方。旧版 v1 日志只支持历史记账回放，无法补证逐步暴露或直接恢复为 v2。

在仓库根目录执行以下命令。环境变量 `TRAIN` 指向单个训练点目录，里面应有 `meta.json`、`attempts.jsonl`、`train.jsonl`、`summary.json` 和最后一个编号权重。

```bash
.venv/bin/python -m research.official_lopt.training_log "$TRAIN"
.venv/bin/python -m scripts.research.training_incidents "$TRAIN" > "$REPORT_DIR/incidents.json"
```

- 每个训练段使用新的输出目录。恢复训练时提供原来的 `--resume` 和相同的模型、课程、步数与调度配置。恢复点、来源摘要和起始重置数写入新段。新的计数只覆盖当前段，不能替中断前的记录背书。
- `training_incidents` 会先完整重放日志，再按服装和重置原因汇总，列出每个异常的步号、槽位、帧号、迭代位置和候选能量。输出文件写在独立报告目录中。异常次数没有除以各物体实际参与的次数，不能解读为每件服装的故障率。非有限梯度是整批观测，不能由被重置的槽位反推致因。
- `attempts.jsonl` 每次尝试一行。`selected` 与 `proposal_energy` 按位置对应。被官方接口过滤的提议记为 `null`。接口没有暴露能量、位置和尺度检查各自的失败原因，因此统一标为 `invalid_proposal`。
- `nonfinite_gradient` 表示该批梯度非有限，已产生提议的槽位全部重置。`bad_edges` 表示优化器已经接收该提议，帧末检查才触发重置。`horizon` 表示片段正常结束。每个窗口都核对四类重置之和与官方池计数。
- `accepted` 是整个窗口参与更新的样本数。`optimizer_steps` 统计实际调用次数。`loss_mean` 先对每次更新的接受样本求均值，再对更新求均值。`energy_per_selected_on_updates` 用这些更新中所有选中样本数作分母。两者都衡量提议后的能量，不表示能量下降量。
- `accepted_energy` 给出接受样本的分位数。`peak_proposal` 包含梯度失败批次的有效提议。上下文依次是槽位、衣物、更新前帧号、更新前迭代号、迭代预算。窗口新峰值附带历史更新在自由顶点各坐标上的 RMS 和模型输出的三轴尺度，固定点不参与 RMS。峰值观测只能定位异常，归因仍需对照实验。
- 元数据记录实际配置、随机种子、EMA 衰减、各优化器的参数名和源码摘要。`--curriculum official` 仍按命令行重设学习率和训练长度，比较配方时应核对配置与分组。发布权重与同配方重训对照是两个不同基线。

### 首次异常现场捕获与离线重放

`training_incidents` 只从日志定位异常，无法单独复算失败批次。在 `research.official_lopt.train` 上传入可选参数 `--capture-first-incident` 后，训练会在**首次**出现非 `horizon` 异常重置（`invalid_proposal`、`nonfinite_gradient` 或 `bad_edges`）时，在 `batch.iterate_and_backward` 返回后、且在 `pool.reset` / `optim.step` / `pool.accept_many` 修改状态之前，一次性保存现场快照到 `$TRAIN/first_incident/`（包含 `snapshot.pt` 和严格 JSON `manifest.json`）。正常步和捕获后的后续步不做模型深拷贝，不影响 500k 步长训；未发生异常时不写捕获目录并在 `summary.json` 中记录 `"first_incident_capture": null`。

在仓库根目录用集群 GPU 独立离线重放（参数可传训练目录 `$TRAIN` 或单独的 `first_incident` 目录；可选 `--execution live|dynamic`、`--strict-determinism`、`--allow-code-drift`、`--out "$REPORT_DIR/incident_replay.json"`）：

```bash
just gpu-run -- python -m research.official_lopt.incident "$TRAIN" --out "$REPORT_DIR/incident_replay.json"
```

- **核对内容**：校验 `snapshot.pt` SHA-256、官方锁定源码与配置摘要、步号、`selected`、复用 `Exposure` 复算的 `exposure_sha256`、网络权重与全部选定槽位的步前状态哈希（含 `body_contact`、`collision_snapshot` 接触对、`vertex_mass` 和活动梯度缓存）；若父目录存在 `meta.json` / `attempts.jsonl` / `summary.json`，同时核对所捕步确为日志中的首次异常。随后用与训练相同的 `_build_training_batch` 独立重算该单步，比较异常类别、逐槽重置原因、`finite_gradient` 及候选能量、提议位置、参数梯度与帧末边长统计的数值漂移。
- **退出码与状态**：输出带 `diagnostic_only=true` 的严格 JSON。`status` 为 `reproduced_exact`（逐位一致）或 `reproduced_with_drift`（同类同槽复现但存在浮点漂移，附完整漂移指标）时 `reproduced=true`、退出码 `0`；未能复现同类同槽异常或 `finite_gradient` 不一致时诚实标记 `status=not_reproduced`、`reproduced=false` 并列出 `mismatch_reasons`，退出码 `1`；缺失或篡改证据、输入/日志校验失败退出码 `2`。
- **支持范围与限制**：当前为**单步步前现场重算**（`single-step-pre-incident-v1`），支持 `train.py` 全部 8 种架构及三类异常（含同一步混合异常），无需原始数据集即可离线复算该步；但只捕获每个训练段的首次异常，不从第 0 步重新训练，不回放异常步之后的优化器/EMA 更新，也不能仅凭单步复现证明上游多步轨迹逐位一致。由于默认 Warp/CUDA 归约非逐位确定，跨次或跨 `--execution live`/`dynamic` 运行可能出现数值漂移或边界阈值附近 `not_reproduced`，结果均如实记录。

## 旧数据的单次诊断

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
- 旧版 `report.py` 只用于诊断存活场景的交集。`eval_official.py` 使用各自历史，`matched_eval.py eval` 使用捐赠模型历史，两者均不能代替正式验收。旧训练记录缺失的逐步证据不可从均值恢复。
