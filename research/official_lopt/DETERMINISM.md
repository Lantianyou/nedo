# 官方 NeDO 的确定性回放

## 使用范围

这里回答三个独立的问题。

1. **同样的输入、后端和算术，重复执行能否得到相同结果？** 比较有序张量的字节哈希。质量、状态、帧号或物理量有一次分歧，都要保留第一次出现的位置。
2. **为了固定顺序而改写归约，数值是否仍可信？** 在完全相同的输入上核对未改动的计算，沿用相对二范数上限 `1e-5`。连续两次得到同一个错误值，也过不了这项检查。
3. **这条轨迹是否物理稳定？** 检查全部观测点和峰值。重复得到一条越限轨迹，说明问题可以复现，仍须判为越限。

所有新入口均为诊断，输出带 `diagnostic_only`。它们没有改变 [正式登记、比较与验收](README.md) 的输入、计分、门槛或历史记录。官方原生 [A/A 的失败](VALIDATION.md) 仍然有效。历史上的一次 72.2% 峰值缺少当次几何、每步梯度及内部状态，无法从最终坏边比例反推唯一原因。

## 如何复核

在仓库根目录执行。每个目录只用一次。路径指向集群共享存储。所有推理核对都使用发布版 `5f9e94f` 的 `basketball`、原始资产和在线权重。每次成对执行使用同一块 4090 上的两个新进程。若只需快速检查，可以把 60 改为 10。

```bash
just check-main-sync
just verify-diff
OUT=/data/shared/runs/unified/nedo-aa-$(date +%s)
just gpu-run -- python -m scripts.research.official_determinism --mode geometry --out "$OUT/geometry"
just gpu-run -- python -m scripts.research.official_determinism --mode prepared --out "$OUT/prepared"
just gpu-run --timeout 420 -- python -m scripts.research.official_cli_control --mode both --steps 60 --out "$OUT/graph"
just gpu-run --timeout 420 -- python -m scripts.research.official_training_replay --mode both --steps 128 --out "$OUT/train"
```

- `geometry` 使用 [PyTorch DebugMode](https://docs.pytorch.org/tutorials/recipes/debug_mode_tutorial.html) 重建三次几何，各跑默认和严格两组。每次绕过构造器的几何缓存，对已记录的张量同时散列形状、类型和原始字节。读取 `determinism.json` 的 `first_difference`。下标从零开始，只计有张量哈希的 PyTorch 算子。DebugMode 会同步张量，不能用于计时，也看不到 Warp 外部内核的内部运算。
- `prepared` 只做一次准备，复制同一个冻结状态，固定 FP32 和普通网络。用 Warp 并行确定性实现和独立的单线程参考各重放 3 次、每次 20 轮。文件中 `replay.traces.parallel` 表示开启确定性归约的并行内核。逐轮比较输入、梯度、更新、位置与历史。参考路径每轮还会在同一候选位置上重新计算并检查梯度误差。
- 推理对照用 `official_cli_control`。默认 `native` 启动未经插桩的官方 CLI。`torch`、`warp`、`both` 使用同一套诊断插桩、种子 317、cuBLAS 工作区和官方 `run_rollout`，分别打开对应机制。`--eager` 关闭 CUDA Graph 与跨帧批处理，仍要求 `FusedOptimizer`，单独成组。读取 `control.json` 的 `comparison` 和两份原始指标。检查所有保存帧、所有指标及能量分项，仅忽略墙钟字段 `seconds`。帧间隔 10，指标间隔 60，另含终点。`first_different_frames` 是首个已保存的不同帧，不能精确到两个观测点之间的哪一步。直接调用 `scripts.research.official_determinism` 的 rollout 模式（`torch`/`warp`/`both`）时，也支持显式传入 `--weights`、`--sha256`、`--kind`、`--step` 以校验并运行自训检查点及其对应推理后端（见[单次数值扰动测试](PERTURBATION.md)）。
- 训练对照用 `official_training_replay`，可选 `--mode native` 或 `both`。直接调用锁定版本的 `nedo.train.runner.train(config, ..., steps=N)`，由官方代码负责采样、学习率、课程、反向传播、优化器和重置。前缀长度只决定何时结束，保留 500k 日程、96 宽度和 1 层网络。每步记录槽位、样本指纹、质量、候选位置、接受集合、损失、参数梯度、更新前后权重及重置槽位。最后核对实际落盘的网络参数。临时检查点自动清理，保留两份逐步证据及 `comparison.json`。这个默认入口只覆盖官方训练前缀。研究训练器的重置和断点恢复使用下文的独立选项。

`both` 的重复失败会以非零状态退出。缺失记录、配置冲突和数值核对失败也会中止。对照组允许观测到分歧。即使退出码为零，也要分别查看 `reproduced` 和 `edge_limits_passed`，后者只检查既有边长限制。正式评估还需检查完整场景的接触、翻转和其他指标。

## 机制与限制

- 几何构造中的 CUDA `index_add_` 会把多个面片的贡献加到同一顶点。[PyTorch 的严格确定性算法](https://docs.pytorch.org/docs/2.14/generated/torch.use_deterministic_algorithms.html) 可以固定这一步。设置随机种子并不能规定浮点累加次序。
- 只对已审计的能量内核使用 [Warp 1.18 的 RUN_TO_RUN](https://nvidia.github.io/warp/v1.18/user_guide/execution_and_performance/deterministic_execution.html)。隔离模块保留原函数及编译算术选项。接触核每个逻辑线程只处理一对，至多四次梯度写入。弹性核最多七次，缝合与附着最多四次。图捕获时无法依赖溢出异常，容量必须从源码证明。外部捕获必须持有 `wp.capture_end()` 返回的对象，否则排序工作区可能在图回放前释放。图内按满容量排序，成本很高。
- 训练在官方批次上先运行原始核，再逐条轨迹调用官方 `trajectory_gradient`、`trajectory_total_energy`。每个逻辑线程至多产生 12 条梯度记录。每次检查能量向量和批次梯度张量的相对二范数。归约次序会改变末位，误差界只约束同输入的一次计算，不能保证长期沿着原版的一条特定轨迹演化。
- 以上验证使用集群 PyTorch 2.14.1+cu126、Warp 1.18.0 和 RTX 4090。变更 Warp 编译器、GPU、CUDA Graph、批处理或求解后端后须重新核对。尤其要检查条件图捕获和 `physical_values` 对同一数组不同能量行的直接写入与原子累加。编译失败时保留错误，不静默降级。

## 实测记录 · 2026-12-15

### 推理

同一个建模器，使用同一份已排序场景重建三次。默认模式得到三份不同的顶点质量。第一处差异是第 41 个有张量哈希的算子 `aten.index_add_.default`，输入一致、输出不同。严格模式下，三次运行的 81 个算子记录和顶点质量完全一致。固定帧回放的并行与串行两组各自重复一致，同输入梯度最大相对误差为 `5.73e-7`。

以下每行是同卡两个独立进程。60 步包含初态和 6 个后续保存帧，第 60 步记录物理量。未经插桩的官方 CLI 没有质量记录。

| 干预 | CUDA Graph | 顶点质量 | 首次保存位置不同 | 除耗时外的指标 |
| --- | --- | --- | --- | --- |
| 原始 CLI | 开 | 未记录 | 第 10 步 | 不同 |
| 仅 PyTorch | 开 | 一致 | 第 10 步 | 不同 |
| 仅 Warp | 开 | 不同 | 第 10 步 | 不同 |
| PyTorch 和 Warp | 开 | 一致 | 未观察到 | 一致 |
| PyTorch 和 Warp | 关 | 一致 | 未观察到 | 一致 |

另在同一卡上切换图模式，两边各跑两个独立进程。初态、人体轨迹、质量、权重和网络后端相同。开图和关图各自稳定，跨模式第 10 步位置不同。开关也会改变批处理、驻留状态和接触更新的执行路径，不能把这组对照解释成某一个 CUDA 指令的因果效应。

较长的独立探针在两张 4090 上**关闭图**运行至第 5,280 步。两次的 529 帧布料位置、人体轨迹和 88 个检查点的物理指标一致。保存位置拼接后的 SHA-256 为 `5b28da614b980d478750636f099503936da5225b5955591aee10286a210b5bd7`。最大边比 3.57282，坏边峰值 0%，人体穿透深度峰值 14.69 mm。该探针先于最终 CLI 完成，通过覆盖计划加载器的步数和图开关启动。它没有覆盖 12,260 步全程，也不能证明原生图模式在第 5,100 步附近安全。用最终 CLI 做同卡无图复测时，可指定 `--mode both --eager --steps 5280` 并给两次执行预留足够时间。

### 训练

在官方训练入口上各做一对 1,280 步短跑。两组均使用同一组工作区设置和观测代码。

- 默认归约的两次训练在全部 1,280 步的槽位、样本指纹、接受集合和重置记录相同。第 1 步就观察到质量、损失、梯度和更新后权重分歧，最终权重不同。
- 严格模式加 Warp 确定性归约的两次训练，所有已记录字段逐步一致，502 次重置对齐，实际落盘的最终网络权重哈希相同。每次执行 3,840 次同输入核对，最大相对误差分别为 `3.23e-7` 和 `3.31e-7`。
- 早期诊断版本遗漏官方训练模块的 `fuse_fp=False`。第 142 步提案梯度的最大残差出现在批次下标 2 的 `shorts`、第 0 帧。同一份输入上，允许融合的相对误差为 `5.79e-5`，继承官方算术选项后为 `1.50e-7`，修正值对串行参考为 `3.45e-7`。保留了原来的 `1e-5` 门槛。这个问题来自诊断实现，不能用来解释早期原版推理的坏边峰值。

原始配对证据存于集群 `/data/shared/runs/unified/determinism-5ab6d3d8/`。推理和固定帧使用 `v4`（快照 `86c8c29d4a`），训练用修正后的 `v5`（快照 `3d83e8e067`）。`v4/train-both` 是触发算术核对失败的旧版，未计作有效训练。跨卡无图长跑和乘加融合定位是单独的诊断探针。


## 研究训练的断点恢复

2026-12-15 对研究训练器的官方架构、V4、V5 做了同卡跨进程对照。使用固定的研究配方、种子 317、`split-v1` 采样、严格 PyTorch 和已校验的 Warp 归约。这里的 `--steps` 决定研究配方的总长度，与默认官方训练前缀的停止语义不同。

```bash
just check-main-sync
just verify-diff
OUT=/data/shared/runs/unified/resume-v5-$(date +%s)
just gpu-run --timeout 840 --env OMP_NUM_THREADS=2 -- python -m scripts.research.official_training_replay \
  --research-arch equiv_v5 --steps 64 --resume-after 40 --compare-body-requery --out "$OUT"
```

- 前两个进程都从头训练，在同样的步号保存检查点。第三个进程读取第一个进程的完整断点。可选的第四个进程复用同一断点，仅把保存的人体接触换成恢复时重新查询的值。额外对照只用于定位。严格回放本身有任一记录不同都会非零退出。
- 每步比较槽位、暴露、权重、质量、候选位置、接受集合、损失、梯度、更新后的权重与重置，另外核对最终 EMA 和采样器状态。重置数必须与断点前的逐步记录一致。保留各进程的 JSON 和断点摘要，临时大文件在正常运行后清理。
- 三种网络从头独立执行 64 步都完全一致。第 40 步已有 9 次重置。旧路径恢复后的首个差异都在第 41 步损失，最终权重不同。12 个槽位都观察到重新查询的人体接触面编号变化。按保存的接触状态恢复后，3 组各 24 步的逐步记录、最终权重、EMA 和采样器状态均相同。只换回重算的人体接触，3 组再次从第 41 步分叉，整个 24 步后缀的记录与各自旧路径故障一致。
- 原因可定位到官方 `EpisodePool.checkpoint` 省略了已准备的接触，恢复调用逐件查询，正常训练走批量查询。这两条路径得到的接触数据不等价。实验未分离内核编译选项、几何查询与并列最近面各自的贡献。该结果不能解释历史篮球评测峰值。
- 研究训练器只在完整 `checkpoint.pt` 中补存这些状态，编号权重不含训练池。恢复后按新张量重建 Warp 描述符，不保存原指针。原版没有这些数据的续训记录无法追补逐位一致证据。未对默认非确定性训练、任意步数、跨设备或完整优化器内部状态逐位一致作保证。
