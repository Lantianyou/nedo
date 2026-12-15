# 单次浮点扰动的响应测试

这项诊断回答一个问题。给同一条确定性轨迹的一个数值字段施加一次很小的扰动，在哪一轮、哪些顶点开始出现差异，差距后来有多大？正式验收仍使用[完整场景协议](README.md)。

## 复跑

在工作树根目录运行。每个输出目录只能用一次。默认在第 2 步结束后改变速度，运行到第 60 步。一个命令中的各组使用同一张集群卡和同一进程，每组重新运行官方入口，重置模型种子 317。

```bash
just check-main-sync
just verify-diff
OUT=/data/shared/runs/unified/perturb-$(date +%s)
just gpu-run --timeout 420 --env OMP_NUM_THREADS=2 -- python -m scripts.research.official_perturbation --out "$OUT/global"
just gpu-run --timeout 420 --env OMP_NUM_THREADS=2 -- python -m scripts.research.official_perturbation --vertex 19484 --field positions --inject-step 2 --steps 60 --ulps 1 4 16 --out "$OUT/local"
```

对自训检查点（如官方架构重训、V4、V5）运行同样的 `basketball` 诊断时，必须同时显式传入绝对路径、64 位小写十六进制 SHA-256、权重分支（`online` 或 `ema`）和训练步号。

```bash
just gpu-run --timeout 420 --env OMP_NUM_THREADS=2 -- \
  python -m scripts.research.official_perturbation \
  --out "$OUT/candidate" \
  --weights /absolute/path/to/weights_500000.pt \
  --sha256 "$SHA256" \
  --kind ema \
  --step 500000 \
  --steps 10
```

省略这四个参数时加载发布版 `5f9e94f` 的 `basketball`、原始资产和在线权重。使用[确定性回放](DETERMINISM.md)的 PyTorch 严格模式、Warp 确定性归约和对应架构的推理后端，关闭 CUDA Graph。前缀长度、注入时点、字段、顶点、步幅、方向种子和已核验的实际检查点身份均写入 `inputs.json` 与 `report.json`。

### 检查点校验与推理后端

- `--weights`、`--sha256`、`--kind`、`--step` 要么全部省略（默认发布权重），要么同时提供。单次读入原始字节后立即校验 SHA-256，并用同一份字节反序列化，运行结束前复核磁盘文件及 `models.py` 未被改写。
- 非发布检查点必须具备正整数 `step`、与 `--kind` 对应的非空有限权重张量（`online` -> `network`，`ema` -> `ema_state_dict`），以及内置 `provenance`。其中 `provenance.source_sha256` 须匹配锁定的官方 `5f9e94f` 源码摘要，`provenance.model_source_sha256` 对官方架构须为 `null`，对 V4/V5 等自定义架构须严格匹配当前 `research/official_lopt/models.py` 的 SHA-256。缺少 `provenance` 的旧版 v1 检查点（或与同目录 `meta.json` / `metadata.json` 冲突的检查点）会在创建输出目录前直接拒绝。
- 官方架构 `width=96, depth=1` 走官方 `FusedOptimizer`（其他官方宽高走 `LearnedOptimizer`）。V4/V5 等自定义架构通过 `build_model` 走各自的 eager `EquivOptV4` / `EquivOptV5` 后端，不启用 `FusedEquivV4` 或 `torch.compile`，并拒绝 `width=96, depth=1` 的非官方歧义配置。求解器初始化后逐张量核对加载参数与选定分支完全一致。
- 报告延续原有 `report.json` 结构（`inputs`、`zero_reproduced`、`trials`），在 `inputs` 中记录实际身份（`weights`、`weights_path`、`weights_kind`、`step`、`arch`、`backend`、`release_checkpoint`、`native_unmodified_path=false`、`model`）及每个 trial 的 `rollout.runtime.model` 和 `rollout.runtime.backend`。该诊断运行在 `cuda_graph=false` 的确定性插桩路径上，不能据此宣称原生 CUDA Graph 路径逐位确定或物理安全，也不替代正式 `study.py` 验收。

- `baseline` 完全不写回。随后 `zero` 经过扰动代码并写回 0 ULP，验证每一步和注入后第一步全部迭代的记录一致，也核对官方保存帧和除耗时外的物理量。各组注入前的状态摘要覆盖位置、速度、上次速度、网络历史、碰撞快照、固定点和网格排列。
- `division` 只在全网格速度测试中运行。仅在注入步骤将速度改成位移除以 FP32 时间步张量，用于重放已定位的图内除法差异。下一步恢复原始算术。它与持续开启 CUDA Graph 的实验不同。
- `ulp-N` 在 FP32 可表示数上沿指定方向走 N 次相邻值，默认 N 为 1、4、16。每个自由顶点的每个坐标独立选正向或负向，按原始顶点编号生成。同一方向种子的各幅度共用符号。用 `--direction-seed` 改变符号而保持网络种子不变。ULP 对应的绝对量随输入变化，接近零时可能被后续运算舍去。
- `--vertex` 只改变一个原始网格顶点的三个分量，编号从 0 开始。固定点不可选。`--field positions` 只改变位置，保留原速度和历史。默认 `--field velocity` 只改变速度。两者均在官方帧末更新完成后注入一次。

## 排查顺序

1. 只读取已生成 `report.json` 的完整实验。缺步、输入或执行路径不符、零扰动漂移、非有限值或实际未改变目标字段会中止。每组保留 `injection.json`、逐行写入的 `trace.jsonl` 和官方输出的指标。若中途报错，检查 `failure.json` 以及最后一行有效记录。连接中断时先检查远端目录。
2. 先看实际注入量和 `state_before`。再看注入后第一步的 `iteration=1`，按 `inertial`、`candidate`、`gradient`、`update`、`positions` 排查。这里的更新是经过约束与截断、进入历史的实际位移。`log_scale` 是全局量。后续 19 轮记录梯度、更新、位置和全局尺度。
3. `iteration=0` 表示帧末。每步记录速度、位置、最大边比、最坏边的两个顶点和边比大于 4 的比例。检查 `peak_step` 与 `peak_vertex`，可按原始顶点编号缩小范围复跑。最大响应点和扰动源可能不同。边长越限沿用现有 `passes_edges`，逐步记录能发现两个官方观测点之间的异常。
4. `trace.jsonl` 使用原始物理单位，摘要中的距离为毫米。差值在 FP64 中求范数。`max_norm` 为对应顶点的最大欧氏距离，`rms` 为对全部顶点（含未变化顶点）取距离平方均值再开方。`final_rms_gain` 为终点位置 RMS 差除以注入位置 RMS 差，速度注入时分母为实测速度 RMS 差乘以时间步长。零输入时该比值未定义。极小分母会导致较大的比值，需同时报告绝对偏差。

`first_position_step` 和 `peak_mm` 从注入后的下一步开始统计。边比和坏边峰值覆盖全部帧末。短程分叉、边长越限和历史故障归因需要分开判断。这项测试没有给模型设置新的通过阈值。

## 2026-12-15 的回归样本

实测环境为集群 RTX 4090、PyTorch 2.14.1+cu126 和 Warp 1.18.0。第 2 步注入，跟踪到第 60 步。以下单点编号来自全网格测试，刻意选取有诊断价值的点，不能估计整张网格的敏感顶点比例。

| 单次干预 | 下一步预测位置变化的分量数 | 下一步第 1 轮位置变化的顶点数 | 第 60 步最大位置差 |
| --- | ---: | ---: | ---: |
| 零扰动 | 0 | 0 | 0 mm |
| 速度改用张量除法 | 17 | 38 | 8.042 mm |
| 顶点 19484 的速度各分量 1 ULP | 0 | 0 | 0 mm |
| 顶点 10646 的速度各分量 1 ULP | 1 | 131 | 8.612 mm |
| 顶点 19484 的位置各分量 1 ULP | 3 | 19 | 6.788 mm |

用默认方向种子 317 运行全网格 `ulp-1`，在第 3 步第 1 轮查看 `candidate.max_vertex`，得到 10646。用 `--vertex 10646 --ulps 1` 重跑。第 3 步首轮预测位置的最大偏差为 2.98e-8 米，前三轮结束时位置不同的顶点数依次为 131、486、3228。第 60 步最大响应在顶点 13938。作为对照，19484 是除法样本中速度差最大的顶点之一，单独扰动它的速度后，第 3 步首轮预测与基线相同。

三组全网格速度方向种子 317、318、319 各跑 1、4、16 ULP。九次扰动的最大位置偏差峰值范围为 6.62 至 15.91 毫米。最大值出现在种子 319、16 ULP、第 49 步的顶点 12340，第 60 步已回落到 12.37 毫米。三个方向的结果没有一致的幅度排序。

本次七份完整报告共 38 条轨迹，含重复基线和零扰动。零扰动均逐位通过，全部逐步坏边率为零。这些观测没有覆盖历史事件所在的第 5100 步附近。

集群证据目录为 `/data/shared/runs/unified/perturbation-5ab6d3d8/`。快照 `45f5bbedfe` 的完整实验为 `v2-317`、`v2-318`、`v2-319`、`v2-local-10646`、`v2-local-4206`、`v2-velocity-local` 和 `v2-position-local`，最后两组的顶点编号均为 19484。早期没有最终报告的目录未进入结果。

## 自训检查点扩展实测 · 2026-12-15

三组旧的 500k 权重缺少来源记录。两份自定义权重还使用了不同版本的模型代码。入口在创建输出目录前拒绝了这三份检查点。

在集群上另用短训的官方架构（32 步）、V4 和 V5（各 4 步）检查点做 10 步篮球诊断。每组的在线和 EMA 两种分支都通过零对照，两种分支的注入前状态不同。实际推理后端依次是 `FusedOptimizer`、`EquivOptV4` 和 `EquivOptV5`。更早的 4 步官方架构 EMA 检查点在 `division` 中没有改变任何速度分量，此次诊断被拒绝，不能把无效注入计为鲁棒。

对应集群目录为 `/data/shared/runs/unified/p03-smoke-{official,v4,v5}-20261215/`。这些短程诊断无法证明完整轨迹稳定。
