# NeDO-HOI Structured Problem Set Registry

> **Spec Version**: `v1.0.0` (Initial Baseline Draft)
> **Governing Specification**: [NEDO_HOI_SPEC.md](../docs/NEDO_HOI_SPEC.md)
> **Workflow & Cluster Operations**: [PLAYBOOKS.md](PLAYBOOKS.md) | [EXPERIMENTS.jsonl](EXPERIMENTS.jsonl)

---

## 1. 第一性原理问题集治理协议

问题集是连接 **现象定位 → 正交归因 → 定向攻关 → 防退化看护棘轮** 的唯一工程闭环。任何研究/优化工作立项前必须在 `research/problems/` 拥有编号卡片，并在 Vercel Board（`just board`）登记对应 `kind=problem` 任务。

### 1.1 四桶正交归因铁律（Four Orthogonal Buckets）
每个问题必须通过 **四路对照探针（`F64 Newton` / `Eager F32` / `Fused CUDA Graph` / `Champion NN`）** 强制归入唯一主桶，严禁跨桶盲修：

| 四路对照特征 | 强制主归因桶 | 允许修改范围 | 禁止行为 |
|---|---|---|---|
| `F64 Newton` 本身不收敛、缺物理耦合或违反力学契约 | `physics_model` | `src/nedo/physics/`, `src/nedo/collision/`, `src/nedo/energy/`, `src/nedo/bench_hoi/` | 禁止靠调 NN 权重掩盖建模缺失 |
| `F64 Newton` 健康，但 `Eager F32`（同算法或无 NN 预条件）发散/震荡/滞后 | `solver_numerics` | `src/nedo/nn/sa_amg.py`, `src/nedo/nn/multigrid.py`, `src/nedo/energy/*_hessian.py`, 步进/摩擦预条件逻辑 | 禁止在未修 `f32`/Hessian 缺陷前直接烧 DDP 调参 |
| `Eager F32` 与 `Champion` 正常，仅 `Fused` / CUDA Graph 偏离或掉速 | `fused_perf` | `src/nedo/nn/fused/`, Warp/Triton 融合内核、定长缓冲与批并行引擎 | 禁止改变数学语义换速度（Eager/Fused 偏差须 $\le 10^{-4}\text{m}$） |
| `F64` / `Eager` / `Fused` 数值基座均健康，仅 `Champion NN` 低 $K$ 泛化不足 | `nn_training` | `src/nedo/train/multiphysics/`, 网络结构、课程/采样分布、损失与 autoresearch 配置 | 禁止修改已锁定评测目录与 `src/nedo/nn/fused/` |

### 1.2 分层 Pareto 反跷跷板护栏（Tiered Pareto Non-Regression Gate）
为根除单标量 `composite_score` 掩盖跨组退化（如 `t007` 压低 `friction_time` 却将 `manip` 拉坏 `+44.7%`）的问题，所有 `KEEP` / `CHAMPION` 晋级必须通过分层 Pareto 闸门：

1. **Stage-1 红线零容忍**：L0（Core 13 + Wave-1）与已激活的 L1/L2 看护集 `0` 违约（0 NaN / 0 穿透 / 0 隧穿 / 0 翻转 / 负控金丝雀必滑脱通过）。
2. **已达标绿区组（$\le 2.0\times$ Newton-Parity）**：允许在绿区内微幅波动，只要仍满足 $\le 1.5\times$（或 $\le 2.0\times$ 且较历史最优回退 $\le 15\%$）即放行，防止噪声误杀全局突破。
3. **未达标攻坚组（$> 2.0\times$ Newton-Parity）**：**严禁任何未达标组相对当前 incumbent 退化超过 `10%`（比值 $> 1.10\times$）**。超限候选即使综合分更高，最多记为 `SCOUT` 供归因分析，不得晋升 Champion。

### 1.3 生命周期与“关闭即晋升”棘轮
```
open ──(四路对照确认主桶)──▶ diagnosing ──(认领 Board 任务)──▶ in_progress
                                                                    │
promoted_to_guard ◀──(沉淀单测或晋升 L1/L2 看护集)── verified ◀──(满足量化关闭条件 + 反跷跷板通过)
```

- **与 Vercel Board 联动**：每条问题卡片在 `board_task_id` 记录对应的 Board 任务 ID（标签 `kind=problem,bucket=<bucket>,priority=<P0|P1>`）；具体单变量扫描与训练实验通过 `--needs` 挂接在其下。
- **与 `EXPERIMENTS.jsonl` 联动**：所有相关 `just log-exp` 记录须在 `note` 中标明 `PROB-XXX [<bucket>]`，确保每次实验可追溯至具体问题卡片。

### 1.4 卡片 Schema（`research/problems/PROB-*.yaml`）
每条卡片强制包含以下字段：
`id`, `title`, `priority`, `status`, `milestone`, `bucket`, `secondary_buckets`, `board_task_id`, `evidence`, `repro_probe`, `four_way_matrix`, `root_cause_hypothesis`, `anti_seesaw_guardrails`, `close_criteria`, `promotion_target`。

---

## 2. 首批 P0 / P1 问题集总表（同步至 PR #46）

| 编号 | 优先级 | 里程碑 | 主归因桶（次桶） | 状态 | 标题与当前进展（截至 PR #46） | 卡片文件 |
|---|---|---|---|---|---|---|
| **PROB-001** | **P0** | M1 | `physics_model` (`solver_numerics`) | `promoted_to_guard` | `CoupledSystem` 统一双向刚柔表面 IPC + 防旋转死锁刚体 DAT + 12×12 接触力矩块（Board 已完成；PR #38 补齐 202× DAT 向量化与 f64 `_spd_project_batch`） | [PROB-001.yaml](problems/PROB-001.yaml) |
| **PROB-002** | **P0** | M0/M2 | `solver_numerics` (`nn_training`) | `promoted_to_guard` | 动态接触 SA-AMG + 12×12 块（Board 已完成；PR #42 修复 US-1 72 个假 ABD 球铰焊点并接入 `(12B×12B)` 关节链块平滑；PR #44 落地 $O(N+E)$ 3D 并行 CUDA-graphed PCG；PR #46 `v3@400 KEEP` 2/2 复测 Core 13 `13/13`、Ext-10 `K=15/30` 均 `10/10 0/0`、`manip K=15=2.19–2.29x`、`K=30 Rep 1 4/4 <=2.0x (1.089x)`、`bench_hoi 8/8`） | [PROB-002.yaml](problems/PROB-002.yaml) |
| **PROB-003** | **P0** | M0 | `solver_numerics` | `promoted_to_guard` | `ClothIPC` 切向摩擦 SPD 3×3 Hessian（PR #23，Board 已完成；`fric_stick_slip K=30` 降至 `0.79x–1.06x`；锁卷内 `RodPegIPC`/`TetIPC` 待审批） | [PROB-003.yaml](problems/PROB-003.yaml) |
| **PROB-004** | **P0** | M1 | `physics_model` | `promoted_to_guard` | `ABDSystem` 单边 $C^2$ 关节限位与隐式 Huber PD 顺应伺服（Board 已完成，已接入 US-1/US-2 与 `hoi_manip.py`） | [PROB-004.yaml](problems/PROB-004.yaml) |
| **PROB-005** | **P0** | M0 | `nn_training` (`solver_numerics`) | `promoted_to_guard` | 分层 Pareto 反跷跷板门禁 + 薄壳去锁死 + `4/4 <= 2.0x`（PR #13/#27/#28/#32，Board 已完成） | [PROB-005.yaml](problems/PROB-005.yaml) |
| **PROB-006** | **P1** | M1 | `physics_model` | `promoted_to_guard` | 物理隔离 `bench_hoi` L2-MVP 4 场景防分叉认证与负控滑脱金丝雀（Board 已完成；PR #38 扩展统一 `CoupledSystem` US-1/US-2 场景与 3D 离线回放） | [PROB-006.yaml](problems/PROB-006.yaml) |
| **PROB-007** | **P1** | M2/M3 | `fused_perf` | `in_progress` | 60Hz 零同步 CUDA Graph 与批并行（Board `PROB-007` 与 `Phase 3` 均已 `ready`；PR #44 将 `amg_pcg_warp` 压至 `2.60–2.66 ms/iter`（`N=1,402` 为 `3.34 ms/iter`），`amg+gnn` 降至 `136–141 ms/step`；剩余主瓶颈为 `RigidConsistentDAT` `603–2,121 ms`、`line_search` `258–456 ms`、`eval_ipc` `245–277 ms`、`eval_non_ipc` `160–316 ms` 及全神经 `B=16/64`） | [PROB-007.yaml](problems/PROB-007.yaml) |
| **PROB-008** | **P1** | M2 | `nn_training` | `promoted_to_guard` | 程序化 HOI 训练族（Board 已完成；PR #20/#40/#43/#46 覆盖 6 类零泄露机制含 4–9 DOF 多指链与双层 `Cloth` 捏折/松手，`12/12` 单测通过；4-GPU DDP `v1–v5` 稳定 `0 NaN/skip=0/bp=0`；`v3@400` 与 `v4@400` 均过 `bench_hoi 8/8` 且无 Core-13/Ext-10 退化，`v4@400` 通过 US-1 `K=8/15`、US-1-neg 与 US-2 `K=15`） | [PROB-008.yaml](problems/PROB-008.yaml) |

---

## 3. 当前主攻顺序（PR #46 后真实瓶颈）

1. **P0 真实尺度统一物理性能（`PROB-007 Phase 3` / `t3/solver-coupled-warp-dat-ipc`）**：PR #44 已将 `amg+gnn` 压到总耗时 4.5%–7.1%（`136–141 ms/step`），当前 85%–90% 耗时集中在 `RigidConsistentDAT`（`603–2,121 ms`）、`line_search`（`258–456 ms`）、`eval_ipc`（`245–277 ms`）与 `eval_non_ipc`（`160–316 ms`）；需在 GPU Warp 路径下消除 `US-2 K=15` 24–48 帧数值偏离并把单步耗时持续压向 `<= 16.6 ms`，随后推进全神经 `B=16/64`。
2. **P1 统一分布低 $K$ 收敛余项（`Train`）**：回收 `v1–v3`/`v5` 600 步检查点及 `v3@400` US-1/US-2 72f 评测，下一轮聚焦两个实测残余弱项：（a）`US-2 K=8` 穿透与正交误差（`v4@400` 仍为 `pen=368, ortho=0.284`，相对 `K=15` 的 `pen=0, ortho=0.00755`）；（b）`v3@400` 在 `K=30` 跨复测对 `manip_cloth_pinch_lift` / `friction` 的方差（Rep 1 `1.38x/1.01x` vs Rep 2 `pinch=45.5x, fric=4.27x`）。
3. **待人工审批项**：PR #45（Wave-2 Tier-2 + Tier-3 sealed holdout 评测集）改动锁定路径 `src/nedo/bench_v2/` 与 `.auto/bench_v2_lock.sha256`，须人类显式批准（`NEDO_ALLOW_EXAM_EDIT=1`）后方可合并。
