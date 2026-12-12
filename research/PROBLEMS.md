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

## 2. 首批 P0 / P1 问题集总表（Baseline v1.0）

| 编号 | 优先级 | 里程碑 | 主归因桶（次桶） | 状态 | 标题与核心抓手 | 卡片文件 |
|---|---|---|---|---|---|---|
| **PROB-001** | **P0** | M1 | `physics_model` (`solver_numerics`) | `open` | `CoupledSystem` 统一双向刚柔表面 IPC + 防旋转死锁刚体 DAT + 12×12 接触力矩块 | [PROB-001.yaml](problems/PROB-001.yaml) |
| **PROB-002** | **P0** | M0/M2 | `solver_numerics` (`nn_training`) | `open` | 静态图 `SA-AMG` 缺失动态接触跨体连通性导致低 $K$ 跨体操控滞后 | [PROB-002.yaml](problems/PROB-002.yaml) |
| **PROB-003** | **P0** | M0 | `solver_numerics` | `open` | **【最高杠杆快枪】** `ClothIPC`/`RodPegIPC` 缺失切向摩擦 SPD Hessian 及 `f32`/滞后摩擦失配 | [PROB-003.yaml](problems/PROB-003.yaml) |
| **PROB-004** | **P0** | M1 | `physics_model` | `open` | `ABDSystem` 缺失单边 $C^2$ 关节限位与隐式 PD 顺应伺服 | [PROB-004.yaml](problems/PROB-004.yaml) |
| **PROB-005** | **P0** | M0 | `nn_training` (`solver_numerics`) | `open` | Autoresearch 单标量 `composite_score` 诱发 `friction_time ↔ manip` 跨组跷跷板 | [PROB-005.yaml](problems/PROB-005.yaml) |
| **PROB-006** | **P1** | M1 | `physics_model` | `open` | L1 Wave-2 / L2 HOI-MVP / L3 Holdout 场景补齐与防分叉 Float64 参考认证协议 | [PROB-006.yaml](problems/PROB-006.yaml) |
| **PROB-007** | **P1** | M2/M3 | `fused_perf` | `open` | 动态接触主机同步阻塞 CUDA Graph 捕获与批并行（`B=16→64 @ 60Hz`）吞吐 | [PROB-007.yaml](problems/PROB-007.yaml) |
| **PROB-008** | **P1** | M2 | `nn_training` | `open` | 程序化 HOI 动态刚柔接触与关节 PD 伺服训练数据生成器（消除 L2 OOD 断层） | [PROB-008.yaml](problems/PROB-008.yaml) |

---

## 3. 建议执行顺序（双线并行 MVP 切口）

1. **线 A（立即止血，解锁 M0）**：`PROB-003`（单变量验证切向摩擦 SPD Hessian 修复 `fric_stick_slip` `K=15`）+ `PROB-005`（上线分层 Pareto 反跷跷板门禁）→ `PROB-002`（动态接触边与 12×12 块进 SA-AMG）。
2. **线 B（同步建设 HOI 物理基座，解锁 M1）**：`PROB-001`（双向刚柔 IPC + 防死锁刚体 DAT）+ `PROB-004`（关节限位 + 隐式 PD 伺服）→ `PROB-006`（L2 4 场景 MVP + 负控滑脱金丝雀防分叉认证）。
3. **线 C（收口闭环，冲刺 M2–M3）**：`PROB-008`（程序化 HOI 训练生成器）+ `PROB-007`（16.6ms 分阶段剖析 → 零同步 CUDA Graph → `B=16→64` 批并行 60Hz+）。
