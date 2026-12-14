# NeDO-HOI Specification: Unified Rigid-Deformable Neural Dynamics for Contact-Rich Hand-Object Interaction

> **Document Version**: `v1.0.0` (Initial Baseline Draft)
> **Status**: Formal Direction & Verification Baseline
> **Scope**: North Star Architecture, Orthogonal Guard Set (L0–L3 + Tier-4), Float64 Anti-Bifurcation Certification, and Structured Problem-Set Governance
> **Companion Documents**: [BENCH_V2_EXTENDED_SPEC.md](BENCH_V2_EXTENDED_SPEC.md), [PROBLEMS.md](../research/PROBLEMS.md), [PLAYBOOKS.md](../research/PLAYBOOKS.md), [CHECKPOINT_SCREENING.md](CHECKPOINT_SCREENING.md)

---

## 1. Executive Mandate & North Star

### 1.1终局定位（North Star）
将 **NeDO V2** 迭代为 **NeDO-HOI**——面向 **手物交互（Hand-Object Interaction, HOI）与 Contact-Rich 灵巧操作** 的统一刚柔耦合神经动力学求解器：

- 在单一增量势能（Incremental Potential）与统一图表示上，耦合求解 **4 大拉格朗日固体家族**：
  1. **ABD（Affine Body Dynamics）**：刚体骨骼、关节机构与硬质操作物；
  2. **Tet（Heterogeneous Volumetric FEM）**：软体指腹、硅胶触觉垫与近不可压缩变形体；
  3. **Cloth（Thin Shell）**：织物、薄片与多层柔性界面；
  4. **Rod（Codim-2 Cable/Tendon）**：线缆、肌腱与细长绳索。
- 统一采用 **双向 $C^2$ IPC 对数势垒 + 面积/边长加权接触势能 + 刚体级一致防死锁 DAT**，提供数学保证的**零穿透、零隧穿、零四面体翻转**。
- 在**低迭代预算（$K = 8 \sim 15$）**下逼近 Float64 `DampedNewtonCCD` 精度，同时支持**动态接触拓扑下的无主机同步 CUDA Graph 与多环境批量并行 60Hz+ 仿真**。

### 1.2 能力边界（In-Scope vs Explicit Non-Goals）

| 维度 | 明确做什么（In-Scope） | 现阶段明确不做什么（Explicit Non-Goals） |
|---|---|---|
| **连续体与接触** | 4 大拉格朗日固体（ABD/Tet/Cloth/Rod）；统一表面三角/边网格双向 $C^2$ VT+EE IPC；面积/边长加权势能；库仑静动摩擦与初始滑移；刚体级一致且防旋转死锁 DAT。 | 流体/颗粒/MPM/相变；拓扑撕裂与断裂；气动/热力学；光学触觉图像渲染（本求解器输出物理精确的接触压力与切向牵引场供下游渲染消费）。 |
| **机构与驱动** | ABD 关节链（Ball / Revolute / Prismatic / Fixed）；$C^2$ 单边势垒关节限位；隐式 PD 阻抗伺服与力矩饱和（接触时具备物理让位顺应性）。 | 不自研上层 RL/VLA 策略算法本身（仅提供确定性、可批并行、可直接对接闭环控制的动力学引擎与评测契约）。 |
| **求解器与加速** | 混合神经-数值预条件器（6-DOF SA-AMG + 12×12 ABD 接触力矩块 + 动态接触边连通性 + Krylov/滞后摩擦协同 + $O(3)$ 等变零族 ID 神经残差）；定长槽位零 host-sync CUDA Graph；批并行融合内核。 | 绝不做跳过物理势能/DAT 保护的纯黑盒预测（绝不牺牲零穿透与物理定律契约）；现阶段不做 CPU/移动端实时优化。 |
| **兼容与锁卷底线** | 100% 保持已锁定的 `src/nedo/eval/`、`src/nedo/bench_v2/` 及 `.auto/*_lock.sha256` 位同兼容；任何迭代不得引起 Core 13 与 Extended Wave-1 回归。 | 严禁为迎合某次模型实验擅自修改锁定考卷；严禁把单标量加权和作为晋级唯一判据。 |

---

## 2. 实证基线与第一性原理瓶颈审计

### 2.1 当前真实能力边界（基于主干 `d7e847d` 与实测数据）
- **已稳固的底座优势**：
  - **Core 13（Floor 1）**：`K=15` 与 `K=30` 均稳定 **13/13 ALL PASS（0 违约）**，当前 Champion（`ar_newton_parity_wave1_t007`）达到 `core13_gm_k15 = 3.15e-5`、`core13_gm_k30 = 4.85e-6`。
  - **Extended Wave-1（10 场景）**：在 `859aa7b` 引入 IEEE-754 `f32` 动态范围 secant 保护（`kappa_tr > 1e7`）后，首次达成 `K=15` 与 `K=30` 双 **10/10 PASS（0 穿透 / 0 隧穿 / 0 NaN）**，`contact_filter` 在 `K=15/30` 均达到 **1.01× Newton-Parity**。
- **尚未跨过的实测鸿沟（Champion `ar_newton_parity_wave1_t007` vs Anchor `namg_v2_r055_4dc@750`）**：

| Extended Wave-1 分组 | Anchor `K=30` (V2/Newton) | Champion `t007` `K=30` | Champion `t007` `K=15` | 实证诊断 |
|---|---:|---:|---:|---|
| `contact_filter` | `1.01×` | **`1.01×`** (PASS) | `1.01×` | 局部法向阻挡已达 Newton 水平 |
| `nonlin_lowfreq` | `5.91×` | `5.97×` | `90.78×` | 低频大变形/屈曲在低 $K$ 收敛仍慢 |
| `friction_time` | `73.57×` | `10.81×` | **`10,446.89×`** | 切向摩擦 Hessian 缺失 + 滞后外循环失配导致低 $K$ 严重震荡 |
| `manip` | `14.40×` | **`20.84×` (+44.7% 退化)** | `98.86×` | 单标量 `composite_score` 掩盖跨组跷跷板退化 |

### 2.2 必须直面的五大第一性原理硬骨头（代码级根因）
1. **双向动态刚柔 IPC+DAT 与关节机构缺失（`physics_model`）**：
   - `CoupledSystem`（[coupled.py](../src/nedo/physics/coupled.py)）当前 `dat=False` 且布料/刚体接触刚度硬编码为 `0.0`；`ABDSystem`（[abd/system.py](../src/nedo/physics/abd/system.py)）仅有 8 角点撞地面三次罚函数；`energy/contact.py` 丢弃了刚体侧反作用力；现有 Tier-2 `manip_*`（[scenes_tier2_manip.py](../src/nedo/bench_v2/scenes_tier2_manip.py)）全为运动学写死障碍物；`abd/joints.py` 缺少单边关节限位与隐式 PD 伺服。
   - 刚体接触的**两大深水坑**：① 刚体级标量 DAT 截断（`t_body = min_{v∈body} t_v`）在窄缝旋转或贴面滑动时极易触发**旋转死锁（Rotational Locking）**，必须辅以切向/枢轴安全重投影；② 多点表面接触经重心雅可比 $J_b \in \mathbb{R}^{3\times 12}$ 回传产生稠密 **$12\times 12$ ABD 接触力矩块**，仅喂 $3\times 3$ 对角块给 `hess6` 会切碎偏心接触力矩耦合，必须进入 `SA-AMG` 刚体局部块。
2. **低 $K$ 切向摩擦 Hessian 缺失、跨体连通性盲区与 `f32`/滞后失配（`solver_numerics`）**：
   - **实锤一阶缺陷**：[cloth_hessian.py](../src/nedo/energy/cloth_hessian.py)（第 38 行明注 `"Friction is ignored"`）及 `RodPegIPCProblem` 的 `hess6` **完全忽略了切向摩擦 SPD Hessian**；在 `fric_stick_slip` 的 stick 区间，$k_t = 2\mu\lambda_n / \epsilon_f$ 较布料面内弹性高 2~3 个数量级，缺失该块直接导致 $H_{3\times 3}^{-1}g$ 切向百倍过冲。
   - **静态图盲区**：`LearnedNeDOSolver`（[solvers.py](../src/nedo/bench_v2/solvers.py)）仅在 `reset_scene()` 用静止刚度建图，且 [sa_amg.py](../src/nedo/numerics/sa_amg.py) 将 IPC 接触锁死在对角块，粗网格无法单轮传递手↔物跨体接触力与扭矩（Stiff-GIPC MAS 的核心启示）。
   - **跨尺度与滞后失配**：紧压势垒 $k_n \sim 10^{10}$ 超出 IEEE-754 `f32` 24-bit 动态范围，且推理单步未对齐参考求解器的滞后法向载荷外循环不动点 $g(x;x)=0$。
3. **非凸强摩擦参考真值分叉与抗作弊评测缺口（`physics_model` / 评测协议）**：
   - 强库仑摩擦多体抓取属非凸准变分不等式（Klarbring 非唯一性）；若参考轨迹处于分叉刀锋，闭环点对点 L2 误差会沦为伪信号；同时若缺少**负控金丝雀（低摩擦必滑脱）**与**静态蠕变率审计**，高阻尼/粘滞作弊难以被拦截。
4. **跨组跷跷板与训练分布断层（`nn_training`）**：
   - 单标量 `composite_score` 掩盖了 `t007` 在 `manip` 上 `+44.7%` 的退化；此外现有训练池缺少动态刚柔双向接触、高压紧 stick-slip 与关节 PD/限位样本，直接上 HOI 看护集必遭遇严重 OOD。
5. **动态接触拓扑下的零开销 CUDA Graph 与批量并行（`fused_perf`）**：
   - `BodyDAT.project()`（[joint.py](../src/nedo/collision/joint.py)）包含 `.any().item()` / `.tolist()` 主机同步；变长接触对与缺乏 `B>1` 批并行融合核函数阻塞了实时 60Hz+ 吞吐。

### 2.3 外部前沿关键借鉴
- **ABD + 线性表面 CCD（Lan et al. SIGGRAPH 2022 / `libuipc`）**：利用 12-DOF 仿射线性运动复用 VT/EE 线性 CCD 与重心雅可比回传，规避高成本非线性 $SE(3)$ 刚体 CCD。
- **接触连通性进多级预条件（Stiff-GIPC MAS）**：活跃接触对必须动态注入粗化/预条件结构。
- **面积/Mortar 加权接触势能与初始滑移（IsaacIPC GMCP / IPC-GraspSim）**：按局部单元面积/边长加权消除软指腹网格疏密偏差，精细刻画局部接触斑的 incipient slip。
- **物理一致性 + 批并行确定性 + 变形感知成功（Newton Physics / GPUSimBench / SoftVTBench）**：除能量精度外，必须考核摩擦锥、动静力平衡、跨槽位确定性与抗过压变形包络（DSR）。

---

## 3. 量化阶段里程碑（M0 → M3b）

| 里程碑 | 核心交付 | 精度 / Newton-Parity 门槛 | 物理契约与锁卷门槛 | 性能与吞吐门槛（单卡 RTX 4090） |
|---|---|---|---|---|
| **M0：低 $K$ 摩擦止血与反跷跷板收官** | 修复统一切向摩擦 SPD Hessian（`PROB-003`）；上线分层 Pareto 防退化门禁（`PROB-005`）；验证动态接触粗化（`PROB-002`） | Core 13 `K=15` 13/13 PASS；Wave-1 `K=30` $\ge 3/4$ 组 $\le 2.0\times$ Newton（且无未达标组退化）；`K=15` 全组 $\le 15\times$ | 0 NaN、0 穿透/隧穿、0 翻转；`disp_ratio ∈ [0.55, 1.55]` | Fused 同精度相对 Newton 加速 $\ge 3\times$ |
| **M1：HOI 双向物理基座与 L2-MVP 认证** | `CoupledSystem` 接通面积加权双向 IPC + 防旋转死锁刚体 DAT + 12×12 块（`PROB-001`）；ABD 关节限位与隐式 PD 伺服（`PROB-004`）；**L2 4 场景 MVP** + L1 Wave-2 4 场景完成防分叉 Float64 认证 | L1(4) + L2-MVP(4) 全部通过防分叉认证；Eager/Fused `K=15` 100% 通过 HOI Stage-1 硬门禁；负控金丝雀必滑脱通过 | 动静力平衡残差 $\le 5\%$、摩擦锥违背 $\le 1\%$、ABD 正交误差 $\le 5\times 10^{-3}$、关节越限 $\le 0.5^\circ$、静态蠕变达标 | 输出动态刚柔 HOI **Phase-by-Phase 16.6ms 耗时剖析基线**；单环境 $N\le 1.5\text{k}$ 达 $\le 16.6\text{ms/frame}$（$\ge 60\text{Hz}$） |
| **M2：HOI 全量 L2 低 $K$ Newton-Parity** | 扩容至 L2 全量 8 场景 + L3 10 场景密封 Holdout；上线程序化 HOI 训练生成器（`PROB-008`）与动态接触边 SA-AMG/GNN 联合训练 | L0+L1+L2 在 **`K=15`** 下全组 $\le 2.0\times$ Newton（`K=8` 核心组 $\le 3.0\times$）；无量纲 6D 物体位姿达标 | L0–L2 全量 HOI 硬门禁 100% PASS；L3 密封 Holdout 首次揭封零违约 | 动态接触零 host-sync CUDA Graph 捕获通过；`K=8~15` 单环境 $\le 8\text{ms/frame}$ |
| **M3a / M3b：批量并行 60Hz+ 引擎** | 定长接触槽位 + 批并行融合内核（`PROB-007`）；Tier-4 性能与确定性套组锁盘 | 批并行与单环境逐帧位置偏差 $\le 10^{-4}\text{m}$；L3 300 帧零崩溃 | 全量 L0–L3 + Tier-4 锁死回归通过 | **M3a**：单卡 4090 $B=16$ 并行 HOI 环境（$\sim 1.5\text{k}$ 节点/env）$\ge 60\text{Hz}$；**M3b**：冲刺 $B=64$ 并行 $\ge 60\text{Hz}$ 且单大场景 76k 顶点 $\ge 60\text{Hz}$ |

---

## 4. 基于第一性原理的看护集（Guard Set）科学设计

### 4.1 十条正交物理压力轴（10 Orthogonal Stress Axes）
在 [manifest.py](../src/nedo/bench_v2/manifest.py) 原有 7 条计算力学轴基础上，增补 **3 条不可约简的 HOI 正交物理轴**：

1. `conditioning`：极端刚度比（$10^8:1$）、近不可压缩体积锁死（$\nu \to 0.499$）、大质量比。
2. `spectral_radius`：大耦合直径、薄壳膜锁死（拉弯比 $\ge 10^8$）、细长链低频传播。
3. `nonlinearity`：大 $SE(3)$ 旋转、欧拉屈曲分叉、大扭转与剧烈惯性冲击。
4. `contact_codim`：多界面 codim-0/1/2 接触（多层薄壳双面夹紧、线线/线面 EE 穿插）与高频活跃集翻转。
5. `dat_stress`：窄缝切向高速滑移 vs 法向截断、锐边铲入、近不可行过约束防 Zeno 锁死。
6. `friction_viscosity`：变法向载荷库仑 stick-slip、局部接触斑初始滑移（incipient slip）、静摩擦临界角精确性（抗数值粘滞）。
7. `temporal_regime`：大时间步长（$\Delta t = 1/30\text{s}$）弱惯性正则与高频 RL 抖动阶跃控制激励。
8. **`two_way_rigid_deform`（HOI-A）**：刚体 ABD 与刚体/软体/薄壳/线缆双向表面网格 IPC 力与偏心扭矩耦合，及刚体一致防旋转死锁 DAT。
9. **`articulated_compliance`（HOI-B）**：多连杆 ABD 机构在 $C^2$ 单边关节限位与隐式 PD 阻抗伺服下的顺应让位（yielding）与力矩饱和。
10. **`grasp_force_closure`（HOI-C）**：多指/软指腹协同建立摩擦锥内力闭合，抵御重力与外扰并在滚动/滑动切换中完成 6D 物体重定位。

### 4.2 四层物理看护棘轮（L0–L3）+ 独立性能套组（Tier-4）

- **L0（既有锁死底线，23 场景，位同零改动）**：`bench_v2` Core 13 + Extended Wave-1 10，沿用 `/data/shared/ref_caches/bench_unified/` 与 `bench_v2_extended/`。
- **L1（补齐 Wave-2，4 场景）**：实现 [manifest.py](../src/nedo/bench_v2/manifest.py) 中已注册未落盘的 4 个 Tier-2 场景（`manip_cloth_fold_drag`、`manip_thin_scoop`、`manip_adversarial_poke`、`manip_overconstrain_jam`）。
- **L2（新增动力学 HOI 核心集，8 场景，独立模块 `src/nedo/bench_hoi/`）**：全部基于统一双向刚柔 IPC + 刚体一致 DAT + 关节限位/PD 伺服，**分两波落盘（先落 4 场景 MVP，再扩容至 8 场景全量）**：

| 序号 | 场景 ID | 波次 | 物理构型与自由度（DOFs） | 接触与驱动契约 | 核心可控变量 | 主测压力轴 |
|---:|---|---|---|---|---|---|
| 1 | `hoi_rigid_block_grasp_lift` | **L2-MVP** | 2 指 ABD 平行夹爪（Prismatic + PD 伺服）夹持**动态自由 ABD 刚体块**离桌抬升横移（~60 节点） | ABD↔ABD 表面双向 IPC + 刚体 DAT + 摩擦 $\mu=0.5$ | 夹紧力矩上限、$\mu$、块体质量 | `two_way_rigid_deform`, `grasp_force_closure`, `articulated_compliance` |
| 2 | `hoi_soft_pad_rigid_twist` | **L2-MVP** | 2 根 ABD 指骨绑接 **Tet 软硅胶指腹（$\nu=0.48$）**，在重力下对夹并把**动态 ABD 棱柱**旋转 $90^\circ$（~380 节点） | ABD-Tet 绑定 + Tet↔ABD 双向表面 IPC/DAT + 初始滑移 | 指腹 $E$、PD $k_p$、$\mu=0.6$、目标转角 | `grasp_force_closure`, `two_way_rigid_deform`, `friction_viscosity`, `conditioning` |
| 3 | `hoi_peg_in_hole_compliant` | **L2-MVP** | 3-DOF ABD 关节臂持刚性插销，在 **PD 顺应伺服 + 关节限位**下以 $3^\circ$ 偏角插入窄公差（$1.5 d_{\hat{}}$）倒角孔（~120 节点） | ABD↔ABD 双边窄缝旋转 IPC + 刚体防死锁 DAT + 关节限位 | 偏角、槽隙、PD 刚度/阻尼、$\mu=0.25$ | `articulated_compliance`, `dat_stress`, `two_way_rigid_deform` |
| 4 | `hoi_canary_low_fric_slip` | **L2-MVP (负控金丝雀)** | 与 #1/#2 同构夹爪在**低摩擦（$\mu=0.08$）**与固定法向夹力下提举自由刚体块 + 斜面临界角探针（~80 节点） | 双向 IPC + 低 $\mu$ 库仑滑移（**物理上必须滑脱掉落**） | $\mu=0.08$、夹紧力上限、斜面倾角 $\theta$ | `friction_viscosity`, `grasp_force_closure`（**反作弊负控**） |
| 5 | `hoi_dex_hand_inhand_reorient` | L2-Full | **3 指 9-DOF 灵巧手**（9 节 ABD + 9 个限位 Revolute PD 关节 + 3 软 Tet 指尖）托举并倒手旋转动态 ABD 多面体（~450 节点） | 3 软指尖↔动态刚体多点非凸接触 + 手指自防碰 + 限位 | 步态相位、物体惯量、$\mu=0.55$ | `grasp_force_closure`, `articulated_compliance`, `nonlinearity`, `friction_viscosity` |
| 6 | `hoi_soft_hand_cloth_pinch_fold` | L2-Full | 2 根带软 Tet 指腹的 ABD 关节指从桌面捏起 2 层 Cloth 一角并翻折覆盖（~520 节点） | ABD+Tet↔Cloth 双向 IPC + Cloth 自接触 + 桌面摩擦 | 织物拉弯比、指腹模量、$\mu=0.35$ | `contact_codim`, `two_way_rigid_deform`, `spectral_radius` |
| 7 | `hoi_tendon_cable_routing` | L2-Full | 2 关节 ABD 手指由 **Codim-2 Rod 肌腱**绕动态滑轮（ABD Revolute）拉动末端变形 Tet 载荷（~220 节点） | Rod↔ABD 双向 EE/VT IPC + 滑轮转动 + 4 族耦合 | 线缆 $k_s=5\times 10^5$、滑轮半径、拉力 | `contact_codim`, `two_way_rigid_deform`, `spectral_radius`, `conditioning` |
| 8 | `hoi_compliant_finger_poke_jam` | L2-Full | 限位 PD 伺服 ABD+Tet 软指高速斜戳刚体凹槽并受高频 RL 抖动激励（`dt=1/30s`）（~260 节点） | 过约束双向接触 + 限位硬顶 + 大步长高频扰动 | 抖动频谱、$\Delta t=1/30\text{s}$、力矩饱和 | `temporal_regime`, `articulated_compliance`, `dat_stress` |

- **L3（物理隔离 Tier-3 密封 Holdout，10 场景，300 帧 + 90° 全局旋转 + 2~4× 分辨率）**：
  - 原 `manifest.py` 注册的 6 个结构外推场景 + 新增 4 个 HOI 密封外推场景（`holdout_hoi_5finger_cube_300f`、`holdout_hoi_hetero_tool_insert_300f`、`holdout_hoi_cloth_bag_grasp_300f`、`holdout_hoi_cable_knot_pull_300f`），物理隔离存储于 `/data/shared/ref_caches/bench_hoi_holdout_sealed/`，**严禁进入任何 autoresearch / 调参循环**。
- **Tier-4（独立性能与批并行确定性套组）**：
  - 将性能考核与物理精度解耦：`perf_hoi_batched_16env`、`perf_hoi_batched_64env`（异构质量/$\mu$/尺寸并行槽位）、`perf_hires_76k_60hz`，考核 60Hz 帧率、显存占用、零 host-sync CUDA Graph 捕获以及**批并行槽位间确定性偏差 $\le 10^{-4}\text{m}$**。

### 4.3 “轴 × 场景”覆盖矩阵

| 正交压力轴（10 轴） | L0 Core13+Wave1 (23) | L1 Wave2 (4) | L2 HOI 核心集 (8) | L3 密封 Holdout (10) |
|---|---|---|---|---|
| 1. `conditioning` | `spec_hetero/incomp`, `extreme_1e8` | `overconstrain_jam` | `#2`, `#7` | `hetero_beam`, `tool_insert` |
| 2. `spectral_radius` | `spec_membrane`, `long_whip`, `scale_10k` | `cloth_fold_drag` | `#6`, `#7` | `sheet_insert`, `cloth_bag` |
| 3. `nonlinearity` | `buckling`, `rod_twist`, `4way`, `soft_grasp` | `thin_scoop`, `adv_poke` | `#5` | `5finger_cube`, `rod_cross` |
| 4. `contact_codim` | `bilateral_pinch`, `rod_cross`, `layer_pile`, `peg_wrap` | `cloth_fold`, `jam` | `#6`, `#7` | `pinch_5layer`, `cable_knot` |
| 5. `dat_stress` | `narrow_slide`, `sheet_insert`, `impossible_jam` | `thin_scoop`, `jam` | `#3`, `#8` | `narrow_slide_long`, `tool_insert` |
| 6. `friction_viscosity` | `fric_stick_slip`, `layer_pile`, `pinch_lift`, `soft_grasp` | `cloth_fold` | `#2`, **`#4(负控)`**, `#5` | `5finger_cube`, `cable_knot` |
| 7. `temporal_regime` | `time_large_dt_coupled` | `adv_poke` | `#8` | `adv_poke_hires` |
| 8. `two_way_rigid_deform` | — | — | `#1`, `#2`, `#3`, `#6`, `#7` | 全部 4 个 HOI Holdout |
| 9. `articulated_compliance` | — | — | `#1`, `#3`, `#5`, `#8` | `5finger_cube`, `tool_insert` |
| 10. `grasp_force_closure` | — | — | `#1`, `#2`, **`#4(负控)`**, `#5` | `5finger_cube`, `cloth_bag` |

### 4.4 HOI 专属 Stage-1 硬门禁与抗刷分指标
沿用两阶段门禁（Stage-1 硬红线 → Stage-2 分组几何均值），**严禁单标量合并**：

1. **几何零违约红线**：`total_penetrations == 0`、`total_tunneling == 0`、`inverted_tets == 0`、`nan_frames == 0`。
2. **ABD 刚体正交与关节约束红线**：
   - 正交误差 $\|A^T A - I\|_F \le 5\times 10^{-3}$ 且 $\det(A) > 0.99$（禁止压扁刚体作弊过缝）；
   - 关节锚点漂移 $\le 1.0\text{mm}$，单边关节限位越限 $\le 0.5^\circ$。
3. **达朗贝尔动静力与力矩平衡残差**（注：牛顿第三定律由标量势能梯度代数恒等式在 `pytest` 单元测试中强制校验至 $10^{-6}$）：
   - 自由物体在准静态抓持/动态操控下的净力平衡残差 $\frac{\|\sum f_c + m g - m \ddot{x}_{\text{com}}\|}{m g + \|m\ddot{x}_{\text{com}}\| + 10^{-6}} \le 0.05$，净力矩平衡残差同量纲 $\le 0.05$。
4. **库仑摩擦锥与负控滑脱门禁**：
   - 活跃接触点切向力满足 $\|f_t\| \le (1 + 10^{-2}) \mu f_n$ 且耗散功 $f_t \cdot \Delta u_t \ge -10^{-6}$；
   - 负控金丝雀 `#4 hoi_canary_low_fric_slip` 必须发生物理滑脱（未滑脱直接判 **STAGE-1 FAIL**，拦截假粘滞/过阻尼作弊）。
5. **尺度无关（无量纲）6D 位姿与变形感知包络（DSR）**：
   - `UNIQUE_TRAJECTORY` 场景中，自由刚体闭环质心误差 $\le \min(0.05 D_{\text{obj}},\, 1.5 d_{\hat{}})$，姿态 $SO(3)$ 误差 $\le 3.0^\circ$；
   - 软指腹/被抓软物平均压缩应变相对参考值偏离不超过 $\pm 20\%$，且 `disp_ratio ∈ [0.55, 1.55]`（防冻结或过压挤扁作弊）；
   - 接触力二阶差分抖动 `contact_force_jitter_d2` 不超过参考值 $2.5\times$。

### 4.5 Float64 认证参考防分叉协议（Anti-Bifurcation Certification Protocol）
针对非凸强摩擦多体系统的 Klarbring 非唯一性与平滑摩擦蠕变问题，所有新增 L1/L2/L3 场景在参考缓存入库前一次性执行以下 4 重认证并绑定 SHA256：

1. **无滞后不动点自洽认证**：验证真实自洽残差 $\|g(x^*; x^*)\|_\infty \le 10^{-6}$（或 $\|g\|_{D^{-1/2}} \le 10^{-7}$）且能量单调、零穿透。
2. **静态抓取蠕变率审计（Static Creep Audit）**：对所有抓持悬停场景检查平滑摩擦参数 $\epsilon_f$ 引起的合法蠕变位移，要求悬停阶段重力方向蠕变速度 $\le 1.0\text{mm/s}$（倒逼合理设定 $\epsilon_f \sim 10^{-4}\text{--}10^{-3}\text{ m/s}$）。
3. **选择性微扰分支敏感度探针（Selective Perturbation Probe）**：仅对**含自由动态物体或高对称屈曲**的场景离线执行 3 组确定性初始微扰 $\delta x_0 \sim 10^{-5}\text{m}$ 与 1 组半步长 $\Delta t/2$ 复算（运动学全约束场景豁免以控制离线算力成本），记录 $\Delta_{\text{pert}}$ 与 $\Delta_{\text{dt}}$。
4. **场景分叉分类契约（写入 Manifest 证书）**：
   - **`UNIQUE_TRAJECTORY`**（$\Delta_{\text{pert}} < 0.01 D_{\text{obj}}$ 且 $\Delta_{\text{dt}} < 0.05 D_{\text{obj}}$）：Protocol A 锁单步能量缺口，Protocol B 同时锁无量纲 6D 位姿与全部 HOI 物理门禁。
   - **`MULTI_BRANCH_INVARIANT`**（高对称临界摩擦/屈曲分叉场景）：Protocol A（冻结关键帧单步局部吸引域内）仍严格锁 Float64 能量缺口；Protocol B 将点对点位姿误差降级为诊断信息，Stage-1 硬门禁只锁**分支不变物理不变量**（0 穿透、动静平衡、摩擦锥一致、DSR 与任务成功包络），杜绝混沌分支引起的假阴性。

---

## 5. 结构化问题集与反跷跷板治理

完整 Schema、四桶归因规则、四路对照诊断矩阵与首批 P0/P1 问题卡片（`PROB-001` ~ `PROB-008`）详见 [research/PROBLEMS.md](../research/PROBLEMS.md)。核心治理铁律摘要如下：

1. **四桶正交归因**：每个问题立项前必须跑通 **`F64 Newton / Eager F32 / Fused CUDA Graph / Champion NN`** 四路对照探针，强制归入唯一主桶：`physics_model` / `solver_numerics` / `nn_training` / `fused_perf`，严禁拿训练调参硬修数值或物理建模 bug。
2. **分层 Pareto 反跷跷板护栏（取代裸单标量 `composite_score`）**：
   - **已达标绿区组（$\le 2.0\times$ Newton）**：只要维持 $\le 1.5\times$（或 $\le 2.0\times$ 且较历史最优回退 $\le 15\%$）即放行，避免误杀跨组突破；
   - **未达标攻坚组（$> 2.0\times$ Newton）**：严禁任一未达标组相对 incumbent 退化超过 `10%`（即比值 $\le 1.10\times$），彻底封堵 `t007` 式“压低一组却拉坏另一组 +45%”的假 Champion。
3. **关闭即晋升棘轮（Problem → Guard Ratchet）**：问题满足量化关闭条件后，其最小复现探针必须沉淀为回归测试或晋升入 L1/L2 看护集，方可将状态流转为 `promoted_to_guard`，并与 Vercel Board（`kind=problem`）和 [EXPERIMENTS.jsonl](../research/EXPERIMENTS.jsonl) 闭环联动。

---

## 6. 架构基线决策记录（ADR-001 ~ ADR-005）

| ADR | 决策项 | 正式定稿方案 | 理由 |
|---|---|---|---|
| **ADR-001** | 看护集隔离与锁卷 | `src/nedo/eval/`、`src/nedo/bench_v2/` 保持绝对锁死；HOI L2/L3 落盘于独立模块 `src/nedo/bench_hoi/` + 独立锁 `.auto/bench_hoi_lock.sha256` + 独立参考缓存 `/data/shared/ref_caches/bench_hoi_v1/` | 与正在运行的 Wave-1 autoresearch 100% 物理隔离；需要向 `bench_v2` 启用 L1 Wave-2 时再走专用 `NEDO_ALLOW_EXAM_EDIT=1` 审批提交 |
| **ADR-002** | 接触势能网格无关性 | M1 起采用**局部 Voronoi 面积 / 边长加权 $C^2$ VT+EE IPC**（暂不上完整双线性 Mortar） | 吸收 IsaacIPC 启示、显著缓解软指腹网格疏密压力偏置，同时保持与现有 Warp/DAT 核函数 100% 同构与高吞吐 |
| **ADR-003** | 动态接触入 SA-AMG 契约 | 求解器接口允许通过定长槽位传入“活跃接触边 + 局部 $3\times 3$ 接触刚度块 + ABD $12\times 12$ 接触力矩块” | 解决跨体接触力/扭矩传递盲区，同时严格维持**零族 ID、零绝对坐标、严格 $O(3)$ 等变、CUDA Graph 捕获安全** |
| **ADR-004** | 双线并行与 MVP 优先 | 线 A 立即快枪验证 `PROB-003`（切向摩擦 SPD Hessian）+ `PROB-005`（分层 Pareto 门禁）+ `PROB-002`（动态接触粗化）；线 B 同步推进 `PROB-001/004` 与 L2 4 场景 MVP | 避免“先造半年考卷、求解器停滞”陷阱，最快验证最高杠杆一阶瓶颈并端到端跑通 HOI 最小闭环 |
| **ADR-005** | 性能套组解耦 | 批并行（`B=16/64`）与 76k 60Hz 吞吐单列 **Tier-4**，先做 Phase-by-Phase 16.6ms 剖析再定 M3a/M3b 冲刺目标 | 保持 L2 物理覆盖矩阵严格正交无冗余，避免吞吐指标拍脑袋 |
