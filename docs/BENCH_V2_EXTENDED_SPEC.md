# NeDO V2 Extended Benchmark Specification (`bench_v2`)

> **Core Mission**: Build **NeDO V2** — honestly, verifiably, and dramatically better than **Original NeDO (`checkpoints/2026-12-05.pt`)**, while approaching or beating classical solvers (`BlockJacobiPCG` and `DampedNewtonCCD`) at a fraction of wall-clock cost.

---

## 1. Compatibility & Regression Floor Guarantee

Expanding `bench_v2` strictly obeys all locked evaluation invariants:

1. **Zero edits to `eval-v2` lock**: `src/nedo/eval/*` and `.auto/eval_v2_lock.sha256` remain completely untouched (`.auto/eval_lock.py --verify` passes 15/15).
2. **Bit-identical Floor 1 (`bench_v2` Core, 13 scenes)**: All 13 scenes in `UNIFIED_CORE_SCENE_IDS` (`canary_se3_free`, `canary_equilibrium`, `canary_mild_contact`, `canary_impossible_jam`, `spec_hetero_beam`, `spec_membrane_lock`, `spec_incomp_squash`, `nonlin_long_whip`, `nonlin_coupled_4way`, `cnt_bilateral_pinch`, `cnt_narrow_slide`, `cnt_rod_cross`, `time_large_dt_coupled`) retain bit-identical manifests, `spec_sha256` fingerprints, and certified reference bundles under `/data/shared/ref_caches/bench_unified/`.
3. **Isolated extended reference cache**: All new float64 certified reference trajectories and RTX 4090 classical + Original NeDO baselines are stored separately under `/data/shared/ref_caches/bench_v2_extended/`.
4. **Additive modular architecture**: All new scene generators, specialized IPC problems (`ChamferSlotClothIPCProblem`, `RodPegIPCProblem`, `TetIPCProblem`), and the ratchet scorecard live in new modules (`scenes_tier1_extra.py`, `scenes_tier2_manip.py`, `scorecard.py`), with minimal registry dispatch wiring in `manifest.py`, `reference.py`, `scenes_batch1.py`, `unified.py`, and `__init__.py`.

---

## 2. Manifest Audit & Wave Structure

Auditing `src/nedo/bench_v2/manifest.py` (31 canonical scenes) + 2 extreme stress/scale probes:

| Tier / Suite | Scene Count | Status | Scenes |
|---|---:|---|---|
| **Floor 1: Locked Core** (`--profile standard`) | 13 | Locked (`implemented=True`) | 4 Tier-0 Canaries + 9 Tier-1 Core scenes |
| **Extended Wave 1 — Tier-1 Extra** (`--profile tier1_extra`) | 4 | **Live (this expansion)** | `nonlin_buckling_strip`, `nonlin_rod_twist`, `cnt_layer_pile`, `fric_stick_slip` |
| **Extended Wave 1 — Tier-2 Manip** (`--profile manip`) | 4 | **Live (this expansion)** | `manip_sheet_insert`, `manip_cloth_pinch_lift`, `manip_cable_peg_wrap`, `manip_soft_grasp_rotate` |
| **Extended Wave 1 — Stress & Scale** (`--profile scale`) | 2 | **Live (this expansion)** | `extreme_stiff_1e8_coupled`, `scale_hires_cloth_tet_10k` |
| **Extended Wave 2 — Remaining Tier-2** | 4 | Registered (`implemented=False`) | `manip_cloth_fold_drag`, `manip_thin_scoop`, `manip_adversarial_poke`, `manip_overconstrain_jam` |
| **Tier-3 Sealed Holdout (300f Hi-Res)** | 6 | Sealed (`allow_holdout=True` only) | 6 structural extrapolation scenes (2–4× vertices, 10× stiffness, 90° rot, 300 frames) |
| **Tier-4 Real-Time 60Hz Wall-Clock** | Planned | Promoted after Wave 2 | 76k-vertex real-time 60Hz end-to-end wall-clock latency parity |

---

## 3. Physics & Contract Specification of the 10 Extended Wave-1 Scenes

Every scene enforces exact float32/float64 energy & gradient parity, `init_penetrations == 0`, and float64 `DampedNewtonCCD` reference certification (`total_penetrations == 0`, `total_tunneling == 0`, monotone energy, `max ||g||_inf <= 1e-6` or `max ||g||_{D^{-1/2}} <= 1e-7`).

### 3.1 Tier-1 Remaining Atomic Probes (4)
1. **`nonlin_buckling_strip`** (`coupled_smooth`, `dat=False`, `40f`, `105` verts): Thin clamped elastic strip compressed axially by `25%` with deterministic `1.5 mm` symmetry-breaking imperfection, driving nonlinear Euler buckling snap-through.
2. **`nonlin_rod_twist`** (`ipc_rod_ee`, `dat=True`, `40f`, `42` verts): Dual-strand codim-2 elastic cable counter-twisted by `1.0` full relative turn while axially shortened, forming a tight double-helix braid under active EE IPC contact and continuous codim-2 tunneling audit.
3. **`cnt_layer_pile`** (`ipc`, `dat=True`, `50f`, `150` verts): 6 staggered `5×5` cloth layers (`7` simultaneous IPC contact interfaces) settled under gravity (`2.0 m/s²`), compressed by a descending rigid plate (`min_total_gap = 14.8 mm`), and sheared laterally (`+50 mm`) at Coulomb friction `μ = 0.30`, with zero layer-order inversions.
4. **`fric_stick_slip`** (`ipc`, `dat=True`, `60f`, `49` verts): `7×7` cloth pad pulled tangentially between a static table and an oscillating upper plate cycling twice between tight (`1.3 d_hat`, STICK) and loose (`2.6 d_hat`, SLIP) normal IPC loads at `μ = 0.45`.

### 3.2 Tier-2 Flagship Coupled Manipulation Scenes (4)
5. **`manip_sheet_insert`** (`ipc`, `dat=True`, `120f`, `91` verts): `13×7` flexible sheet pushed at a `4.5°` entry tilt into a watertight converging chamfer funnel narrowing to a `4.8 mm` (`2.4 d_hat`) channel (`μ = 0.20`), audited against exact analytical funnel/channel wall clearance.
6. **`manip_cloth_pinch_lift`** (`ipc`, `dat=True`, `120f`, `147` verts): 3 staggered `7×7` cloth layers resting on a table overhang, pinched by opposing rigid gripper fingers (`min_gap = 8.2 mm = 4.1 d_hat`, `μ = 0.30`), lifted `+75 mm` upward and `+45 mm` laterally against gravity (`2.0 m/s²`), and held in mid-air.
7. **`manip_cable_peg_wrap`** (`ipc_rod_ee`, `dat=True`, `120f`, `45` verts): High-stretch cable (`k_stretch = 5e4`) anchored at one end and S-wrapped around 3 staggered rigid cylindrical pegs (`R = 15 mm`, `μ = 0.35`) using exact segment-vs-cylinder IPC barriers, continuous segment-cylinder CCD/DAT, and cable self-contact.
8. **`manip_soft_grasp_rotate`** (`ipc`, `dat=True`, `120f`, `125` verts): Near-incompressible volumetric Neo-Hookean cube (`4×4×4` cells, `12 cm` side, `E = 8 kPa`, `ν = 0.48`) grasped under gravity by two opposing rotating OBB rigid jaws (`10%` squeeze, `μ = 0.50`) and rotated `180°` around Z, audited for zero jaw penetration and zero inverted tetrahedra.

### 3.3 Extreme Stress & Scale Probes (2)
9. **`extreme_stiff_1e8_coupled`** (`coupled_smooth`, `dat=False`, `25f`, `115` verts): 4-way ABD + Heterogeneous Tet + Cloth + Rod coupled pendulum featuring a **`10⁸:1` Young's modulus contrast** (`10²..10¹⁰ Pa`) combined with **near-incompressible `ν = 0.499`** (`λ/μ ≈ 500`), stiff ABD orthogonality (`5e6`), and membrane-locked cloth.
10. **`scale_hires_cloth_tet_10k`** (`coupled_smooth`, `dat=False`, `15f`, `10,600` verts): High-resolution `85×85` cloth hammock (`7,225` verts) coupled via `25` interface springs to a `14×14×14`-cell volumetric heterogeneous tet block (`3,375` verts, `13,720` tets) — testing resolution generalization and wall-clock speedup parity at `>10k` nodes (`31,800` DOFs).

---

## 4. Honest Anchors & Scorecard Metrics

Every extended benchmark evaluation reports an apples-to-apples comparison across **four solvers on the exact same GPU and energy assembly**:

1. **Original NeDO** (`checkpoints/2026-12-05.pt`, label `original_nedo_2026_12_05`) — primary learned baseline anchor.
2. **NeDO V2** (candidate checkpoint).
3. **Block-Jacobi PCG** (`baseline_block_jacobi_pcg`) — classical first-order baseline.
4. **Damped Newton-CCD** (`baseline_damped_newton_ccd`) — classical second-order baseline.

### Core Scorecard Metrics (`src/nedo/bench_v2/scorecard.py`)
- **Stage-1 Hard Gate per scene**: zero NaN / explosion, strictly `0` penetrations and `0` tunneling on all IPC scenes, and closed-loop displacement ratio `disp_ratio ∈ [0.55, 1.55]`.
- **Relative Energy Gap**:
  $$\text{gap}(K) = \max\!\left(0,\; \frac{E(x_K) - E^*}{\max(E(x_0) - E^*,\, 10^{-6})}\right)$$
- **Gain vs Original NeDO**: $\text{gain}_{\text{orig}} = \frac{\max(\text{gap}_{\text{orig}}, 10^{-6})}{\max(\text{gap}_{\text{V2}}, 10^{-6})}$ (`>1.0×` means NeDO V2 improves on Original NeDO).
- **Newton-Parity Ratio**: $\text{parity}_{\text{Newton}} = \frac{\max(\text{gap}_{\text{V2}}, 10^{-6})}{\max(\text{gap}_{\text{Newton}}, 10^{-6})}$ (`<=1.0×` matches or beats iso-`K` Damped Newton-CCD).
- **Rotation Error (`rot_err_deg`)**: max SO(3) angular drift for ABD bodies and Kabsch SVD rotation drift for grasped deformable solids.
- **Speedup at Equal Accuracy**: $S_{\text{eq}} = t_{\varepsilon}(\text{baseline}) / t_{\varepsilon}(\text{NeDO V2})$ using median time-to-$\varepsilon$ (`target_eps = 1e-2`), falling back to direct wall-clock ratio whenever NeDO V2 achieves `<= 1.05×` the baseline's energy gap.

---

## 5. Dynamic Ratchet & Formal Promotion Rule

The benchmark ratchets upward automatically only when NeDO V2 provably masters the current floor:

1. **Floor 1 Target (Locked 13 Core Scenes)**:
   - Tightened gate: **13/13 Stage-1 PASS at `K=15`** (zero regressions from `K=30` ALL PASS) and continuous tracking of `K=8` Newton-parity gap.
2. **Wave 1 → Wave 2 Promotion Rule** (`evaluate_promotion_rule` in `scorecard.py`):
   Wave 2 (remaining 4 Tier-2 manipulation scenes + 300-frame Tier-3 Sealed Holdout + 76k 60Hz Tier-4 wall-clock suite) is promoted **if and only if**:
   - Floor 1 (13 core scenes) has **13/13 Stage-1 PASS at `K=15`** (no regression on locked core);
   - Extended Wave 1 achieves **`>= 90%` (`>= 9/10`) scenes passing Stage-1 hard gates** (`0` NaN, `0` IPC penetration/tunneling, `disp_ratio ∈ [0.55, 1.55]`);
   - Median group-level energy-gap reduction over **Original NeDO (`checkpoints/2026-12-05.pt`)** is **`>= 5.0×`**;
   - At least **3 of 4** active extended groups (`nonlin_lowfreq`, `contact_filter`, `friction_time`, `manip`, `stress_scale`) achieve **`<= 2.0×` Newton-Parity Ratio**.

---

## 6. CLI Usage

```bash
# Certify Float64 references + cache RTX 4090 PCG/Newton + Original NeDO baselines on extended pool:
.venv/bin/python scripts/bench.py --cluster --profile extended --build-baselines --include-original-nedo \
    --pool gpu-131:1,gpu-131:2,gpu-131:6,gpu-133:3

# Evaluate a NeDO V2 checkpoint against Original NeDO + cached classical baselines:
.venv/bin/python scripts/bench.py --cluster --profile extended --include-original-nedo \
    --ckpt /data/shared/runs/unified/u2_h050_k15_coupled_up/weights_ema_002000.pt \
    --name u2_h050_k15_coupled_up_2k \
    --pool gpu-131:1,gpu-131:2,gpu-131:6,gpu-133:3
```
