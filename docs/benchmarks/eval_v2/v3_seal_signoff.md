# NeDO V3 Final Seal & `eval-v2` Sign-Off Document

- **Seal Scope**: Zero new training, zero new architecture. Hardened `eval-v2` harness + full-trajectory re-judgment of all 9 existing V3 checkpoints at their declared `deploy_K`.
- **Immutable `eval-v2` Tag / Commit**: `eval-v2` (`ea6ce07ae2f4`)
- **Locked `eval_harness_sha`**: `2669ce655427dade` (`15/15` eval files SHA256-locked in `.auto/eval_v2_lock.sha256`)
- **Hardware**: Unloaded single 48 GB NVIDIA GeForce RTX 4090 (`gpu-130`, Driver `580.196.07`, CUDA 12.9, Warp 1.18.0, PyTorch `2.14.1+cu126`, clocks `2460 MHz`)
- **Script-Rendered Quantitative Report**: [v3_final_eval_v2_report.md](./v3_final_eval_v2_report.md) (generated directly from [eval_v2_results.jsonl](./eval_v2_results.jsonl) and [noise_floor.json](./noise_floor.json))
- **Reference Convergence Certificates**: [ref_certificates_manifest.json](./ref_certificates_manifest.json) (`28/28` coupled Dev+Holdout `CERTIFIED` + `11/11` float64 Newton-PCG Tet truth; zero learned-model `ref` fallbacks)
- **Visual Archive & Manifest**: [vis/vis_manifest.json](./vis/vis_manifest.json) (`.rrd` archives archived at `/data/shared/runs/v3_auto/eval_v2_v3_seal/vis/` on cluster; ref-ghost PNG sheets & blind A/B sheets bundled in [vis/](./vis/))

---

## 1. Pre-Flight Harness Self-Checks (All Green)

| Check | Status | Key Evidence |
|---|---|---|
| Single Assembly Path (AST) | ✅ PASS | Zero direct imports of `cloth_block_hessian6` / `add_contact_hessian6` / `eval_batched_tet_packed` in any evaluator; all Cloth/Tet/contact Hessians route through `Solver.compute_block_hessian` |
| 4-Family + Contact FD Checks | ✅ PASS | RTX 4090 FD relative errors: `cloth_contact` `contact_hess_rel_err=1.44e-6`, `tet_contact` `max_hess_rel_err=1.69e-5` (confirms `add_contact_hessian6` = `8000.0`), `abd` `1.12e-10`, `rod` `1.09e-4`, `coupled` `2.01e-5` |
| Classical Ref Certificates | ✅ PASS | `28/28` coupled scenes (`20` Dev + `8` Sealed Holdout) `CERTIFIED` (`mono=1.00`, terminal Newton step `dx95 = 1.1e-6 .. 9.0e-4 m`) |
| 3/3 Canary Fake Solvers | ✅ PASS | Certified `ref` PASSES (`0` failures); Canary 1 Frozen REJECTED (`dynamic_activity:disp_ratio_key_min=0.150`), Canary 2 Drifting REJECTED (`conservation:lin_mom_free_drift=0.152`, `ang_mom_drift=0.282`, `rot_err=18.3°`), Canary 3 Pancake Inversion REJECTED (`geometric_legality:inv_tet_frac_peak=1.000`, `7` frames) |
| Exam Split & Holdout | ✅ PASS | `squishy_ball_dt60_300f` demoted to `squishy_ball_dt60_stress_no_explode` (`category="stress_no_explode"`); physical `squishy_ball_dt300_dat_phys_300f` (`dt=1/300, dat=True`) added; `8`-scene sealed holdout (`holdout_coupled.py`) unlocked once for freeze |
| Noise Floor Calibration | ✅ PASS | `V3_Champion@15` 3× unloaded GPU 0 repeats: `[5.751, 5.485, 5.513] ms` → mean `5.583 ms`, std `0.146 ms`, **`~TIE` band = `±5.23%`** |

---

## 2. Errata for Historical `.auto/autoresearch.md` (Legacy `v1` Report)

Every discrepancy below was confirmed against `autoresearch.jsonl` and re-measured under locked `eval-v2` (citing `eval_v2_results.jsonl` row IDs `L1–L9`):

1. **False "Zero-Regression Balanced Frontier" claim on `V3_Champion` (`L7`)**:
   - Legacy `v1` claimed `V3_Champion` had zero single-family regression vs `v2_w128`. In reality, even in `v1` its `Tet` regressed `+32.1%` (`0.0249 → 0.0329`) and its `rod+cloth` regressed **`7.84×`** vs parent `R3B_4k` (`0.087 → 0.682`).
   - Under `eval-v2`, `V3_Champion` (`L7`) regresses single-family `Tet` by **`2.31×`** (`0.0159 → 0.0368`) and `Rod` by **`1.18×`** (`0.0070 → 0.0083`) vs `v2_w128` (`L1`), regresses Coupled Dev `relE_safe` by **`1.20×`** vs parent `R3B_4k` (`L6`: `0.1874 → 0.2241`), regresses Holdout (`0.1211 → 0.1419`), and re-introduces **6 frames of tet inversion** (`inv_tet_frac_peak = 0.0340` vs `0.0000` on `R3B_4k`).
2. **Cherry-picked `929×` headline ratio**:
   - `929×` compared `R3B_4k` only against `v2_w128` (which had zero coupled training and 3/20 explosions).
   - Under `eval-v2` 3-baseline reporting (`L6`), `R3B_4k@15` (`0.1874`) is **`452.1×`** vs historical anchor `v2_w128` (`L1`: `84.70`), **`201.4×`** vs same-base control `D0_6k_w128` (`L2`: `37.74`), and **`1.23×`** vs direct parent `R3_ctrl` (`L5`: `0.2303`).
3. **Cross-`K` mismatched single-family guards on `R4C_4k` (`L8`) and `R5_2k` (`L9`)**:
   - Legacy `v1` reported speed and coupled OOD at `K=8` (`R4C_4k`) / `K=6` (`R5_2k`) while pasting 30-scene single-family guards measured at `K=15`.
   - Evaluated at strict `deploy_K` under `eval-v2`: `R4C_4k@8` (`L8`) degrades single-family `Tet 4.31× / ABD 1.82× / Rod 6.84×`; `R5_2k@6` (`L9`) degrades single-family `Tet 7.00× / ABD 2.28× / Rod 6.14×`.
4. **Spurious "`-14%` E2E speedup" claim on `R3B_4k` (`L6`)**:
   - Legacy `autoresearch.md` transcribed `v2_w128` as `6.45 ms` (vs `5.319 ms` in `autoresearch.jsonl`) and claimed `R3B_4k` (`5.56 ms`) was `-14%` faster due to fewer DAT refreshes.
   - On unloaded GPU 0 (`eval-v2` Table 6), `R3B_4k` (`P50=5.42 ms`), `V3_Champion` (`5.46 ms`), `R1_4k` (`5.36 ms`), `R2C_3k` (`5.38 ms`), and `D0_6k_w128` (`5.37 ms`) are all **`~TIE` (`-0.2%` to `+1.6%`, inside the `±5.23%` noise floor)** with identical `1.60` refreshes/frame.
   - *(Note on Table 6 `overhead_ms`)*: `phys_grad_hess_ms` and `collision_dat_ms` in `benchmark_e2e_10k` are eager Python-loop component measurements while `e2e_mean/P50` are CUDA-Graph captured times, so negative `overhead_ms` (`-9.4 ms` at `K=15`) reflects CUDA-Graph launch overhead elimination rather than negative runtime.
5. **Copy-paste multiplier mix-ups & sparse-probe blind spots**:
   - Mixed `3.8×` (`R4B` `rod+cloth`) / `4.6×` (`R3B` `rod+cloth`) / `1.30×` (`R3_ctrl` vs `R2C`) notes and `{0, 12, 24}` sparse probes masked frame-by-frame rotational freezing in `4way` and rigid-rod lag in `parachute`.

---

## 3. Re-Grading of V3 Core Hypotheses

### A. 数据收益 (Verified Data Gain)
- **Same-Graph Coupled Training (`CoupledFamilyAdapter`: `D0_6k_w128` `L2` → `R1_4k` `L3`)**: **CONFIRMED (dominant V3 driver, generalizes to sealed holdout).** Cuts Dev `relE_safe` GM **`157.2×`** (`37.74 → 0.2401`), Holdout `relE_safe` GM **`2521×`** (`381.72 → 0.1514`), eliminates all coupled explosions (`2/20 → 0/20` dev, `1/8 → 0/8` holdout vs `v2`), eliminates tet inversions (`0.625 → 0.000`), and reaches `13/13` physical + `1/1` stress 300-frame survival at `~TIE` latency (`5.36 vs 5.37 ms`).
- **48 GB Multi-Family Control Recipe (`v2_w128` `L1` → `D0_6k_w128` `L2`)**: **MIXED.** Improved rollout survival (`10/13 → 12/13`) and stabilized 10k cloth E2E (`7.41 → 5.37 ms`), **but** introduced a `2.33×` single-family `Tet` regression (`0.0159 → 0.0371`) and `2.70×` `Rod` regression (`0.0070 → 0.0190`) inherited by all downstream V3 runs.

### B. 算法收益 (Verified Algorithmic Gain)
- **Coarse Propagation Depth `cd=4 → cd=6` (`R2C_3k` `L4` → `R3_ctrl` `L5`, +0 params)**: **CONFIRMED.** Improves Dev `relE_safe` GM `1.28×` (`0.2955 → 0.2303`, worst `5.995 → 2.165`), Holdout `1.34×` (`0.1812 → 0.1350`), lifts `4way disp_ratio_key` (`0.09 → 0.20`), cuts `abd_ortho_peak` `2.0×` (`1.15 → 0.57`), and eliminates `R2C`'s tet inversions (`4 → 0` frames). Latency cost: `+7.1%` P50 (`5.38 → 5.76 ms`).
- **Zero-Scatter Spectral FiLM + Interface Features (`R3_ctrl` `L5` → `R3B_4k` `L6`, +9k params)**: **CONFIRMED (best V3 model on both Dev and Holdout).** Improves Dev `relE_safe` GM `1.23×` (`0.2303 → 0.1874`, worst `2.165 → 1.725`), Holdout `1.11×` (`0.1350 → 0.1211`, worst `2.286 → 1.235`), recovers single-family `ABD` (`0.1995`, `1.20×` better than `v2_w128`) and `Rod` (`0.0077`, parity with `v2_w128`), keeps `0` tet inversion frames on Dev+Holdout, and runs at `~TIE` latency vs `D0` (`5.42 vs 5.37 ms`, `+0.9%`).
- **Short-K Compression (`R4C_4k@8` `L8`, `R5_2k@6` `L9`)**: **CONFIRMED LATENCY GAIN (`1.57×` / `2.25×` faster P50), SEVERE ACCURACY/LEGALITY COST.** Both survive `13/13` physical + `1/1` stress 300f rollouts at `3.42 ms` / `2.39 ms`, but suffer `4.3×–7.0×` single-family Tet/Rod degradation, `16–21` frames of tet inversion (`inv_tet_frac_peak = 0.104–0.160`), and deeper `4way` / zero-g freezing.

### C. 噪声或伪结论 (Noise / Spurious / Overstated)
- **"`R3B_4k` is `-14%` faster than `v2_w128` via fewer DAT refreshes" (`NOISE / SPURIOUS`)**: Within `±5.23%` calibrated noise floor against `D0_6k_w128` (`+0.9%`, `~TIE`), identical `1.60` refreshes/frame.
- **"`V3_Champion` (`L7`) beats `R3B_4k` (`L6`) as a zero-regression balanced champion" (`FALSIFIED`)**: Strictly dominated by `R3B_4k` on Coupled Dev (`1.20×` worse), Holdout (`1.17×` worse), single-family Tet (`0.0368 vs 0.0334`) & Rod (`0.0083 vs 0.0077`), CoM error (`1053 vs 817 mm`), and tet legality (`6` inverted frames vs `0`).
- **"Curvature preconditioning $\alpha=0.25$ (`R2C_3k` `L4`) improves coupled accuracy over `R1_4k` (`L3`)" (`MIXED / TRADEOFF`)**: Standalone `R2C_3k` improves single-family Cloth/ABD (`0.0024` / `0.2022`) but worsens Coupled Dev (`1.23×`) & Holdout (`1.20×`) vs `R1_4k`.

### D. 遗留物理缺口 (Verified Physics Gaps — Direct V4 Charter)
**0/9 V3 checkpoints pass the full `eval-v2` physical gate.** Visual ref-ghost sheets and quantitative tables jointly pinpoint 5 concrete physical gaps for V4:
1. **Stiff Articulated 6-DOF Rotational Freezing (`4way` & `abd+tet`)**: `disp_ratio_key_min = 0.02–0.20`, `rot_err_max_deg = 153°–178°` across ALL V3 models (confirmed visually in [coupled_4way_extreme_stiff_dt30_sheet.png](./vis/coupled_4way_extreme_stiff_dt30_sheet.png) and [holdout_4way_double_arm_dt60_sheet.png](./vis/holdout_4way_double_arm_dt60_sheet.png)). Directly motivates **6-DOF rigid/rotational near-nullspace coarse prolongation in `coarsening.py`** and/or **outer Krylov/Anderson acceleration** in V4!
2. **Stiff Rod Suspension Locking (`parachute`)**: Rods remain rigidly vertical instead of swinging inward (`disp_ratio = 0.42–0.50` at frames 18–30; confirmed in [coupled_rod_cloth_parachute_dt60_sheet.png](./vis/coupled_rod_cloth_parachute_dt60_sheet.png)).
3. **Zero-Gravity Free-Body Lag & Momentum Drift (`holdout_abd_tet_zerog_free_dt60`)**: Visible ~8% lag at `K=15` and ~30% lag at `K=6/8` ([holdout_abd_tet_zerog_free_dt60_sheet.png](./vis/holdout_abd_tet_zerog_free_dt60_sheet.png)); worst-scene `ΔP_free = 0.25–1.02 m/s` at `K=15`.
4. **Contact Penetration & Impact Inversion**: Worst coupled ground-impact penetration is `47–92 mm` (threshold `12 mm`); `V3_Champion`, `R4C@8`, `R5@6` suffer `6–21` frames of tet inversion.
5. **Single-Family Tet Regression (`2.10×–2.31×` at `K=15`, `4.31×–7.00×` at `K=6/8`)**: Inherited from `D0` training mix; must be explicitly guarded in V4.

---

## 4. Visual Audit & Blind A/B VLM Veto Log (Pending Final Human Sign-Off)

All 5 visual scenes were exported with certified classical `ref` (zero learned fallback), translucent grey `ref` ghost overlays, physics-event frame extraction (`t_peak_vel`, `t_impact`, `t_max_err`, `t_end`), synchronized curves, `vis_manifest.json`, and blind A/B packets:

| Scene | Ref-Ghost Sheet | Blind A/B Pair | Visual / Veto Verdict | Observable Geometric Evidence |
|---|---|---|---|---|
| `coupled_4way_extreme_stiff_dt30` | [sheet](./vis/coupled_4way_extreme_stiff_dt30_sheet.png) | [blind_AB](./vis/coupled_4way_extreme_stiff_dt30_blind_AB.png) (`R3B_4k` vs `V3_Champion`) | 🔴 `FLAG` (`NEEDS_HUMAN_REVIEW`) | Frame 18 & 25: both models freeze ABD boom near horizontal (`disp_ratio ~ 0.15–0.22`) while grey `ref` ghost swings `>90°` downward (`q1_motion_lag=true`) |
| `coupled_abd_cloth_clamp_dt30` | [sheet](./vis/coupled_abd_cloth_clamp_dt30_sheet.png) | [blind_AB](./vis/coupled_abd_cloth_clamp_dt30_blind_AB.png) (`R3B_4k` vs `R4C_4k`) | ⚠️ `PASS_PENDING_HUMAN_SIGN_OFF` (for `R3B/R4C`); 🔴 `FLAG` on `R5_2k` | Frame 25: `R3B_4k` & `R4C_4k` align closely with grey `ref` ghost (`disp_ratio ~ 0.98–1.01`); `R5_2k (K=6)` visibly stalls ~16% short (`disp_ratio = 0.84`) |
| `coupled_rod_cloth_parachute_dt60` | [sheet](./vis/coupled_rod_cloth_parachute_dt60_sheet.png) | [blind_AB](./vis/coupled_rod_cloth_parachute_dt60_blind_AB.png) (`R3B_4k` vs `V3_Champion`) | 🔴 `FLAG` (`NEEDS_HUMAN_REVIEW`) | Frame 30: all 5 V3 models keep 4 stiff corner cables overly vertical above grey `ref` ghost (`disp_ratio ~ 0.50`, `q1_motion_lag=true`, `q2_cable_inward_collapse=true`) |
| `holdout_abd_tet_zerog_free_dt60` | [sheet](./vis/holdout_abd_tet_zerog_free_dt60_sheet.png) | [blind_AB](./vis/holdout_abd_tet_zerog_free_dt60_blind_AB.png) (`R3B_4k` vs `R4C_4k`) | ⚠️ `R3B_4k` mild lag (~8%); 🔴 `FLAG` on `R4C_4k` / `R5_2k` | Frame 15 & 30: `R4C_4k (K=8)` and `R5_2k (K=6)` visibly drop/lag ~30% behind translating grey `ref` ghost (`disp_ratio = 0.70`, `pos_nrmse = 0.40–0.55`) |
| `holdout_4way_double_arm_dt60` | [sheet](./vis/holdout_4way_double_arm_dt60_sheet.png) | [blind_AB](./vis/holdout_4way_double_arm_dt60_blind_AB.png) (`R3B_4k` vs `V3_Champion`) | 🔴 `FLAG` (`NEEDS_HUMAN_REVIEW`) | Frame 18 & 30: double-jointed rigid arm freezes near rest (`disp_ratio ~ 0.25–0.30`) while grey `ref` ghost swings past vertical (`q1_motion_lag=true`) |

### V3 Seal Baseline Recommendation
- **Recommended V3 Ground-Truth Baseline Anchor for V4**: **`R3B_4k@15`** (`e82e210ec881`, `nedo-foundation-v3-w128-cd6-if-film-coupled-champion.pt`), NOT `V3_Champion`, as `R3B_4k` leads on Dev `relE_safe` (`0.1874`), Holdout `relE_safe` (`0.1211`), zero coupled tet inversions (`0` frames), single-family ABD (`0.1995`) & Rod (`0.0077`), and `~TIE` latency (`5.42 ms` P50).
- **Status**: `promote_champion = false` (V3 is sealed as an honest **baseline with documented physical gaps** — 0/9 models clear `eval-v2` full physical gates — ready for a fresh V4 branch targeting 6-DOF coarse nullspace / outer acceleration).
