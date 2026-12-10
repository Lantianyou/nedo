# NeDO Foundation V2 → V3 Autoresearch Lab Notebook (Final Locked State)

> [!WARNING]
> **SUPERSEDED BY `eval-v2` V3 FINAL SEAL (`tag: v3-final-baseline`, `eval_harness_sha: 2669ce655427dade`)**
> The legacy `v1` table below contained manual transcription drift and `v1` evaluation blind spots (sparse `{0,12,24}` probes, cross-`K` mismatched guards on `R4C`/`R5`, cherry-picked `929×` single-baseline ratio, uncalibrated `-14%` latency claim, and an erroneous "Zero-Regression" claim on `V3_Champion` that hid `+32%` Tet and `7.8×` `rod+cloth` regressions).
>
> **Authoritative ground-truth V3 numbers (script-rendered, zero manual transcription)**:
> - Quantitative report (9 checkpoints at strict `deploy_K`, 3-baseline ratios, 20 Dev + 8 Sealed Holdout + 30 Single-Family + 300f Rollout, `±5.23%` calibrated noise floor): `docs/benchmarks/eval_v2/v3_final_eval_v2_report.md`
> - Full errata, hypothesis re-grading (`数据收益 / 算法收益 / 噪声或伪结论 / 遗留物理缺口`), and visual ref-ghost audit: `docs/benchmarks/eval_v2/v3_seal_signoff.md`
> - Key headline corrections:
>   1. **Best V3 checkpoint is `R3B_4k@15`** (`Dev relE_safe GM = 0.1874`, `Holdout = 0.1211`, `452.1×` vs `v2_w128`, `201.4×` vs `D0_6k_w128`, `1.23×` vs parent `R3_ctrl`, `P50 = 5.42 ms` = `~TIE (+0.9%)` vs `D0`), **NOT `V3_Champion`** (which regressed Dev `1.20×`, Holdout `1.17×`, single-family Tet `2.31×` vs `v2_w128`, and re-introduced `6` tet inversion frames).
>   2. **0/9 V3 checkpoints pass the full `eval-v2` physical gate**: all 9 eliminate explosions (`0/28` coupled, `13/13` physical 300f rollout), but all exhibit stiff articulated 6-DOF freezing (`4way` `disp_ratio_key = 0.02–0.20`), stiff rod locking (`parachute` `disp_ratio ~ 0.50`), and `47–92 mm` worst contact penetration — establishing the exact V4 engineering target.

---

## Legacy v1 Scaling Ladder (Historical Archive — Do Not Cite Without `eval-v2` Errata)

## Hardware & Environment
- **Cluster**: 24 × **48 GB NVIDIA GeForce RTX 4090** (`gpu-130`, `gpu-131`, `gpu-133`; driver `580.196.07`, CUDA 12.9, Warp 1.18.0, Triton 3.8.0, PyTorch 2.14.1+cu126).
- **Codebase Commit**: `c91a227` on branch `autoresearch/v3-scaling` (`main` untouched at `ad5ff77`). All `.auto/checks.sh` checks (`ruff check`, `ty check`, 21/21 core tests) + 51/51 V3 feature tests (`interface_film`, `coupled_training`, `lagged_hessian`, `iter_budgets`) PASS.
- **Locked Pareto Frontier Checkpoints**: `/data/shared/nedo-v3/checkpoints/v3_frontier/` (with `SHA256SUMS.txt`).

---

## Final Scaling Ladder (Apples-to-Apples Unloaded 48 GB RTX 4090 `IterationGraph` E2E Timing)

All E2E timings (`e2e_10k` / `nn`) measured sequentially on a single completely unloaded 48 GB RTX 4090 (`gpu-133` GPU 0, 30 timed frames, 10k-vert Cloth+DAT/IPC). Rollout survival includes the mandatory official 76,309-vert `squishy_ball_dt60_300f` (13 scenes total). Single-family guards are 30-scene 4-family `nedo eval suite` (`GM(max(|relE|, 1e-6))`, `0/30` explosions required).

| Rung / Model | Params | K | Quiet `e2e_10k` (`nn`) | `coupled_ood_gm` (Expl) | `rollout_300f` (`sq`) | `abd+cl / rod+cl / 4way` | 30-Scene Guard (Cloth / Tet / ABD / Rod, Expl) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| **R0: `pr8_w96`** | 232k | 15 | `3.04 ms` (`1.79`) | `96.90` (`0/20`) | `11/13` (`1`) | `31.2 / 1075 / 7721` | — | Anchor |
| **R0: `v2_w128`** | 410k | 15 | `6.45 ms` (`3.59`) | `220.98` (`3/20`) | `10/13` (`1`) | `656987 / 12.6 / 23779` | `0.0106 / 0.0249 / 0.2528 / 0.0058` (`0/30`) | Anchor |
| **R0: `v2_w192`** | 909k | 15 | `9.13 ms` (`7.23`) | `20.87` (`3/20`) | `11/13` (`1`) | `18.4 / 2.06 / 23942` | `0.0117 / 0.0237 / 0.3096 / 0.0077` (`0/30`) | Anchor |
| **R0: `v2_w192`** | 909k | 8 | `5.45 ms` (`3.89`) | `15.81` (`2/20`) | `10/13` (**`0`**) | `26.1 / 8.13 / 1565` | — | Fails `sq`! |
| **R0.5: `D0_6k_w128`** (48GB control, no coupled) | 410k | 15 | `5.28 ms` (`3.53`) | `22.14` (`0/20`) | `12/13` (`1`) | `79.9 / 1.13 / 83048` | `0.0121 / 0.0321 / 0.2383 / 0.0172` (`0/30`) | Control |
| **R1: `R1_4k_global`** (+`CoupledFamilyAdapter`) | 410k | 15 | `5.30 ms` (`3.53`) | **`0.2860`** (`0/20`) | **`13/13`** (`1`) | `0.158 / 0.099 / 0.331` | `0.0148 / 0.0320 / 0.3020 / 0.0116` (`0/30`) | **KEEP (772×)** |
| R2A: `R2A_4k_subdomain` | 410k | 15 | `5.97 ms` (`3.36`) | `0.5692` (`0/20`) | `13/13` (`1`) | `0.730 / 0.775 / 0.197` | `0.0176 / 0.0297 / 0.2684 / 0.0142` (`0/30`) | **DISCARD** |
| R2B: `R2B_4k_h050` ($\alpha=0.50$) | 410k | 15 | `5.12–6.22 ms` | `0.4309` (`0/20`) | `13/13` (`1`) | `0.360 / 0.711 / 0.208` | `0.0077 / 0.0381 / 0.2732 / 0.0335` (`0/30`) | Superseded |
| **R2C: `R2C_3k_h025`** ($\alpha=0.25$) | 410k | 15 | `5.61 ms` (`3.54`) | **`0.3634`** (`0/20`) | **`13/13`** (`1`) | `0.165 / 0.392 / 0.233` | `0.0091 / 0.0362 / 0.2179 / 0.0125` (`0/30`) | **KEEP (R2 Winner)** |
| **R3/4B: `R3_ctrl`** (`cd=6, h025`) | 410k | 15 | `5.71 ms` (`3.92`) | **`0.2804`** (`0/20`) | **`13/13`** (`1`) | `0.110 / 0.399 / 0.223` | `0.0018 / 0.0411 / 0.2937 / 0.0060` (`0/30`) | **KEEP (`cd=6`)** |
| R3A: `R3A_if` (`+IF` only) | 410k | 15 | `5.46 ms` (`4.01`) | `0.3311` (`0/20`) | `13/13` (`1`) | `0.178 / 0.431 / 0.272` | `0.0042 / 0.0413 / 0.2946 / 0.0262` (`0/30`) | **DISCARD** |
| **R3B: `R3B_4k_if_film`** (`cd=6, IF+FiLM, h025`) | **419k** | **15** | **`5.56 ms`** (`3.70`) | **`0.2379`** (`0/20`) | **`13/13`** (`1`) | `0.152 /` **`0.087`** `/ 0.217` | **`0.0045 / 0.0299 / 0.2862 / 0.0034`** (`0/30`) | **FRONTIER (Coupled #1)** |
| **R6: `V3_Champion`** (`R3B` Stage-2 guard polish) | **419k** | **15** | **`5.41 ms`** (`3.70`) | **`0.3046`** (`0/20`) | **`13/13`** (`1`) | **`0.109`** `/ 0.682 / 0.224` | **`0.0040 / 0.0329 / 0.2114 / 0.0051`** (`0/30`) | **FRONTIER (Balanced #1)** |
| **R4C: `R4C_4k_cd8`** (`cd=8, h025`) | **410k** | **8** | **`3.67 ms`** (`2.29`) | **`0.6498`** (`0/20`) | **`13/13`** (`1`) | `0.522 / 2.43 / 0.751` | *(K=15: 0.0024/0.0541/0.3005/0.0184)* | **FRONTIER (~3.7ms #1)** |
| **R5: `R5_2k_shortK`** (2-stage `4,6,8,12`) | **410k** | **6** | **`2.92 ms`** (`1.41`) | **`1.4831`** (`0/20`) | **`13/13`** (`1`) | `3.93 / 7.23 / 0.907` | *(K=15: 0.0174/0.0424/0.2511/0.0166)* | **FRONTIER (<3ms #1)** |
| R4A: `R4A_3k_w192_cd4` | 909k | 15 | `9.39 ms` (`7.42`) | `0.5057` (`0/20`) | `13/13` (`1`) | `0.275 / 0.779 / 0.307` | `0.0079 / 0.0423 / 0.2480 / 0.0142` (`0/30`) | **FALSIFIED** |
| R4D: `R4D_4k_w192_cd6_if_film` | 923k | 15 | `8.45 ms` (`6.66`) | `0.3958` (`0/20`) | OOM/Expl | `0.093 / 1.014 / 0.291` | `0.0039 / 0.0640 / 0.3132 / 0.0107` (`0/30`) | **FALSIFIED (2×)** |

---

## Verified Causal Mechanisms (Why It Works)
1. **76k `squishy_ball_dt60` Explosion Root Cause**: Legacy `1ba1b21` omitted `add_contact_hessian6` for volumetric tet models; adding it restores 300/300 survival (`max_e99 = 1.64` vs `17.4` explosion). Mandatory inclusion in `nedo eval gate` caught `v2_w192 @ K=6/8` failing `squishy_ball`.
2. **Same-Graph Coupled Training (`CoupledFamilyAdapter`, 772× gain at +0.00 ms)**: Directly eliminates global RMS / stiffness-span distribution shift across `10^5×` rigid-soft interfaces, taking `coupled_ood_gm` `220.98 → 0.2860` and `rollout_300f` `10/13 → 13/13` (`0.0–0.3 mm` drift vs `6,749 mm`).
3. **Curvature-Preconditioned Backward Loss $H_i^{-\alpha} g_i$ ($\alpha = 0.25$ Sweet Spot)**: Tempers $10^5\times$ stiffness gradients by $18\times$, eliminating late `abd_vs_coupled = -0.521` conflict and recovering best-ever ABD (`0.2179`) without over-damping stiff interface forces (`α=0.50`) or breaking orthogonality (`subdomain`).
4. **Multigrid Propagation Depth Law ($K \times \text{cd} \approx 64\text{–}90$ hops, +0 params)**: Same-graph coupling is bottlenecked by global force-equilibrium propagation across coarse graphs, not local MLP width. At `K=15`, `cd=6` (`90` hops) beats `cd=4` (`60` hops) by `1.30×` (`0.280 vs 0.363`) while `cd=8` (`120` hops) slightly over-smooths; at `K=8`, `cd=8` (`64` hops) shines (`0.650 @ 3.67 ms`) even without short-K training!
5. **Zero-Scatter Spectral FiLM (`R3B`, +0.00 ms Triton Fused)**: Additive interface features alone (`R3A`) fail (`0.331 vs 0.280`) because additive input biases cannot multiplicatively rescale Newton steps across $10^5\times$ stiffness jumps. Multiplicative per-vertex Spectral FiLM (`(1+γ)⊙h+β`) flips step-1000 `cloth_vs_coupled` from `-0.666 → +0.263`, slashes `rod+cloth` **4.6×** (`0.399 → 0.087`), sets the all-time coupled OOD record (**`0.2379`, 929× better than V2**), sets all-time single-family Rod (`0.0034`), AND runs **-14% faster end-to-end** than V2 `w128` (`5.56 vs 6.45 ms`) due to fewer mid-iteration DAT refreshes!
6. **Two-Stage Short-K Curriculum**: Converging the coupled equilibrium manifold at `K=10,15,25` first, then compressing to `K=4,6,8,12` (`R5_2k`) is **1.91× more accurate** at `K=8` than 1-stage short-K training from V2 (`R5A`), unlocking `<3.0 ms` (`2.92 ms @ K=6`, faster than PR#8 `w96 @ K=15` with `13/13` survival and `65×` better coupled OOD).

## Explicitly Falsified / Discarded Hypotheses
1. **Lagged Hessian (`hessian_interval M>1` via `wp.capture_if`) on 10k Cloth 4090 (`FALSIFIED`)**: Inside CUDA Graph on RTX 4090, 15 iters of Warp Cloth Hessian take only `~0.36 ms` total GPU time (`~5 ms` eager was 93% launch overhead); `wp.capture_if` dispatch cancels savings (`<4%` max on `w192`, slower on `w128`). Saves `-6.9%` on 76k volumetric Tet (`30.03 → 27.95 ms`).
2. **Dense Width Scaling `w128 → w192` (`DOUBLE-FALSIFIED`)**: Strictly dominated at BOTH `cd=4` (`R4A: 0.506 vs 0.431`, `+60%` latency) AND `cd=6 + IF + FiLM` (`R4D: 0.396 vs 0.238`, `+52%` latency, `2.1×` worse Tet, `3.1×` worse Rod, contact hash instability on 300f rollout).
3. **Binary Subdomain Backward Equalization (`R2A`, `DISCARDED`)**: 2.0× worse coupled OOD (`0.569 vs 0.286`), 4.6× worse `abd+cloth`.
4. **Additive Interface Features Without Spectral FiLM (`R3A`, `DISCARDED`)**: Slightly worse coupled OOD (`0.331 vs 0.280`) and Rod (`0.026 vs 0.006`).
5. **1-Stage Direct Short-K Training (`R5A`, `DISCARDED`)**: 1.91× worse at `K=8` (`1.540 vs 0.807`) than 2-stage compression.


---

## V4 Phase 0 Diagnosis (`v4/capability-ratchet`, base `v3-final-baseline` `642d5ee`)

### 0.1 Environment & Baseline Verification
- **Branch / Base**: `v4/capability-ratchet` branched cleanly from `v3-final-baseline` (`642d5ee`); `.auto/checks.sh` **6/6 PASS** (`ruff`, `ty`, 15/15 SHA256 eval lock `2669ce655427dade`, 8/8 integrity/FD tests, 3/3 Canaries, 21/21 core tests).
- **Cluster Capacity**: 24/24 × 48 GB RTX 4090 idle (`gpu-130`: 8, `gpu-131`: 8, `gpu-133`: 8). **Allocation policy**: `gpu-133` GPU 0 reserved exclusively for unloaded E2E benchmarking & Dev evaluation; training lanes run on `gpu-130` (GPUs 0–3, 4–7), `gpu-131` (GPUs 0–3, 4–7), and `gpu-133` (GPUs 1–4).
- **Authoritative Baseline**: `R3B_4k@15` (`nedo-foundation-v3-w128-cd6-if-film-coupled-champion.pt`, `e82e210ec881`) — Dev `relE_safe` `0.1874 / 1.725`, 11 Dev gate failures, SF Guard `Cloth 0.0051 / Tet 0.0334 (RED 2.10×) / ABD 0.1995 / Rod 0.0077`, Rollout `13/13` Phys / `1/1` Stress, `0` inv tet frames, E2E `5.42 / 5.45 ms` (`~TIE +0.9%` vs `D0`).

### 0.2 Multi-Axis K-Scaling Diagnostic (`scripts/diag_v4_axes.py` on `R3B_4k`, Dev + Synthetic Zero-G ONLY — Zero Holdout)

| Scene (Dev / Synth) | `K=15` (`relE / dispK / rot° / pen`) | `K=30` | `K=60` | `||dx||_∞` (`15→60`) | `ρ_iter` (`15→60`) | `mono` / `incE` | Diagnosis |
|---|---|---|---|---|---|---|---|
| `coupled_4way_extreme_stiff_dt30` | `+0.818 / 0.283 / 103.7° / 0` | `+0.635 / 0.522 / 95.8° / 0` | `+0.268 / 0.925 / 79.2° / 0` | `7.9e-5 → 3.6e-5` | `0.955 → 0.978` | `0.92 / 0.00` | **Severe slow convergence** (`ρ≈0.96–0.98`); `dispK` climbs steadily (`0.28→0.93`) yet `rot_err` still `79.2°` at `K=60` |
| `coupled_abd_cloth_pendulum_dt60` | `+0.552 / 0.295 / 162.0° / 0` | `+0.327 / 0.552 / 160.5° / 0` | `+0.138 / 0.664 / 152.0° / 0` | `5.2e-5 → 2.4e-5` | `0.955 → 0.983` | `0.88 / 0.00` | **Near-plateau rotational lock** (`162°→152°` over 4× `K`, `ρ=0.983`) |
| `coupled_abd_tet_core_skin_dt30` | `+0.942 / 0.275 / 129.9° / 0` | `+0.713 / 0.813 / 114.6° / 0` | `+0.405 / 1.240 / 101.0° / 0` | `6.6e-5 → 2.3e-5` | `0.942 → 0.955` | `0.74 / 0.04` | **Slow rotational convergence + non-monotone** (`mono=0.74` at `K=15`) |
| `coupled_rod_cloth_parachute_dt60` | `+0.486 / 0.477 / 0° / 0` | `-0.054 / 0.701 / 0° / 0` | `-0.158 / 1.072 / 0° / 0` | `1.6e-5 → 2.5e-6` | `0.945 → 0.949` | `0.79→0.96 / 0.03→0` | **Pure slow convergence (NOT plateau locked)**: `dispK` rises linearly `0.477 → 0.701 → 1.072` |
| `coupled_abd_cloth_mass1000x_dt60` | `+1.277 / 1.00 / 34.8° / 0` | `+5.027 / 1.00 / 19.2° / 0` | `+0.0001 / 1.00 / 0.2° / 0` | `2.3e-5 → 5.6e-8` | `0.957 → 0.982` | `0.86→1.00 / 0.20→0` | **Non-monotone overshoot at `K=15/30`** (`incE=20%`), resolves completely at `K=60` (`0.2°`) |
| `coupled_abd_tet_2link_dt60` | `-0.024 / 2.483 / 60.1° / 0` | `-0.461 / 3.006 / 81.0° / 0` | `-1.423 / 2.924 / 102.7° / 0` | `2.8e-4 → 7.4e-5` | `0.958 → 0.975` | `0.84 / 0.00` | **Non-monotone / unstable rotational scaling** (`rot_err` worsens `60°→103°` with `K`) |
| `coupled_abd_tet_drop_impact_dt60` | `+0.774 / 3.22 / 9.5° / 57.4mm` | `+0.186 / 1.28 / 8.2° / 37.8mm` | `+0.054 / 1.10 / 8.0° / 32.9mm` | `1.2e-4 → 2.8e-6` | `0.937 → 0.979` | `0.91→0.98 / 0.13→0` | **Penetration shrinks `57→33 mm` with `K`, still `>12 mm`** (slow convergence on contact barrier) |
| `coupled_4way_ground_drop_dt60` | `+0.110 / 0.686 / 103.1° / 44.6mm` | `+0.036 / 0.798 / 85.0° / 65.5mm` | `+0.006 / 0.962 / 56.1° / 55.4mm` | `4.9e-4 → 8.3e-5` | `0.911 → 0.937` | `0.90→0.97 / 0.00` | **Combined slow rotational convergence + `45–65 mm` penetration** |
| `synth_zerog_abd_tet_spin_dt60` | `+0.003 / 0.965 / 5.6°` (`ΔP=0.019`) | `+0.0002 / 0.987 / 5.3°` (`ΔP=0.001`) | `+0.0001 / 0.987 / 4.3°` (`ΔP=0.001`) | `9.3e-6 → 1.0e-6` | `0.646 → 0.882` | `0.99→0.94 / 0.00` | Linear momentum heals (`0.019→0.001`) by `K=30`; spin slightly lags (`5.6°→4.3°`) |
| `tet_stiff_10000x_dt60` (SF worst) | `relE=+0.538` | `relE=+0.344` | `relE=+0.278` | `4.0e-5 → 1.5e-5` | `0.952 → 0.960` | `0.62→0.55` | Severe zig-zagging (`mono=0.55`), `ls_max=-9.72` (**0% `max_log_scale` saturation!**) |
| `dat_cloth_24x24_ipc_dt60` (Solver) | `trunc=4/225 (1.8%), ref=4.27/f` | `trunc=4/450 (0.9%), ref=4.27/f` | `trunc=5/900 (0.6%), ref=4.33/f` | — | — | — | DAT refreshes scale `O(1)` with `K` |

- **Key Verdict**: `parachute` is **pure slow convergence** (`dispK: 0.48 → 0.70 → 1.07`); `4way_extreme` and `abd_cloth_pendulum` are **severe ill-conditioned rotational slow-convergence / near-plateau lock** (`ρ = 0.955–0.983/iter`). Crucially, even an **8-vertex, diameter-2** single-family graph (`abd_pendulum_2link_dt60`) gets `relE = 0.9425` (`ρ_K = 0.022`) on `R3B_4k`, proving the bottleneck is **not** graph hop distance alone, but **off-diagonal stiffness conditioning (`κ ≈ 10^6`) between ABD ortho/joint/rod-axial modes and 6-DOF rigid-rotation nullspaces** that stationary diagonal-Hessian neural steps cannot resolve without `O(κ)` iterations.

### 0.3 Root-Cause Audit of `v2_w128 → D0_6k_w128` Tet Regression (`0.0159 → 0.0371`, `2.33×`)
Per-scene audit shows the regression is concentrated in `beam_stiff100x_dt60` (**55.4×** worse), `tet_mass_1000x_dt60` (**25.9×**), `teapot_flat_dt60` (**4.25×**, `9.06×` on `R3B`), `tet_flat_recovery_nu45` (**3.25×**), and `nu495` cantilevers (**1.7–1.9×**). Diagnostic `lsSat = 0.00` across all scenes **rules out** `max_log_scale: None → 0.0`. Top 3 causal suspects from exact `1ba1b21 → ad5ff77` code & config diff:
1. **Suspect #1 (Primary — `TetCurriculumSampler` swap in `259654f`/`ad5ff77`)**:
   - `mass_ratio_range` silently dropped from `(1.0, 1000.0)` (`tet_generators_legacy.py`) to default `(1.0, 100.0)` (`curriculum.py`) and `TetFamilyAdapter` never overrides it → directly explains `tet_mass_1000x_dt60` degrading `25.9×`.
   - `locking` Poisson sampling changed from log-spaced `0.5 - gap` (~50% in `[0.486, 0.499]`) to linear `uniform(0.45, 0.499)` (~10% in `[0.494, 0.499]`) → directly explains `nu495` cantilevers degrading `1.7–1.9×` while `nu40/nu48` stay flat (`1.02×`).
   - Geometry mix changed from 50% beams (0% slivers) to uniform 20% across 5 shapes incl. `irregular_sliver_mesh`; `compression_or_twist` introduces discontinuous frame-0 `pin_targets` teleports; `locking` forces `stiffness_ratio=1.0`; `budgets` shrank `(12,20,32) → (10,15,25)`.
2. **Suspect #2 (`D0` loss/optimization recipe)**: `D0` switched `tet` from `asinh` (`v2_w128` Stage 4B, `lr=3e-5`, no EMA) to `l2` with higher `lr=5e-5`, `ema_decay=0.999`, `contact_ramp_steps=0`, and `proc_cloth_max_verts=3000`; `grad_conflict.jsonl` shows late `cloth_vs_tet = -0.299`, `tet_vs_abd = -0.372`, and `tet:rho` collapsing `0.074 → 0.025–0.047`.
3. **Suspect #3 (`eval_v2` / `v2_w128` warm-start heritage)**: `v2_w128` was warm-started from a 40k Tet specialist (`warmtet`) and trained 15k+5k steps, whereas `D0`/`R3B` ran only 4k–6k steps under the broken Tet sampler.

### 0.4 Architecture & Locked-Interface Audit (`coarsening.py`, `multigrid.py`, `solver.py`, `eval_v2.py`)
- `coarsening.py`: `MultigridMeshGraph.restrict` uses pure 3D `mean` (`embedding_bag(mode="mean")`) and `prolongate` broadcasts `coarse_values[f2c]`. This preserves only 3-DOF translation and annihilates 3-DOF rotational modes `ω × r_i` inside rigid/stiff aggregates.
- `multigrid.py`: `coarse_update_head` outputs 3D `coarse_dir` (`tanh`), added as `log_scale.exp() * c_dir` to fine `effective_log_scale.exp() * direction`; `offset_min=-9, offset_max=2` bounds local scale ratio to `e^11`, and `forward` performs a stationary 1st-order step without secant/Krylov acceleration.
- **Locked `eval_v2.py` contract**: `build_foundation_graph` receives `(adjacency, num_nodes, ..., vertex_stiffness)` (no positions); `network.initial_history(initial_positions[None])` receives initial positions; `runner(**kwargs)` receives `(gradient, history, pinned, graph, hessian6, inertia_diag)` once per iteration `k = 0..K-1`. Therefore, both **secant/Krylov/L-BFGS/Anderson acceleration** (strictly $O(N)$ using `(s_j, y_j)` pairs in `History`, 0 extra physics evals) and **rest/pose-aware coarse transfer** can operate 100% natively through `History` + `MultigridOptimizer` without touching any locked eval file.

### 0.5 V4 Parallel Exploration Log

| run_id | lane | axis | parent | change | deploy_K | dev_gates_passed | dev_relE_gm/max | tet_err | inv_frames | K_scaling(15/30/60) | rho | e2e_p50_ms | vlm_veto | decision | artifact_dir | key_finding |
|---|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| `R3B_4k` (baseline) | Base | All | `R3_ctrl` | V3 locked baseline (`cd=6, IF+FiLM, h025`) | 15 | 11 fails | `0.1874 / 1.725` | `0.0334` (RED) | `0` | 4way `0.82/0.63/0.27`, para `0.49/-0.05/-0.16` | `0.955` | `5.42` | FLAG | **BASELINE** | `/data/shared/nedo-v3/checkpoints/v3_frontier/` | Slow conv on stiff 6-DOF & rods; `2.10×` Tet reg |
| `V4_A1_tet_curriculum` | A | Tet | `R3B_4k` | Restore V2 Tet curriculum parity (`mass_ratio 1000`, log `0.5-nu`, beam mix, `tet=2.0`) | 15 | 11 fails (`2k_ema`) | `0.2395 / 2.730` | `0.0259` (1k) / `0.0306` (2k) | `0` | — | — | `~5.42` | — | **DISCARD (recipe) / KEEP (data insight)** | `/data/shared/runs/v4_auto/V4_A1_tet_curriculum` | 1k cut Tet `0.0334->0.0259` (`teapot 2.5×`, `stiff1000x` beat v2); 2k drifted on `beam_stiff100x`/Dev due to `tet=2.0` + `horizon=1` lock |
| `V4_C1_descent_guard` | C | Axis 3 | `R3B_4k` | `H_diag^-1`-metric sign-only descent projection `g·u <= 0` + eq gate | 15 | 14 fails (`2k_ema`) | `0.2275 / 2.948` | `0.0273` | `11` (RED) | 4way `0.84/0.67/0.35`, para `0.33/-0.02/-0.16` | `0.935` | `~5.5` | — | **DISCARD** | `/data/shared/runs/v4_auto/V4_C1_descent_guard` | Sign-only `g·u <= 0` fails to bound quadratic overshoot; global `p_newton` subtraction inverted tets (`11` frames) & hurt Rod `2.7×` |
| `V4_B2_rigid6_coarse` | B | Axis 1 | `R3B_4k` | 6-DOF coarse transfer (`t + w × r_0`) using frame-0 `ref_positions` | 15 | 11–13 fails (`1k–2k`) | `0.2277 / 12.246` | `0.0308` | `1–2` (RED) | — | — | — | — | **DISCARD** | `/data/shared/runs/v4_auto/V4_B2_rigid6_coarse` | Static frame-0 lever arms `r_0 = x_0 - c_0` go stale after `>60°` rotation, injecting shear/stretch into rods (`3–6×` worse) & ABD ortho (`0.899`) |
| `V4_B1_coupled_curriculum` | B | Axis 1+3 | `R3B_4k` | Expanded `CoupledCurriculumSampler` (articulated 2-link, off-CoM hinges, free ground drops, zero-g tumble, multi-rod) | 15 / 30 | **9 fails @ K15** (`1k–3k_ema`, `-2` fails!) / 10 fails @ K30 | **`0.1470` / 2.768** (@K15) / **`0.0591` / 4.06** (@K30) | `0.0274` (@K15) / **`0.0152`** (@K30, GREEN!) | `0` | — | — | `~5.42` | — | **KEEP** (`5ccf4b8`) | `/data/shared/runs/v4_auto/V4_B1_coupled_curriculum` | Flipped `ang_mom_drift` (`0.476->0.026`) & `abd_ortho` (`0.436->0.018`) GREEN; cut `gResM` `4×`, `linM` `21×`; at K30 SF Guard 100% GREEN (`Tet 0.0152 <= 0.0159`) |
| `V4_B3_full_horizon` | B | Axis 1+3 | `V4_B1` | `--horizon-step-offset 12000` (unlock full horizon `1..16` from step 1) | 15 | 10 fails (`2k_ema`) | `0.2061 / 3.91` | `0.0238` (1k) / `0.029` (2k) | `0` | — | — | `~5.42` | — | **DISCARD** | `/data/shared/runs/v4_auto/V4_B3_full_horizon` | 1k cut SF Tet `0.0334->0.0238` & `4way 0.302`; 2k drifted (`linM 0.57, angM 0.60`) due to 16–32 frame unguarded rollout pool poisoning |
| `V4_A2_tet_full_horizon` | A | Tet | `V4_B1` | V2 Tet curriculum parity + `--horizon-step-offset 12000`, `tet=1.5` | 15 | 9 fails (`3k_ema`) | **`0.1285` / 2.41** | `0.0237` | `0` | — | — | `~5.42` | — | **DISCARD** | `/data/shared/runs/v4_auto/V4_A2_tet_full_horizon` | Strong Dev GM (`0.1285`), `angM=0.0133`, `ortho=0.0199`, `Tet=0.0237`, but `rod_cable_1e5_dt30` spiked (`SF Rod=0.1104` RED) |
| `V4_C2_secant_momentum` | C | Axis 3 | `V4_B1` | 6 world-frame secant curvature channels (`y=g_k-g_{k-1}`) + learned momentum/backtrack skip `beta*s_{k-1}` | 15 / 30 | 11 fails @ K15 / 11 fails @ K30 | **`0.1281` / 2.38** (@1k K15) / **`0.060` / 5.37** (@3k K30) | **`0.0217`** (@1k K15) / **`0.0107`** (@3k K30!) | `0` | 4way `0.25/0.09`, rod+cloth `0.026/0.013` | — | — | — | **EVALUATED (base for C3)** | `/data/shared/runs/v4_auto/V4_C2_secant_momentum` | Learned real backtracking (`-0.56`) & momentum (`+0.75`); new best K15 Dev GM `0.1281` & SF Tet `0.0217`; K30 `SF Tet 0.0107`, `4way 0.094`, `gResM_worst 25.1` (`7×` vs R3B) |
| `V4_C3_hessian_frame` | C | Axis 1+3 | `V4_C2` | +6 unit-norm deviatoric 3×3 Hessian orientation channels (`hdev_unit`) exposing rotated ABD/rod/contact frames | 15 / 30 | 10 fails @ K15 / 11 fails @ K30 | `0.1699 / 2.63` (@K15) / **`0.0588` / 5.59** (@K30) | `0.0275` (@K15) / **`0.0125`** (@K30) | `0` | 4way `0.74/0.44/0.18`, pend `0.44/0.16/0.07`, core `0.62/0.29/0.14` | `0.94–0.97` | `27.64` (eager K15) / `55.15` (K30) | `NEEDS_HUMAN_REVIEW` (dry-run) | **CANDIDATE (stashed)** | `/data/shared/runs/v4_auto/V4_C3_hessian_frame` | Strict monotonic K=15->30->60 across all valid Dev scenes (`incE=0` @ K30/60); Rollout `13/13` Phys / `1/1` Stress; `stretch=11.38` PASS @ K30 |
| `V4_C4_subdomain_unroll8` | C | Axis 1 | `V4_C2` | `--coupled-loss-mode subdomain --unroll-steps 8` | 15 | 12 fails (`1k_ema`, fast-fail) | `0.38+` | — | `0` | — | — | — | — | **DISCARD (fast-fail)** | `/data/shared/runs/v4_auto/V4_C4_subdomain_unroll8` | Killed at 1.6k: `subdomain` normalized ABD independently from soft domains, blowing up `ortho=1.06`, `SF ABD=0.642`, `gResM=626` |
| `V4_B4_newton_target` | B | Axis 1 | `V4_C2` | Precomputed Newton target MSE supervision `||x_k - x*||` | 15 | 13+ fails (`1k_ema`, fast-fail) | `>39.0` | — | `0` | — | — | — | — | **DISCARD (fast-fail)** | `/data/shared/runs/v4_auto/V4_B4_newton_target` | Killed at 1.6k: unweighted Euclidean `||x_k - x*||` cut across curved `SO(3)` ortho manifold (`core_skin relE=39, ortho=1.304`, `marionette nrmse=150.5`) |
| `V4_B5_wide_scale_coarse` | B | Axis 1 | `V4_C3` | `--offset-min -9.0 --offset-max 7.0 --coarse-local-scale` + `--iter-budgets 10,15,25,30 --horizon-step-offset 4000` | 15 / 30 | 12 fails @ K15 / 11 fails @ K30 (`1k_ema`) | `0.2819 / 2.14` (@K15) / `0.1625 / 2.70` (@K30) | `0.0375` (@K15) / `0.0145` (@K30) | `0` | — | — | — | — | **MIXED (stashed)** | `/data/shared/runs/v4_auto/V4_B5_wide_scale_coarse` | Unfroze `4way_extreme` (`dispK=0.81` @ K15 PASS, `0.97` @ K30; `rot=33.3°`), `disp_min=0.480` best; uncapped `offset_max=+7` overshot ABD ortho (`0.509`, `SF ABD=0.824` RED) |
| `V4_B6_stiff_msg` | B | Axis 1 | `V4_C3` | Stiffness-weighted dual neighbor aggregation (`w=exp(0.5*f_log_h)`) in `MeanGraphBlock` + `--iter-budgets 10,15,25,30 --horizon-step-offset 4000` | 15 / 30 | 11 fails @ K15 / 10 fails @ K30 (`1k_ema`) | `0.1494 / 2.52` (@K15) / **`0.0375` / 4.40** (@K30, **5.0× vs R3B!**) | `0.0220` (@K15) / **`0.0122`** (@K30, **0 RED SF!**) | `0` | — | — | — | — | **STRONG CANDIDATE (stashed)** | `/data/shared/runs/v4_auto/V4_B6_stiff_msg` | **ZERO RED Single-Family Guards @ K30** (`Cloth 0.0043 / Tet 0.0122 / ABD 0.0960 / Rod 0.0078`); best Dev GM `0.0375` (`4way 0.090, rod+cloth 0.0043, rod+abd 0.0223`), `angM=0.0131`, `ortho=0.0323`, `stretch=11.84` all PASS |

## V4 §7.4 Audit Findings (`eval-v2` Reference Defects — Stopping for Human Sign-Off)

Reproducible read-only audit script: `scripts/verify_eval_v2_ref_defects.py` → `/data/shared/runs/v4_auto/eval_v2_ref_defects_audit.json` (0 locked files touched; 0/3 Sealed Holdout quota consumed).

1. **`coupled_abd_tet_2link_dt60` (`179.52×` Frame-0 energy-drop error, `25.21×` displacement error)**:
   - Cached `eval-v2` "CERTIFIED" L-BFGS reference (`coupled_abd_tet_2link_dt60_T30_c99158800e0a090a.pt`): `dE_ref_f0 = 0.00051 J`, `dx_ref0 = 0.11 mm`, `g*_ref0 = 1.4547` (`rel_precond_grad_p95 = 0.6449`), freezing for frames 0–4 (`disp = 0.1 mm`).
   - Exact central-FD full-Hessian Newton (`float64 eigh`): `dE_newt_f0 = 0.09177 J` (`179.52×`), `dx_newt0 = 2.69 mm` (`25.21×`), `g*_newt0 = 0.2110`.
   - Root cause in locked code: `src/nedo/physics/coupled.py:528` (`solve_coupled_reference`) runs float32 `torch.optim.LBFGS(line_search_fn="strong_wolfe")`, which stalls immediately at float32 energy ULP (`~4e-6` at `E=40.96`), while `src/nedo/eval/ref_cache.py:309` computes `final_newton_dx_p95_m` from diagonal `|g / H_diag|` instead of full `|H^{-1} g|`, underestimating rigid-mode step error by `>1000×` (`0.085 mm` reported vs `2.58 mm` actual) and stamping `status="CERTIFIED"`.
   - Impact: every accurate solver (`V4_B1@30`, `V4_C2@30`, `V4_C3@30`, `V4_B6@30`, and exact Newton itself) automatically fails `relE_safe_worst` (`-4.40..-5.59 > 3.5`), `disp_ratio_max`, and `pos_nrmse_worst`.
2. **`coupled_rod_cloth_flag_dt60` (unstable planar `z=0` saddle trap + `4.81×` non-deterministic multi-hash cache drift)**:
   - Starts perfectly flat in `z = 0`; the locked L-BFGS reference stays trapped at `z ≡ 0.00` for all 30 frames (`e*_ref = 0.45812`). Perturbing initial `z` by `0.1 mm` and solving with the *exact same locked* `solve_coupled_reference` triggers physical out-of-plane buckling (`z_max = 0.0833 m`, lower terminal energy `0.44100`) yet fails `eval-v2` with `disp_ratio = 3.54× > 1.55` and `pos_nrmse = 2.83 > 0.45`.
   - Additionally, 9 distinct cache hashes accumulated in `eval_v2_ref_cache` for this scene with a `4.81×` spread in cached `disp_rms` (`0.01948 m` to `0.09363 m`).
3. **`coupled_abd_cloth_mass1000x_dt60` (`8.68×` Frame-0 displacement error)**:
   - Cached ref `dx_ref0 = 0.04 mm` (`rel_precond_grad_p95 = 1.401 > 1.0`, `g*_ref0 = 0.0149`) vs exact Newton `dx_newt0 = 0.34 mm` (`8.68×`, `g*_newt0 = 0.0017`).
4. **Honest separation from remaining genuine solver gaps** (on the 17 Dev scenes confirmed valid at `1.00–1.02×` by exact Newton):
   - `coupled_4way_extreme_stiff_dt30` (`rot_err`, `com_err`, `gRes`), `coupled_abd_cloth_pendulum_dt60` (`rot_err=138–155°`), `coupled_abd_tet_core_skin_dt30` (`disp=0.38–0.48`), and ground-impact penetration (`coupled_4way_ground_drop_dt60` `58–70 mm`, `coupled_abd_tet_drop_impact_dt60` `30 mm > 12 mm`) remain real solver gaps requiring bounded wide-scale + `stiff_msg` merge (Lane M) and contact-focused Lane D after `eval-v2` reference fixes are reviewed.

## V4 `eval-v2.1` Upgrade & Step 2.1 Diagnostics

- **`eval-v2.1` Atomic Commit**: `b95a17a6c5bf17ac0546bdc6ebf4b3cf59111917` (`EVAL_VERSION=v2.1`, `eval_harness_sha=7bf655470c30d97a`, `28/28` full-frame `float64` `CERTIFIED`, `28/28` deterministic cache hits in `/data/shared/runs/v4_auto/eval_v2_1_ref_cache`, `.auto/checks.sh` 6/6 PASS incl. 4/4 Canary rejecting the preserved frozen `eval-v2` `2link` fixture as `INVALID_EXAM`).
- **WIP Branches Archived (Step 0)**: `wip/v4-b6-stiff-msg` (`0b33617`), `wip/v4-b5-wide-scale-coarse` (`307eba1`), `wip/v4-c3-hessian-frame` (`3e9c09b`), `wip/v4-c2-secant-momentum` (`670ddd3`).
- **Key Step 1.6 Hypothesis Confirmed**: On `eval-v2.1`, the `K=15 -> K=30` `Worst relE_safe` inversion completely vanished across all 5 V4 checkpoints (`B1 0.903->0.713`, `C2 0.840->0.614`, `C3 0.806->0.592`, `B5 2.005->0.647`, `B6 2.030->0.462`); `coupled_rod_cloth_flag_dt60` flipped PASS (`disp=0.98, nrmse=0.21`), and `V4_B6_1k@30` hit `GM=0.0635`, `Worst=0.462`, `disp_max=1.02`, `8` Dev fails, and `0 RED` Single-Family Guards.
- **Step 2.1 Lightweight Diagnostics (`V4_B6_1k`)**:
  1. **`SF Rod Max = 0.249` Root Cause**: Comes from `rod_cable_1e5_dt30` with **negative** `relE = -0.2494` and **`3.2×` tighter axial inextensibility** (`strain = 4.24e-6` vs `V4_C3_3k` `1.36e-5`). Not an error spike — `V4_B6_1k@30` actually achieved lower energy than `rod_benchmarks.py`'s reference solver, and `sf_rod_gm = 0.0078` remains GREEN (`0.89×` vs anchor).
  2. **`K = 15 / 30 / 60` Scaling (`diag_v4_axes.py` on `eval_v2_1_ref_cache`)**: Strictly monotonic on all 9 coupled + zero-g scenes with `0` tet inversions: `4way_extreme` `0.708->0.486->0.209` (`incE=0`), `pendulum` `0.467->0.189->0.081` (`incE=0`), `2link` `0.398->0.212->0.043` (`incE=0`), `core_skin` `0.811->0.236->0.147`, `drop_impact` `0.351->0.139->0.102` (`pen 36.3->32.3->30.4 mm`), `parachute` `1.849->0.281->0.047`, `ground_drop` `0.074->0.022->0.004` (`pen 77.4->71.9->55.0 mm`), `synth_zerog_spin` `0.0002->0.0001->0.0000` (`rot 4.9°->3.6°->2.5°`, `dL 0.010->0.006->0.003`).

### V4 `eval-v2.1` Re-Anchor Summary (Single-Source `report_v2.py` from `/data/shared/runs/v4_auto/v4_summary_eval_v2_1.jsonl`)
- **Fixed Baselines (unloaded `gpu-133:0` 3× median E2E)**:
  - `v2_w128@15`: E2E `5.37 / 5.65 ms` (`~TIE -0.0%`), Dev `relE_safe` `79.5634 / 3764085.381`, SF `Cloth 0.0029 / Tet 0.0255 / ABD 0.3414 / Rod 0.0147`, Rollout `9/13` Phys / `1/1` Stress, **19 fails**.
  - `D0_6k_w128@15`: E2E `5.37 / 5.40 ms` (Control), Dev `relE_safe` `7.5705 / 2158400.555`, SF `Cloth 0.0045 (RED) / Tet 0.0337 (RED) / ABD 0.2586 / Rod 0.0202 (RED)`, Rollout `12/13` Phys / `1/1` Stress, **18 fails**.
  - **`R3B_4k@15` (Sole Legal Baseline)**: E2E `5.33 / 5.35 ms` (`~TIE -0.8%`), Dev `relE_safe` `0.3094 / 6.307`, SF `Cloth 0.0063 (RED) / Tet 0.0286 / ABD 0.2064 / Rod 0.0120`, Rollout `13/13` Phys / `1/1` Stress, **11 fails**.
- **Existing V4 Checkpoints Re-evaluated on `eval-v2.1` (Dev 20 + SF 30, both `iso-K=15` and `K=30`, Holdout `0/3` untouched)**:
  - `V4_B1_2k`: `@15` `0.2128 / 0.903` (8 fails) → `@30` `0.0811 / 0.713` (8 fails).
  - `V4_C2_3k`: `@15` `0.2245 / 0.840` (10 fails) → `@30` `0.1194 / 0.614` (10 fails).
  - `V4_C3_3k`: `@15` `0.2381 / 0.806` (10 fails) → `@30` `0.0754 / 0.592` (9 fails).
  - `V4_B5_1k`: `@15` `0.5338 / 2.005` (11 fails) → `@30` `0.2261 / 0.647` (10 fails, `abd_ortho=0.0694`, `SF ABD=0.7341 RED`).
  - **`V4_B6_1k`**: `@15` `0.2051 / 2.030` (10 fails) → `@30` **`0.0635 / 0.462`** (**8 fails**; `SF Cloth 0.0040 (RED vs v2 0.0029) / Tet 0.0114 / ABD 0.0940 / Rod 0.0054`).
- **Step 1 → Step 2 Auto-Gate**: **PASSED** (`28/28` float64 `CERTIFIED`, `.auto/checks.sh` 6/6 incl. 4/4 Canary, 3 baselines + 5 V4 checkpoints re-anchored via `report_v2.py`, `K=15→30` Worst `relE_safe` inversion eliminated on 5/5 V4 models).

### V4 `eval-v2.1` Inner-Loop Log

| run_id | lane | axis | parent | change | deploy_K | dev_gates_passed | dev_relE_gm/max | tet_err | inv_frames | K_scaling(15/30/60) | rho | e2e_p50_ms | vlm_veto | decision | artifact_dir | key_finding |
|---|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| `R3B_4k` (`v2.1` anchor) | Base | All | `D0_6k` | V3 locked baseline re-anchored on `eval-v2.1` | 15 | 11 fails | `0.3094 / 6.307` | `0.0286` | `0` | — | — | `5.33` | — | **BASELINE** | `/data/shared/runs/v4_auto/eval_v2_1_reanchor/R3B_4k` | Re-anchored on exact float64 `eval-v2.1` (13/13 Phys, 1/1 Stress) |
| `V4_B1_2k` (`v2.1`) | B | Axis 1+3 | `R3B_4k` | Expanded `CoupledCurriculumSampler` | 15 / 30 | **8 fails** @ K15 / **8 fails** @ K30 | `0.2128/0.903` @15 / `0.0811/0.713` @30 | `0.0297` @15 / `0.0114` @30 | `0` | — | — | `5.31` (@15) | — | **KEEP (`5ccf4b8`)** | `/data/shared/runs/v4_auto/eval_v2_1_reanchor/V4_B1_2k_K30` | Monotonic `Worst relE 0.903->0.713`, `disp_max=1.16` PASS |
| `V4_B6_1k` (`v2.1`) | B | Axis 1 | `V4_C3` | `stiff_msg` (1k EMA, on `C2+C3`) | 15 / 30 | 10 fails @ K15 / **8 fails** @ K30 | `0.2051/2.030` @15 / **`0.0635/0.462`** @30 | `0.0225` @15 / **`0.0114`** @30 | `0` | 4way `0.71/0.49/0.21`, 2link `0.40/0.21/0.04` | `0.94–0.96` | (eager) | — | **SEED FOR M1** | `/data/shared/runs/v4_auto/eval_v2_1_reanchor/V4_B6_1k_K30` | Best `eval-v2.1` GM (`0.0635`), Worst (`0.462`), `disp_max=1.02`; Cloth `0.0040` still `1.36×` vs `v2` `0.0029` |
| `V4_M1_b6_full` (`3k/4k`) | M | Axis 1+3 | `V4_B6_1k` | Full-budget `stiff_msg` (+4k steps from `V4_B6_2k`, `K in {10,15,25,30}`) | 15 / 30 | 10 fails @15 / **8 fails** @30 | `0.1989/1.226` @15 / **`0.0559/0.587`** @30 (`3k: 0.0530/0.541`) | **`0.0158`** @15 / **`0.0113`** @30 | `0` | — | — | (eager) | — | **KEEP (M1 full)** | `/data/shared/runs/v4_auto/V4_M1_b6_full` | Closed SF Tet `<= 0.0159` even at `iso-K=15` (`0.0158`), SF ABD `0.0735` (`4.65×`), SF Rod `0.0032/0.026` (`4.67×`, Max spike gone) |
| `V4_M2_b6_bounded_b5` (`3k/4k`) | M | Axis 1 | `V4_M1` | `M1 + bounded B5` (`coarse_local_scale`, `offset_max=+4.0`) | 15 / 30 | 9–10 fails @15 / **7 fails** @30 | `0.2090/1.213` @15 / `0.0683/0.324` (`4k: 0.0778/0.314`) @30 | `0.0138` @30 (`4k: 0.0102`) | `0` | — | — | (eager) | — | **MIXED (best Dev 7 fails, SF ABD reg @4k)** | `/data/shared/runs/v4_auto/V4_M2_b6_bounded_b5` | First `disp_ratio_key_min=0.53` PASS, `Worst relE=0.314`, `gRes 188->30.1`, `parachute gRes 315->1.58`, `abd_ortho=0.034` PASS; but `offset_max=+4.0` causes `k=0` `1000×` E spike & `SF ABD` drift (`0.597` RED at 4k) |
| `Probe_Krylov_v21` | C | Axis 3 | `V4_B6_1k` | Zero-training outer `D^-1`-Anderson & Neural-Precond L-BFGS (`m=8`, no line search) | 15 / 30 | 14–18 fails | — | — | — | — | — | (probe) | — | **DISCARD (probe)** | `/data/shared/runs/v4_auto/probes` | Unguarded quasi-Newton overshoots nonlinear Neo-Hookean / IPC / ABD quartic without energy safeguard |

### V4 Stop Condition #5 Audit: Two Reproducible `eval-v2.1` Gate Defects (Verified via Exact Float64 Reference Oracle)
- **Verification script**: `scripts/verify_eval_v2_1_oracle_defects.py` (log `/data/shared/runs/v4_auto/oracle_v2_1_audit.log`, zero locked files modified, Holdout `0/3` untouched).
- Feeding the exact certified `float64` reference trajectory `x_traj` directly into locked `evaluate_coupled_scene_v2` (zero error: `pos_nrmse=0.0000`, `rot_err=0.0000°`, `com_err=0.0000 mm`, `dP=0.0000`, `dL=0.0000`, `inv_tet=0`, `abd_ortho=0.0137`) **FAILS 2 hard gates**:
  1. **`contact:max_penetration_mm = 71.01 mm > 12.0 mm`**: Exact `float64` global energy minimizer penetrates `71.01 mm` on `coupled_4way_ground_drop_dt60` (`abd_gk=2e4, tet_gk=2e4, cloth_gk=1e4, rod_gk=1e4`) and `28.96 mm` on `coupled_abd_tet_drop_impact_dt60` (`abd_gk=2e4, tet_gk=2e4`). Mathematically impossible for any solver to achieve `<= 12.0 mm` while minimizing the scene's energy.
  2. **`grad_res_norm_worst = 1.5981 > 0.9`**: 6/20 Dev scenes fail on `x_traj_f64.float()` purely from `float32` 1-ULP position rounding (`~1.2e-7 m × k_stiff`) inside `sys_c.eval_all`:
     - `coupled_rod_abd_crane_dt60`: `gRes_eval(f32)=1.5981` vs true `f64 ge/g0 = 2.44e-07`
     - `coupled_rod_cloth_parachute_dt60`: `gRes_eval(f32)=1.2014` vs true `f64 ge/g0 = 2.94e-09`
     - `coupled_rod_cloth_curtain_dt30`: `gRes_eval(f32)=1.1980` vs true `f64 ge/g0 = 2.02e-06`
     - `coupled_abd_cloth_mass1000x_dt60`: `gRes_eval(f32)=1.0479` vs true `f64 ge/g0 = 6.34e-06`
     - `coupled_rod_abd_marionette_dt30`: `gRes_eval(f32)=1.0000` vs true `f64 ge/g0 = 1.25e-07`
     - `coupled_rod_cloth_net_sail_dt60`: `gRes_eval(f32)=0.9801` vs true `f64 ge/g0 = 1.89e-07`
- **Honest separation of genuine remaining solver gaps (5 Dev gates on `V4_M2_3k@30` + SF Cloth `0.0037–0.0049` vs `v2` `0.0029`)**:
  - `rot_err_max_deg = 122.45° > 10.0°`, `com_err_max_mm = 567.58 mm > 15.0 mm`, `disp_ratio_min = 0.474 < 0.55`, `pos_nrmse_worst = 0.889 > 0.45`, `lin_mom_free_drift = 0.3042 > 0.03`.
  - **Iteration-by-iteration microscope diagnosis (`V4_M2_3k`)**: At `k=10..29` on `pendulum` and `2link`, the neural direction already aligns with `x* - x_k` at `cos = +0.92..+0.95`, yet `||u_k|| ~ 5e-5 m` (`50×` smaller than `||x* - x_k||`) due to (a) `k=0` step overshoot (`+5567 J` energy spike on `4way_extreme_stiff`) collapsing `log_scale` to `-13`, and (b) quadratic step ceiling `alpha* = g_rot / (H_soft + eps^2 H_stiff) ~ 4e-5 m` when a fine-grid `tanh` step leaks even `eps ~ 5%` into `H_ortho = 1e8`. Next solver rungs after ruler clarification: live-position skew-symmetric 6-DOF coarse rotation `omega_c x r_k` (zero first-order orthogonality leak) + scale-calibrated `k=0` / bounded monotone step control + Cloth weight restore.

## V4 `eval-v2.2` Upgrade & Single-Family Determinism Audit

1. **Step 1.1 Single-Family `v2_w128@15` Shift Root Cause (Non-Deterministic CUDA Reductions)**:
   - Back-to-back runs of `nedo.eval.suite` on identical weights (`v2_w128`, `sha256=dd630c09...`) and identical RTX 4090 diverged on **26/30 scenes** (`coupled_rigid_soft_cantilever` `+0.287 vs +2.987`, `ballet_dt60` `-0.0018 vs -0.0251`, `rod_cable_1e5_dt30` `+0.0046 vs +0.0014`), explaining the apparent `eval-v2 -> eval-v2.1` anchor shift.
   - Bisection proved weights (`max_diff=0.0`), graphs (`f2c_equal=True`), and single forward passes (`diff=0.0`) are identical; CUDA non-deterministic `index_add_` / cuBLAS reduction jitter (`~1e-7`) amplifies across 300 nonlinear iterations.
   - **Fix in `eval-v2.2`**: Added `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.manual_seed(0)`, `torch.cuda.manual_seed_all(0)`, and `torch.use_deterministic_algorithms(True, warn_only=True)` in `suite.py:main()` and `eval_v2.py` accuracy suites (E2E timing left native). Verified **3/3 bit-identical** on both eager (`0.09424069 / 0.00102231`) and fused (`0.07400415 / 0.00301668`) runs.
2. **`eval-v2.2` Dual-Oracle & Gate Upgrade (`EVAL_VERSION="v2.2"`, `eval_harness_sha=6a3c7102d11d0348`)**:
   - **Contact penetration (Option A)**: Hard gate switched to excess penetration over exact reference `max_f max(0.0, pen_model_f - pen_ref_f) <= 12.0 mm` (raw `max_penetration_mm` & `ref_max_penetration_mm` kept read-only; 28 certified float64 ref cache files unchanged).
   - **Gradient residual**: Evaluated in exact `float64` (`eval_f64`) with first-principles `float32` coordinate quantization floor `max(g0_rms_f64, 2.0 * rms(|H_diag(x_ref)| * 0.5 * eps_f32 * max(|x_ref|, 1e-6)), 1e-12)` (`grad_res_f64_raw_max` kept read-only).
   - **Full 28/28 Dual-Oracle Audit** (`docs/benchmarks/eval_v2_2/oracle_audit_manifest.json`):
     - `Dev 20/20`: `Exact Float64 Ref Oracle` **PASS** (`grad_res_worst=3.02e-6`, `excess_pen=0.0 mm`); `Float32-Quantized Ref Oracle` **PASS** (`grad_res_worst=0.2931 <= 0.90`, raw `1.5978`, `excess_pen=0.0 mm`).
     - `Holdout 8/8` (aggregate-boolean-only): `holdout_oracle_f64: 8/8 PASS`, `holdout_oracle_f32: 8/8 PASS`.
     - Adversarial Canaries: **4/4 CAUGHT** (`frozen`, `drifting`, `pancake_inversion`, `frozen_2link_certifier`).
3. **`lin_mom_free_drift` Scene Breakdown (Pre-Step 2 Audit)**:
   - On `V4_M2_3k@30` (`0.3042 > 0.03`): `coupled_abd_tet_drop_impact_dt60` (`0.304`), `coupled_4way_ground_drop_dt60` (`0.195`), `coupled_rod_abd_sling_dt60` (`0.092`), `coupled_abd_cloth_drape_dt60` (`0.071`), `coupled_rod_abd_tether_drop_dt60` (`0.053`), `coupled_abd_cloth_clamp_dt30` (`0.047`), `coupled_rod_cloth_flag_dt60` (`0.045`).
   - All top offenders are free-falling / free-horizontal-axis scenes (`drop_impact`, `ground_drop`, `sling`, `drape`) where `k=0` step overshoot + asymmetric fine/coarse updates induce spurious net horizontal momentum on unforced axes!

### V4 `eval-v2.2` Inner-Loop Log

| run_id | lane | axis | parent | change | deploy_K | dev_gates_passed | dev_relE_gm/max | tet_err | inv_frames | K_scaling(15/30/60) | rho | e2e_p50_ms | vlm_veto | decision | artifact_dir | key_finding |
|---|---|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|
