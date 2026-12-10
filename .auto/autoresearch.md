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
| `V4_B2_rigid6_coarse` | B | Axis 1 | `R3B_4k` | 6-DOF coarse transfer (`t + w × r_0`) using frame-0 `ref_positions` | 15 | 13 fails (`1k_ema`) | `0.2277 / 12.246` | `0.0308` | `2` (RED) | — | — | — | — | **DISCARD (pending 2k)** | `/data/shared/runs/v4_auto/V4_B2_rigid6_coarse` | Static frame-0 lever arms `r_0 = x_0 - c_0` go stale after `>60°` rotation, injecting shear/stretch into rods (`6×` worse) & ABD ortho (`0.899`) |
| `V4_B1_coupled_curriculum` | B | Axis 1+3 | `R3B_4k` | Expanded `CoupledCurriculumSampler` (articulated 2-link, off-CoM hinges, free ground drops, zero-g tumble, multi-rod) | 15 | **9 fails** (`1k_ema`, `-2` fails!) | **`0.1470` / 2.768** | **`0.0274`** | `0` | (running 2k/3k) | — | `~5.42` | — | **KEEP** | `/data/shared/runs/v4_auto/V4_B1_coupled_curriculum` | Flipped `ang_mom_drift` (`0.476->0.026`) & `abd_ortho` (`0.436->0.0225`) GREEN; cut `gResM` `4×` (`172.6->42.5`), `linM` `10×` (`0.670->0.066`), even with `horizon=1`! |
