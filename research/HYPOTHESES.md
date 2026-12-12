# NeDO Hypothesis Queue & Falsified Blacklist

> Read by every Neon Coordinator before spawning a Swarm. Never re-run an item in the Falsified Blacklist unless the underlying physical bottleneck that caused its failure has been provably removed.

## Active Physical Gaps (Priority Queue)
1. **Large-dt 4-way rigid rotation drift (`time_large_dt_coupled` `125°–162°` at `K=30`, vs `nonlin_coupled_4way` now down to `19.6°–27.6°` and Newton `1.7°`)**: At `dt=1/30` the linear inertial tangent stretches the ABD joint by `~175 mm` (`E_init ~ 355`), so eliminating orthogonality/joint energy (`355 -> -3.1`) leaves `~0.075 J` of soft `10^2` pendulum rotation unresolved within `K=30`. Next high-ROI targets: (a) procedural odd-resolution `coupled_ref_cache` with `--coupled-disp-weight 0.3–0.5` for direct rotational/arc supervision (zero eval leakage), or (b) nonlinear Krylov windowing / stale-secant decay after large rotations (`>15°` mid-frame).
2. **`K=15` Stage-1 Hard Gates (now only 2–3 violations away from `K=15` ALL PASS)**:
   - `u2_h050_k15_coupled_up_2k`: only `spec_hetero_beam disp=0.247` and `canary_se3_free ang_mom=0.126` (`cnt_bilateral_pinch` already PASS at `K=15`).
   - `u2_h025_k15_coupled_up_2k`: `spec_hetero_beam disp=0.440` (vs `0.55`) and `canary_se3_free ang_mom=0.102` (vs `0.10`).
   - Target: make both `K=15` and `K=30` simultaneously `ALL PASS` via `K=15` curriculum + angular-momentum-preserving / faster cold-start Krylov warm-up.
3. **Eliminate residual `(x, z)` lateral drift variance on `cnt_bilateral_pinch` (`1.21–1.79` across checkpoints)**: Unforced horizontal axes still sporadically latch `ext_force_seen=[True, True, True]` on tiny `1e-5` edge/body-advance noise (`dP_abs > 1e-6`). Adding a relative/absolute force floor on `ext_now` (e.g. `dG > 1e-2` alongside `~is_frame_boundary`) should lock `cnt_bilateral_pinch` deterministically near `~1.05`.
4. **E2E Wall-Clock & Latency Profiling (`--profile full` on exclusive `gpu-133:0`)**: Record certified `step_wall_ms` vs `BlockJacobiPCG` and `DampedNewtonCCD` for the new `u2` ALL-PASS champions and verify Triton CUDA-graph parity after the Krylov/trust-region/momentum patches.

## Proven Keeps (Baked Into `nedo/unified` Mainline)
- **Clean `iter 0` Cloth Init Against Target Body `b1` (`42ac3a0`, `da2642a`)**: Capped outward pushout + 12 damped Block-Jacobi cubic-contact elastic untangle steps against `body_next` (`seq.body_at(1)`). Dropped step-1 body penetration `17,633 -> 7` (**2,500×**) and DAT `cf` `0.131 -> 0.007` (**18×**); strictly required to clear `cnt_bilateral_pinch`.
- **CUDA-Graph-Safe Newton Trust-Region + Posterior Secant Backtrack Guard (`1c2437c`)**: Bounds `||u||_max <= C_trust * ||H_{3x3}^{-1} g||_max` (`16×` cold-start, `128×` active Krylov) + exact 1D secant backtrack on energy overshoot. Slashed `contact_filter` **4,100×–8,500×** (`1.35e-2 -> 1.58e-6..3.25e-6`, beating PCG `50×–100×`) and cut DAT waste `0.12/0.17 -> 0.00/0.01`.
- **H-Scale-Normalized Krylov `s3_err` + Frame-Boundary Backtrack/Momentum Gates (`794c46d`, `1ff698a`)**: Adding `0.5 * sqrt(||s||_D ||y||_{D^{-1}})` to `s3_err`'s denominator eliminated `0/0` false mid-frame Krylov resets on H-orthogonal steps (`spec_hetero_beam` mid-frame `s3_err: 1.00 -> 0.12`), unlocking full `m=28` subspaces and delivering the **first-ever 13/13 `K=30` ALL PASS** (`spec_hetero_beam disp: 0.477 -> 0.610`).
- **Exact Galerkin Krylov Step on Clean SPD Subspaces (`c0cc81a`)**: Stopped `D^{-1}`-metric `alpha_mr` from zeroing valid Galerkin energy steps on cross-stiffness soft modes (while retaining `alpha_mr` fallback under wraparound skew and non-amplifying `g_rem`). Improved all 4 critical scenes `16%–28%` (`friction_time: 1.32e-3 -> 8.74e-4`, `rot: 157° -> 130°`).
- **Exact Energy-Norm `precond_h050` + `K=15,20,30` Budgets + Coupled/Tet Upweighting (`u2_*`)**: Balanced `10^6` stiffness bands 1:1, pushing `spec_hetero_beam` to `0.618–0.646`, cutting `nonlin_coupled_4way` rotation `32.6° -> 19.6°–27.6°`, and yielding **two `K=30` ALL-PASS Wave-2 models** (`u2_h050_k15_coupled_up_2k` with DAT `0.00/0.00/0.01`, `cnt_bilateral_pinch=1.208`; `u2_h025_k15_coupled_up_2k` with `friction_time=4.54e-4`, `0.00×` vs PCG).
- **Same-Graph Coupled Training (`CoupledFamilyAdapter`) & `stiffness_twin_amg` (`7bdef1f`)**: Eliminated coupled explosions (`0/28`) and ABD rigid-clique leaks (`17 -> 0`).
- **Zero-Scatter Spectral FiLM (`R3B`, Triton fused)** + **Coarse Depth `cd=6` at `w128`**: Pareto-dominant over `cd=4` and `w192 cd=4` on 48 GB RTX 4090.
- **Hardened `eval-v2.2` + SHA256 Exam Lock + Immutable NFS SHA Checkouts + Unified 13-Scene Benchmark (`bench_v2.0-unified`)**.

## Falsified / Discarded Blacklist (Do Not Re-Run Blindly)
- **Identical pass labels imply identical trajectories**. The matched `nedo-shell-*` timing runs agreed on each membrane gate but differed in displacement ratio and energy gap. Compare raw values and repeat borderline cases before interpreting a physical improvement. These eager runs provide no fused-backend claim.
- **Successful delivery means a viable solver**. The `t3_flow_*` one-step cloth smoke tests delivered checkpoints but failed the confirmed large-stiffness displacement gate. Use them only as transport tests. They do not evaluate the effect of a full training schedule.
- **Naive surface pushout `bc.points + min_clr * normal` in `GarmentDataset`**: Leaves `11/32` body penetrations and stretches cloth edges up to `13.52×`. Always use damped elastic relaxation against `body_next`.
- **Relaxing cloth `iter 0` against `body[0]` instead of `body[1]`**: Leaves `bp=11,307` on step 1 because `prepare_batch` evaluates against `body_next`.
- **Training without `--clean-cloth-init` (`u1_tet_1e6_precond_twin_2k`)**: Fails `cnt_bilateral_pinch` (`disp=2.238`) even with the Newton trust-region guard active.
- **O(3)-Equivariant `M12a_4k` as unified mainline base**: Drifts `19.9 mm` on `canary_equilibrium` and collapses on `nonlin_lowfreq` (`19.0`) & `contact_filter` (`965`).
- **Lagged Hessian (`hessian_interval M>1` via `wp.capture_if`) on 10k Cloth 4090**: `<4%` max on `w192`, slower on `w128`.
- **Width scaling `w192` at shallow `cd=4` (`R4A`)**: `+122%` params and `9.39 ms` latency yet worse coupled accuracy than `w128 cd=6`.
- **Subdomain-decoupled coupled loss (`R2A`)**: `2×` worse than global/precond coupled loss (`4.6×` worse on `abd+cloth`).
- **Lazy DAT (`d=2..4`) / disabling `--dat-ipc` / cranking `dat_waste_weight` blindly**: Marginal speedups (`1–5%`) with `3×–163×` accuracy/contact regressions.
