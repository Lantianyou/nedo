# NeDO Domain Hypotheses & Falsified Blacklist

## Active Physical Gaps
1. **Large-dt 4-way rigid rotation drift (`time_large_dt_coupled` `125°–162°` at `K=30`)**: At `dt=1/30`, the linear inertial tangent stretches the ABD joint by `~175 mm` (`E_init ~ 355`), leaving `~0.075 J` of soft pendulum rotation unresolved in `K=30`. High-ROI targets: procedural odd-resolution `coupled_ref_cache` with `--coupled-disp-weight 0.3–0.5`, or Krylov stale-secant decay after large mid-frame rotations (`>15°`).
2. **`K=15` Stage-1 Hard Gates**: Remaining gaps are `spec_hetero_beam disp` (`0.247–0.440` vs `>=0.55`) and `canary_se3_free ang_mom` (`0.102–0.126` vs `<=0.10`). Target: simultaneous `K=15` and `K=30` ALL PASS via `K=15` curriculum and faster cold-start Krylov warm-up.
3. **Residual `(x, z)` lateral drift variance on `cnt_bilateral_pinch` (`1.21–1.79`)**: Unforced horizontal axes sporadically latch `ext_force_seen=[True, True, True]` on tiny `1e-5` edge/body-advance noise (`dP_abs > 1e-6`). Add an absolute/relative force floor on `ext_now` (e.g. `dG > 1e-2` alongside `~is_frame_boundary`) so unforced axes stay unlatched.
4. **Certified E2E Latency Profiling**: Benchmark `step_wall_ms` vs `BlockJacobiPCG` and `DampedNewtonCCD` (`--profile full` on exclusive `gpu-133:0`) and verify Triton CUDA-graph parity after Krylov/trust-region/momentum updates.

## Falsified Blacklist (Do Not Re-Run Unless Root Bottleneck Is Removed)
- **Naive surface pushout `bc.points + min_clr * normal` in cloth init**: Leaves body penetrations and stretches cloth edges up to `13.5×`; use damped elastic relaxation against `body_next` (`seq.body_at(1)`), not `body[0]`.
- **Training without `--clean-cloth-init`**: Fails `cnt_bilateral_pinch` (`disp=2.238`) even with the Newton trust-region guard active.
- **O(3)-Equivariant `M12a_4k` as unified mainline base**: Drifts `19.9 mm` on `canary_equilibrium` and collapses on `nonlin_lowfreq` (`19.0`) and `contact_filter` (`965`).
- **Lagged Hessian (`hessian_interval M>1`) on 10k Cloth RTX 4090**: `<4%` max gain on `w192`, slower on `w128` inside CUDA Graph.
- **Width scaling `w192` at shallow `cd=4`**: `+122%` params and `9.39 ms` latency yet worse coupled accuracy than `w128 cd=6`.
- **Subdomain-decoupled coupled loss (`--coupled-loss-mode subdomain`)**: `2×` worse coupled OOD (`4.6×` worse on `abd+cloth`) and blows up ABD orthogonality.
- **Euclidean Newton target MSE (`||x_k - x*||`) without manifold weighting**: Cuts across curved `SO(3)` ortho manifold and degrades ABD orthogonality.
- **Lazy DAT (`d=2..4`) / disabling `--dat-ipc` / cranking `dat_waste_weight`**: Marginal speedup (`1–5%`) with `3×–163×` contact/accuracy regressions.
