# NeDO Hypothesis Queue & Falsified Blacklist

> Read by every Neon Coordinator before spawning a Swarm. Never re-run an item in the Falsified Blacklist unless the underlying physical bottleneck that caused its failure has been provably removed.

## Active Physical Gaps (Priority Queue)
1. **Stiff articulated 6-DOF freezing (`4way` `disp_ratio_key = 0.02–0.20`)**: Verify whether `O(3)`-equivariant Rodrigues coarse transfer + stiffness-twin AMG (`nedo/unified` M10–M13) clears the full `eval-v2.2` & unified 13-scene gate without hurting single-family Tet.
2. **Stiff rod locking (`parachute` `disp_ratio ~ 0.50`)**: Diagnose whether Krylov subspace projection (`M8–M10`) + coarse depth resolves rod-cloth coupling energy transfer.
3. **Contact penetration (`47–92 mm` worst case)**: Evaluate DAT/IPC barrier weighting and multi-frame horizon scheduling against the excess-penetration gate.
4. **Single-family Tet guard regression (`2.10×` on `R3B_4k@15`)**: Balance coupled vs Tet curriculum mix (reference archived patch `archive/stash-lane-a1-tet-curriculum` if needed).

## Proven Keeps (Baked Into Baseline)
- **Same-Graph Coupled Training (`CoupledFamilyAdapter`)**: Eliminated coupled explosions (`0/28`, `13/13` 300f rollout).
- **Zero-Scatter Spectral FiLM (`R3B`, Triton fused)**: Multiplicative per-vertex conditioning across $10^5\times$ stiffness jumps at `+0.00 ms` overhead.
- **Coarse Depth `cd=6` at `w128`**: Strictly Pareto-dominant over `cd=4` and `w192 cd=4` on 48 GB RTX 4090.
- **Two-Stage Short-K Curriculum**: Converge equilibrium manifold at `K=10–25` first, then compress to `K=4,6,8,12`.
- **Hardened `eval-v2.2` + SHA256 Exam Lock + Immutable NFS SHA Checkouts**: Eliminated transcription drift and eval blind spots.

## Falsified / Discarded Blacklist (Do Not Re-Run Blindly)
- **Lagged Hessian (`hessian_interval M>1` via `wp.capture_if`) on 10k Cloth 4090**: Inside CUDA Graph, 15 iters of Warp Cloth Hessian take only `~0.36 ms`; `wp.capture_if` dispatch cancels savings (`<4%` max on `w192`, slower on `w128`).
- **Width scaling `w192` at shallow `cd=4` (`R4A`)**: `+122%` params and `9.39 ms` latency yet strictly worse coupled accuracy than `w128 cd=6` (`~5.4 ms`).
- **Subdomain-decoupled coupled loss (`R2A`)**: `2×` worse than global coupled loss (`4.6×` worse on `abd+cloth`).
- **Additive-only interface features (`R3A` without Spectral FiLM)**: Additive input biases cannot multiplicatively rescale Newton steps across $10^5\times$ stiffness jumps.
- **Legacy `V3_Champion` over-tuned selection**: Regressed Dev `1.20×`, Holdout `1.17×`, single-family Tet `2.31×`, and re-introduced `6` inverted tet frames.
