# NeDO Unified Mainline Handoff (`nedo/unified`)

> **Single Source of Truth** for the unified NeDO engineering + research mainline.
> All legacy V4/v2 parallel threads and split worktrees have been retired and merged onto `nedo/unified`.

---

## 1. What Is Already Merged & Verified on `nedo/unified`

| Component | Source / Commit | Verified Status |
|---|---|---|
| O(3)-Equivariant Multigrid (`--equivariant-vec`, `--equiv-rigid-scale`, `--equiv-scale-gap`) + `tet_benchmarks` compat hook | `v4/capability-ratchet` (`204f204`) | `.auto/checks.sh` 6/6 PASS |
| `stiffness_twin_amg` pure closed-neighborhood rigid-clique isolation | `7bdef1f` | 16/16 ABD scenes exact |
| Triton single-block CUDA-graph-safe `_jacobi_eigh_small` | `695a93b` | 10k cloth E2E **4.22×**, Krylov Graph **18.3×**, Dev-20 parity PASS |
| DDP rank-0 `sync_ddp_k_steps` broadcast (`--sync-k-steps`, default ON) | `11014be` | Eliminates 21.6% DDP barrier idle wait |
| Krylov `K>m` ring-buffer wraparound guard (Weyl floor + `alpha_mr`) & empty-buffer secant fix | `82b6844` | `m=16/8 × K=30` blowup `45.48 -> 0.45`, 0 exploded |
| First-principles Unified 13-Scene Parallel Benchmark (`nedo.bench_v2.unified` + `scripts/bench.py`) | `70fc262` | Float64-certified refs + cached RTX-4090 PCG/Newton baselines + `K`-scaling |
| SHA-immutable 3-node Cluster Orchestrator (`scripts/cluster/sync_sha.sh`, `scripts/cluster/submit.py`) | `70fc262` | Zero manual `rsync`, zero hardcoded GPU collisions |

- **Eval lock**: All 15 archival `src/nedo/eval/` files remain untouched (`eval_lock.py --verify` 15/15 PASS).
- **Primary daily benchmark**: Use **`scripts/bench.py`** (13 Float64-certified scenes across all 4 physics families + 4-way coupling + IPC/DAT contact + cached PCG/Newton baselines). Legacy `eval_v2` is archival only.

---

## 2. Cluster Topology & Standard Commands (23 Healthy 48GB RTX 4090s)

- **4× 4-GPU PCIe x16 DDP Lanes**:
  - `lane0`: `gpu-130:0,1,2,3` (port `29910`)
  - `lane1`: `gpu-130:4,5,6,7` (port `29911`)
  - `lane2`: `gpu-131:0,3,4,5` (port `29912`) — *`gpu-131` recovered, 7/7 healthy GPUs, NCCL verified*
  - `lane3`: `gpu-133:4,5,6,7` (port `29913`, flex/overflow DDP)
- **6-GPU Eval Pool**: `gpu-131:1,2,6` + `gpu-133:1,2,3`
- **Exclusive Latency Slot**: `gpu-133:0` (keep idle except for 2–5 min E2E latency tests)

### Standard Workflows (NEVER `rsync` manually; NEVER hardcode busy GPUs)
```bash
# 1. Check live 3-node GPU & lane availability
.venv/bin/python scripts/cluster/submit.py status

# 2. Launch 4-GPU DDP training from immutable commit SHA + zero-poll auto-bench watcher
.venv/bin/python scripts/cluster/submit.py train \
  --name <exp_name> --lane auto --auto-bench fast -- \
  <generalist.py flags...>

# 3. Run unified parallel benchmark across 6 eval GPUs (~1-3 min)
#    Profiles: fast (K=30 Stage 1), standard (K=15,30 Stage 2 + rho_K), full (+ E2E speed)
.venv/bin/python scripts/cluster/submit.py bench \
  --name <exp_name> --profile standard \
  --ckpt /data/shared/runs/unified/<exp_name>/weights_ema_003000.pt
```
- **Unified Experiment Ledger**: `/data/shared/runs/unified/experiments.jsonl`
- **Read-Only Certified Refs & Baselines**: `/data/shared/ref_caches/bench_unified/` (DO NOT overwrite or delete)

---

## 3. Anchor Checkpoints & First-Principles Unified Baseline Table (RTX 4090, 13-Scene `standard`, `K=15,30`)

> **Major First-Principles Finding** (measured in **48–68 seconds** across 13 GPUs on `nedo/unified`):
> **`v2_dat_c3`** (1k steps with `--dat-ipc`) **beats BOTH `M10b_3k` (1.3×–5.5× across all 4 groups!) AND `M12a_4k` (100×–70,000×!)** on real orthogonal physics (`K=30` passes **4/4 Tier-0 Canaries + IPC 0-Pen**, strictly monotone `K`-scaling `rho_K = 0.042/0.306/0.005/0.312`, only 2 non-freeze violations left: `spec_hetero_beam disp=0.355` and `cnt_bilateral_pinch disp=2.22`). Meanwhile `M12a_4k` (O(3)-equivariant) drifted `19.9 mm` on `canary_equilibrium` and collapsed on `nonlin_lowfreq` (`19.0`) & `contact_filter` (`965`). **Start the unified mainline from `v2_dat_c3` (or `M10b_3k`), NOT `M12a_4k`!**

| Anchor (`K=30`) | Wall | Tier-0 | IPC0 | NonFrz | `spec_lock` | `nonlin` | `contact` | `time` | `rho_K` (`15→30`) | DAT `clip/wN/wT` | Checkpoint Path |
|---|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| **`v2_dat_c3`** | 52.0s | **PASS** | **PASS** | FAIL (2) | **`2.00e-04`** | **`1.72e-02`** | **`1.35e-02`** | **`7.46e-04`** | **`0.042/0.306/0.005/0.312`** | **`0.03/0.12/0.17`** | `/data/shared/runs/v2_scout/v2_dat_c3/weights_ema_001000.pt` |
| **`M10b_3k`** | 48.3s | **PASS** | **PASS** | FAIL (2) | `3.27e-04` | `2.30e-02` | `7.46e-02` | `1.52e-03` | `0.053/0.303/0.007/0.223` | `0.04/0.12/0.19` | `/data/shared/runs/v4_auto/V4_M10b_hnorm_resenc/weights_ema_003000.pt` |
| `M12a_4k` | 68.3s | FAIL | **PASS** | FAIL (8) | `9.22e-04` | `1.90e+01` | `9.65e+02` | `1.43e-01` | `0.033/1.008/0.218/0.283` | `0.01/0.15/0.19` | `/data/shared/runs/v4_auto/V4_M12a_equiv_o3/weights_ema_004000.pt` |
| `M13a_1k` | — | — | — | — | — | — | — | — | — | — | `/data/shared/runs/v4_auto/V4_M13a_equiv_srigid/weights_ema_001000.pt` |

---

## 4. Disproved Directions & Known Bottlenecks (DO NOT Waste Compute Re-Testing)

1. **Lazy DAT (`d=2..4`)**: Only saves 1.3–2.3% runtime while amplifying penetration/gRMS by 3×–163×.
2. **Disabling `--dat-ipc` / reverting to `cubic`**: Saves only 2.9–5.2% training time while blowing up cloth contact.
3. **Cranking `dat_waste_weight` without contact-observable input features**: Hurts convergence before the network can see contact geometry.
4. **Why `M13` training ran at `4.18 s/step`**: Verified in 30-step smoke test on `nedo/unified` (`skip=0`): the remaining bottleneck during training is eager (un-fused) `EquivariantMultigridOptimizer` over `--bptt-unroll --unroll-steps 24` plus `cloth` hitting `dr=28.8` DAT refreshes/step and `bp=2364` iter-0 body penetrations. Fixing `iter 0` initial penetration directly attacks BOTH physics quality AND training throughput!

---

## 5. First-Priority Research Plan for the Unified Mainline

1. **Step 1 — Finalize Classical Baseline Cache (1s)**: Once all 13 shards in `/data/shared/runs/unified/bench/classical_baselines_standard/shards/` finish, run:
   ```bash
   .venv/bin/python scripts/bench.py --cluster --merge-shards --build-baselines --profile standard --name classical_baselines
   ```
   to populate `/data/shared/ref_caches/bench_unified/baselines_rtx4090.json` so every subsequent run automatically reports `vs PCG` and `vs Newton` accuracy & wall-clock ratios.
2. **Step 2 — Cure `iter 0` Initial Penetration & Validate Clean DAT Gradients (Highest ROI, 3-Lane Parallel)**:
   - Audit and fix the 100% body / ~77% cloth-cloth `iter 0` penetration in the training episode pool (`src/nedo/data/dataset.py`, `src/nedo/collision/body.py`, `src/nedo/train/multiphysics/adapters.py`).
   - Warm-start from `v2_dat_c3` / `M10b_3k` (the clear unified-bench leaders) and run clean ablations in parallel across `lane0` + `lane1` + `lane2`, targeting `cnt_bilateral_pinch` non-freeze (`disp=2.22 -> [0.55, 1.55]`) and cutting DAT `waste_N/waste_T` (`0.12/0.17`).
3. **Step 3 — Solve the Final 2 Hard Physics Gaps (`spec_hetero_beam` freeze & 4-way rigid rotation)**:
   - Diagnose why `v2_dat_c3` / `M10b_3k` partially freezes on `spec_hetero_beam` (`10^6×` stiffness contrast, `disp=0.355`) and drifts on 4-way rigid rotation (`139–167°`), and drive **Stage-1 Hard Gates (`Tier-0` + `IPC 0-Pen` + `Non-Freeze`) ALL GREEN** with all 4 Tier-1 groups decisively beating `BlockJacobiPCG` and `rho_K < 1.0`.
4. **Session Hygiene Rule (Mandatory)**:
   - **Milestone Relay**: After completing 1–2 major milestones (or reaching ~400–500 items), update this handoff doc + `experiments.jsonl` and start a fresh thread. Never accumulate 3,000-item monolithic threads.
   - **Zero Polling**: Use `submit.py train --auto-bench fast` / event-driven waits rather than 15-minute LLM timer loops.
   - **No Bureaucracy**: Report raw metrics, wall-clock, `vs PCG`/`vs Newton` ratios, and artifact paths concisely.
