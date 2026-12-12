# NeDO Unified Mainline Handoff (`main`)

> **Single Source of Truth** for the unified NeDO engineering + research mainline (`main`, promoted from `nedo/unified`).
> Updated after achieving **first-ever `K=30` ALL PASS (13/13 Stage-1 Hard Gates GREEN + 33×–385× better than `BlockJacobiPCG` across all 4 Tier-1 groups)**.

---

## 1. What Is Already Merged & Verified on `main` (baseline unified HEAD `1ff698a` -> `da88b87`)

| Component | Commit | Verified Status |
|---|---|---|
| Clean `iter 0` cloth untangle against `body_next` + `1e6` Tet `precond_h025/h050` + BPTT + `submit.py` `setsid` fix | `42ac3a0`, `da2642a` | Step-1 `bp`: `17,633 -> 7` (**2,500×**), DAT `cf`: `0.131 -> 0.007` (**18×**) |
| CUDA-graph-safe Newton trust-region (`C_trust=16/128`) + 1D posterior secant backtrack guard | `1c2437c` | `contact_filter` `1.35e-2 -> 1.58e-6..3.25e-6` (**4,100×–8,500×**), `.auto/checks.sh` 6/6 PASS |
| H-scale-normalized Krylov `s3_err` (`+0.5*sqrt(sn_d*yn_d)`) + frame-boundary backtrack gate | `794c46d` | Eliminated false mid-frame Krylov resets (`spec_hetero_beam`: `0.477 -> 0.610`), **first-ever `K=30` ALL PASS** |
| Exact Galerkin Krylov step on clean SPD subspaces (`multigrid.py` + `coupled.py` parity) | `c0cc81a` | `friction_time` `-34%` (`1.32e-3 -> 8.74e-4`), `rot` `-27°` (`157° -> 130°`), `.auto/checks.sh` 6/6 PASS |
| Frame-boundary gate on `_apply_momentum_conservation_single` (`ext_force_seen` latch) | `1ff698a` | Reduced `cnt_bilateral_pinch` lateral drift & halved `pos_nrmse`, `.auto/checks.sh` 6/6 PASS |
| Earlier foundation stack: O(3) compat, `stiffness_twin_amg`, Triton `_jacobi_eigh_small`, `sync_ddp_k_steps`, Krylov wraparound guard, 13-scene `bench_v2.0-unified`, SHA-immutable `submit.py` | `204f204`..`70fc262` | `.auto/checks.sh` 6/6 PASS, 15/15 SHA256 exam lock PASS |

- **Eval lock**: All 15 archival `src/nedo/eval/` files remain untouched (`eval_lock.py --verify` 15/15 PASS); `src/nedo/bench_v2/*` untouched.
- **Read-Only Certified Refs & RTX-4090 Baselines**: `/data/shared/ref_caches/bench_unified/baselines_rtx4090.json` is complete for all 13/13 scenes (`K=15, 30`). Do NOT overwrite.
- **Note on NFS shard dirs**: Pre-create `/data/shared/runs/unified/bench/<name>_<profile>/shards` via `ssh gpu-130 "mkdir -p ..."` before calling `submit.py bench` to avoid transient parallel `mkdir` races on NFS.

---

## 2. Cluster Topology & Standard Commands (23 Healthy 48GB RTX 4090s)

- **4× 4-GPU PCIe x16 DDP Lanes**: `lane0` (`gpu-130:0-3`, 29910), `lane1` (`gpu-130:4-7`, 29911), `lane2` (`gpu-131:0,3,4,5`, 29912), `lane3` (`gpu-133:4-7`, 29913).
- **6-GPU Eval Pool**: `gpu-131:1,2,6` + `gpu-133:1,2,3`.
- **Exclusive Latency Slot**: `gpu-133:0` (keep idle except for 2–5 min E2E latency tests).

```bash
# Live 3-node GPU & lane availability
.venv/bin/python scripts/cluster/submit.py status

# Launch 4-GPU DDP training from immutable commit SHA (never manual rsync)
.venv/bin/python scripts/cluster/submit.py train --name <exp> --lane auto -- <generalist.py flags...>

# Run unified 13-scene parallel benchmark (~95-105s on 6 eval GPUs)
ssh gpu-130 "mkdir -p /data/shared/runs/unified/bench/<exp>_standard/shards"
.venv/bin/python scripts/cluster/submit.py bench --name <exp> --profile standard --ckpt <ckpt>

# Log metrics directly from bench_summary.json (never hand-transcribe)
.venv/bin/python scripts/research/log_exp.py --exp-id <exp> --decision KEEP|DISCARD --hypothesis "..." --sha <sha> --metrics-json <json>
```

---

## 3. Mainline Champion & Progression Table (RTX 4090, 13-Scene `standard`, `K=30`)

> **Milestone Summary**: All 3 original handoff priorities are achieved:
> 1. Classical RTX-4090 PCG/Newton baseline cache finalized (`13/13` scenes).
> 2. `iter 0` cloth penetration cured (`17,633 -> 7`), DAT waste dropped `0.12/0.17 -> 0.00/0.00–0.01`, `contact_filter` improved **>2,600×** (`1.35e-2 -> 3.5e-6..5.1e-6`).
> 3. **Stage-1 Hard Gates (`Tier-0` + `IPC0` + `NonFrz`) ALL GREEN (13/13, 0 violations)** at `K=30`, beating `BlockJacobiPCG` on **all 9/9 Tier-1 scenes individually** and **33×–385× across all 4 group geometric means**, with `nonlin_coupled_4way` rigid rotation cut to `19.6°–27.6°` (vs PCG `56.1°`).

| Model (`K=30`) | SHA | Gate (Viols) | `spec_lock` | `nonlin` | `contact` | `time` | vs PCG (`s/n/c/t`) | `4way / ldt rot` | `hetero / pinch disp` | DAT `clip/wN/wT` | Checkpoint |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `v2_dat_c3` (old anchor) | `70fc262` | FAIL (2) | `2.00e-04` | `1.72e-02` | `1.35e-02` | `7.46e-04` | `0.04/0.10/49.6/0.00x` | `32° / 167°` | `0.355 / 2.222` | `0.03/0.12/0.17` | `/data/shared/runs/v2_scout/v2_dat_c3/weights_ema_001000.pt` |
| `u1_unified_all_2k_kfix` | `794c46d` | **PASS (0)** | `9.82e-05` | `1.52e-03` | `4.57e-06` | `1.32e-03` | `0.02/0.01/0.02/0.01x` | `30.9° / 157.3°` | `0.577 / 1.335` | `0.00/0.01/0.01` | `/data/shared/runs/unified/u1_unified_all/weights_ema_002000.pt` |
| `u1_unified_all_2k_galerkin` | `c0cc81a` | **PASS (0)** | `9.07e-05` | `2.15e-03` | `4.73e-06` | `8.74e-04` | `0.02/0.01/0.02/0.00x` | `32.6° / 130.0°` | `0.581 / 1.303` | `0.00/0.01/0.01` | `/data/shared/runs/unified/u1_unified_all/weights_ema_002000.pt` |
| **`u2_h050_k15_coupled_up_2k`** *(Champion)* | `1ff698a` | **PASS (0)** | **`8.55e-05`** | **`1.32e-03`** | **`5.11e-06`** | **`1.03e-03`** | **`0.02/0.01/0.02/0.01x`** | `27.6° / 161.8°` | **`0.618 / 1.208`** | **`0.00/0.00/0.01`** | `/data/shared/runs/unified/u2_h050_k15_coupled_up/weights_ema_002000.pt` |
| **`u2_h025_k15_coupled_up_2k`** *(Time/K15 Champ)* | `1ff698a` | **PASS (0)** | `9.29e-05` | `1.64e-03` | `9.53e-06` | **`4.54e-04`** | **`0.02/0.01/0.03/0.00x`** | `27.1° / 136.7°` | **`0.616 / 1.272`** | `0.00/0.01/0.01` | `/data/shared/runs/unified/u2_h025_k15_coupled_up/weights_ema_002000.pt` |
| `u2_h050_k15_2k` *(Accuracy Record)* | `1ff698a` | FAIL (1) | **`7.79e-05`** | **`1.21e-03`** | **`3.52e-06`** | `7.07e-04` | `0.02/0.01/0.01/0.00x` | **`19.6°`** `/ 153.4°` | **`0.646`** `/ 1.787` | `0.00/0.01/0.01` | `/data/shared/runs/unified/u2_h050_k15/weights_ema_002000.pt` |

- **K-Scaling Contraction (`GM(K=30) / GM(K=15)`)**:
  - `u2_h050_k15_coupled_up_2k`: `0.111 / 0.055 / 0.063 / 0.597` (`K=15` only 2 violations left: `spec_hetero_beam=0.247`, `canary_se3_free=0.126`).
  - `u2_h025_k15_coupled_up_2k`: `0.124 / 0.070 / 0.057 / 0.193` (`K=15` `spec_hetero_beam=0.440`, `canary_se3_free=0.102`).

---

## 4. Next-Session Priority Plan (Start Fresh Thread From Here)

1. **Drive `time_large_dt_coupled` Rigid Rotation Below `25°` (Currently `125°–162°` vs `nonlin_coupled_4way` `19.6°–27.6°`)**:
   - Build a procedural odd-resolution `coupled_ref_cache` (strictly disjoint from all eval scenes) and test `--coupled-disp-weight 0.3–0.5` warm-started from `u2_h050_k15_coupled_up/weights_ema_002000.pt`, **and/or** add stale-secant decay/windowing in Krylov when large mid-frame rotation alters `H(x)` between `it=0..5` and `it=15..29`.
2. **Clear `K=15` Stage-1 Hard Gates (ALL PASS at BOTH `K=15` and `K=30`)**:
   - Only 2 tiny gaps remain at `K=15` (`canary_se3_free ang_mom: 0.102–0.126` vs `<=0.10`, and `spec_hetero_beam disp: 0.247–0.440` vs `>=0.55`).
3. **Lock `cnt_bilateral_pinch` Deterministically Near `~1.05` Across All Models**:
   - Add an absolute force floor (`dG > 1e-2`) on `ext_now` in `_apply_momentum_conservation_single` so `1e-5` edge noise during body-advance never latches `ext_force_seen=[True, True, True]` on unforced horizontal `(x, z)` axes (this would also immediately turn `u2_h050_k15_2k`'s all-time accuracy record into `K=30` ALL PASS!).
4. **Certified Exclusive Latency Profile (`--profile full` on `gpu-133:0`)**:
   - Benchmark E2E `step_wall_ms` of `u2_h050_k15_coupled_up_2k` vs `BlockJacobiPCG` and `DampedNewtonCCD`.

### Session Hygiene Rules
- **Immutable Exam**: Never edit `src/nedo/eval/*` or `src/nedo/bench_v2/*`; keep `.auto/eval_lock.py --verify` 15/15 PASS.
- **No Manual Transcription**: Always ingest `bench_summary.json` via `scripts/research/log_exp.py`.
- **Zero Polling / Zero Manual `rsync`**: Use `scripts/cluster/submit.py` and reactive waits.
