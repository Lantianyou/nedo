# NeDO V2 Wave-2 & Tier-3 Sealed Holdout Benchmark Specification (`bench_v2`)

> **Purpose**: Expand `bench_v2` with the remaining **4 Tier-2 Coupled Manipulation scenes (Wave 2)** and all **6 Tier-3 Physically Isolated 300-Frame Sealed Holdout scenes**, strictly orthogonal to locked `eval_v2`, Core 13 (`--profile standard`), and Extended Wave 1 (`--profile extended`).

---

## 1. Strict Orthogonality & Isolation Guarantees

1. **Zero edits to `eval_v2`**: `src/nedo/eval/` and `.auto/eval_v2_lock.sha256` are completely untouched (`.auto/eval_lock.py --verify` passes).
2. **Bit-identical 23 existing scenes**: All 13 Core scenes (`UNIFIED_CORE_SCENE_IDS`) and all 10 Extended Wave-1 scenes (`EXTENDED_WAVE1_SCENE_IDS`) preserve identical manifests, full 64-character `spec_sha256` fingerprints, and untouched reference caches under `/data/shared/ref_caches/bench_unified/` and `/data/shared/ref_caches/bench_v2_extended/` (regression-locked in [test_bench_v2_wave2_holdout.py](../tests/test_bench_v2_wave2_holdout.py)).
3. **Isolated profiles & reference caches**:
   - `--profile wave2`: runs the 4 Wave-2 Tier-2 manipulation scenes using `/data/shared/ref_caches/bench_v2_wave2/` and `/data/shared/ref_caches/bench_v2_wave2/baselines_rtx4090.json`.
   - `--profile holdout_sealed`: runs the 6 Tier-3 Sealed Holdout scenes using `/data/shared/ref_caches/bench_v2_holdout_sealed/` and `/data/shared/ref_caches/bench_v2_holdout_sealed/baselines_rtx4090.json`.
4. **Hard Tier-3 sealing gate**: Accessing any Tier-3 scene without `allow_holdout=True` (Python API) or `--allow-holdout` (CLI) immediately raises `PermissionError`. Default `list_manifests(allow_holdout=False)` and all autoresearch loops never read Tier-3 scenes.
5. **Additive modular layout**:
   - [scenes_tier2_wave2.py](../src/nedo/bench_v2/scenes_tier2_wave2.py): 4 Wave-2 manipulation builders + exact analytical penetration/tunneling auditors (`FoldDragClothIPCProblem`, `BeveledScoopClothIPCProblem`, `ProbePokeClothIPCProblem`).
   - [scenes_tier3_holdout.py](../src/nedo/bench_v2/scenes_tier3_holdout.py): 6 Tier-3 300-frame sealed holdout builders + `RotatedChamferSlotClothIPCProblem`.
   - Minimal registration wiring in [manifest.py](../src/nedo/bench_v2/manifest.py), [scenes_batch1.py](../src/nedo/bench_v2/scenes_batch1.py), [reference.py](../src/nedo/bench_v2/reference.py), [scorecard.py](../src/nedo/bench_v2/scorecard.py), [unified.py](../src/nedo/bench_v2/unified.py), and [__init__.py](../src/nedo/bench_v2/__init__.py), with `.auto/bench_v2_lock.sha256` updated via `.auto/repo_lint.py --update-bench-lock`.

---

## 2. Wave-2 Tier-2 Manipulation Suite (4 Scenes)

All 4 scenes enforce `init_penetrations == 0`, exact float32/float64 energy & gradient parity (`rel_e < 1e-3`, `g_diff < 2e-2`), deterministic construction, non-degenerate macroscopic motion, and full-horizon Float64 `DampedNewtonCCD` certification:

| Scene ID | Frames | Verts / DOFs | Contract | Key Physics & Contact Audit |
|---|---:|---:|---|---|
| `manip_cloth_fold_drag` | 150 | 441 / 1,323 | `ipc` (`dat=True`) | `21×21` (`0.35 m`) cloth lifted from `-x` edge in a `130 mm` arc, folded 80% over itself into IPC self-contact (`μ=0.30`), settled, and dragged `+160 mm` across a static watertight table (`FoldDragClothIPCProblem`). |
| `manip_thin_scoop` | 120 | 165 / 495 | `ipc` (`dat=True`) | `15×11` (`0.24×0.16 m`) curled-lip semi-stiff sheet wedged underneath by a moving watertight `11°` beveled rigid blade (`2.2 mm` nose) against a table & backstop, then lifted `+45 mm` (`BeveledScoopClothIPCProblem`, exact extruded convex-prism SDF + swept tunneling audit). |
| `manip_adversarial_poke` | 120 | 225 / 675 | `ipc` (`dat=True`) | `15×15` (`0.26 m`) perimeter-clamped cloth membrane poked `36 mm` deep over 2 cycles by a `36 mm` rigid probe executing bounded high-frequency seeded RL-style multi-axis jitter (`ProbePokeClothIPCProblem`, opposite-face slab-crossing tunneling audit). |
| `manip_overconstrain_jam` | 120 | 484 / 1,452 | `ipc` (`dat=True`) | 4 staggered `11×11` cloth layers (5 simultaneous IPC interfaces) symmetrically compressed to `9.95 mm` (`0.995 d_hat`/gap), sheared `+28 mm` at `μ=0.35`, and released cleanly with zero layer-order inversions. |

### 2.1 Float64 `DampedNewtonCCD` Certification Summary (`/data/shared/ref_caches/bench_v2_wave2/`)

| Scene ID | Status | `T` | `spec_sha256[:16]` | `ref_sha256[:16]` | `max \|g\|_inf` | `max \|g\|_{D^{-1/2}}` | `pen / tun` | Monotone | Macroscopic Motion |
|---|---|---:|---|---|---:|---:|---|---:|---|
| `manip_cloth_fold_drag` | **CERTIFIED** | 150 | `b46bef5edcfab11d` | `db51aaee4f000691` | `1.48e-05` | `3.77e-08` | `0 / 0` | `1.000` | `fold_overlap=1.00`, `drag_dx=137.7 mm`, `rms_disp=193.3 mm` |
| `manip_thin_scoop` | **CERTIFIED** | 120 | `d7bfbb6e8bf477af` | `9609deb6d554ade8` | `1.18e-05` | `3.87e-08` | `0 / 0` | `1.000` | `scoop_lift_dy=46.8 mm`, `scoop_dx=38.7 mm`, `rms_disp=64.9 mm` |
| `manip_adversarial_poke` | **CERTIFIED** | 120 | `40c8f065ef5e3c00` | `e624747335346ebe` | `2.87e-05` | `3.89e-08` | `0 / 0` | `1.000` | `poke_max_depth=36.5 mm`, `end_rms=5.6 mm` |
| `manip_overconstrain_jam` | **CERTIFIED** | 120 | `7c39d7af8c64b39e` | `e1e3513315d73056` | `9.06e-06` | `3.96e-08` | `0 / 0` | `1.000` | `end_rms=9.13 mm`, `peak_rms=9.69 mm` |

---

## 3. Tier-3 Physically Isolated Sealed Holdout Suite (6 × 300f)

All 6 Tier-3 scenes extrapolate simultaneously across **2–4× vertex count**, **up to 10× higher stiffness**, **unseen seeds (`9101..9106`)**, **global `90°` Y-axis SO(3) rotation** (preserving vertical gravity `-y` while breaking axis-aligned feature bias), and **300-frame (5.0 s) horizons**:

| Scene ID | Frames | Verts | Contract | Extrapolation Axes | Short-Horizon Float64 Audit |
|---|---:|---:|---|---|---|
| `holdout_hetero_beam_extrap` | 300 | 400 | `coupled_smooth` | `24×3×3` tet beam, 8 bands `1e3..1e10 Pa` (`1e7:1`), `ν=0.44`, `R_y(90°)` | `CERTIFIED` (`pg=5.17e-09`, `0/0`) |
| `holdout_bilateral_pinch_5layer` | 300 | 845 | `ipc` (`dat=True`) | 5 staggered `13×13` layers (6 IPC interfaces), `k=1.5e4`, 2 pinch-shear-release cycles, `R_y(90°)` | `CERTIFIED` (`pg=2.10e-15`, `0/0`) |
| `holdout_narrow_slide_long` | 300 | 171 | `ipc` (`dat=True`) | `19×9` sheet pulled `3.5 m` at `0.70 m/s` inside `3.2 mm` (`1.6 d_hat`) slot, `k=1.5e4`, `R_y(90°)` | `CERTIFIED` (`pg=3.50e-08`, `0/0`) |
| `holdout_rod_cross_dense` | 300 | 90 | `ipc_rod_ee` (`dat=True`) | `2×45`-vert stiff (`k_stretch=5e5`, `k_bend=0.2`) crossing rods with multi-cycle lateral sweep, `R_y(90°)` | `CERTIFIED` (`pg=3.73e-09`, `0/0`) |
| `holdout_sheet_insert_hires` | 300 | 325 | `ipc` (`dat=True`) | `25×13` sheet pushed `+300 mm` into `90°`-rotated chamfer funnel (`4.8 mm` throat) & retracted, `k=2e4` | `CERTIFIED` (`pg=9.10e-09`, `0/0`) |
| `holdout_adversarial_poke_hires` | 300 | 625 | `ipc` (`dat=True`) | `25×25` clamped membrane (`529` free verts), 5-cycle RL-jitter probe poke, `k=2.5e4`, `R_y(90°)` | `CERTIFIED` (`pg=3.84e-16`, `0/0`) |

---

## 4. Wave-2 Shadow Baseline (NVIDIA RTX 4090, `scout1` Pool)

Evaluated on `NVIDIA GeForce RTX 4090` (`gpu-133:1,2,3`, git checkout `5e80c5441e`, `--no-ledger`) against the certified Float64 references in `/data/shared/ref_caches/bench_v2_wave2/`, comparing:
- **Original NeDO**: `/data/workspace/nedo-foundation/checkpoints/2026-12-05.pt` (`original_nedo_2026_12_05`)
- **NeDO V2 Champion**: `/data/shared/runs/unified/t2_soup_hoi_us1_us2_v3/weights_ema_000200.pt` (`t2_soup_hoi_us1_us2_v3_000200`)
- **Classical Baselines**: `BlockJacobiPCG` and `DampedNewtonCCD` (Protocol A keyframes; cached to `/data/shared/ref_caches/bench_v2_wave2/baselines_rtx4090.json`).

### 4.1 Group Geometric Mean Summary (`manip` — 4 Wave-2 Scenes)

| Budget | Orig NeDO GM | NeDO V2 GM | PCG GM | Newton GM | V2 Gain vs Orig | V2 / Newton | V2 Stage-1 Pass | PCG Stage-1 Pass |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`K=15`** | `7.87e-02` | **`1.18e-04`** | `1.53e-03` | `2.62e-06` | **`668.52×`** | `44.95×` | **4/4 PASS** (`0/0` pen/tun) | **2/4 FAIL** (freeze on scoop & jam) |
| **`K=30`** | `1.14e-02` | **`5.14e-05`** | `1.07e-03` | `1.00e-06` | **`221.48×`** | `51.41×` | **4/4 PASS** (`0/0` pen/tun) | **2/4 FAIL** (freeze on scoop & jam) |

### 4.2 Per-Scene Breakdown at `K=30` (RTX 4090)

| Scene | Gate | Orig NeDO gap | NeDO V2 gap | PCG gap | Newton gap | V2 / Newton | `pen/tun` | `disp` | ms (V2 / PCG / Newt) | EqAcc Spdup (PCG / Newt) |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `manip_cloth_fold_drag` | **PASS** | `7.45e-03` | `1.04e-03` | `3.21e-02` | `4.82e-07` | `1039.79×` | `0/0` | `1.00` | `243.2 / 327.2 / 5962.0` | `1.35× / 9.39×` |
| `manip_thin_scoop` | **PASS** | `2.26e-02` | `6.72e-03` | `9.19e-02` | `0.00e+00` | `6717.68×` | `0/0` | `1.11` | `261.1 / 318.6 / 5370.8` | `1.22× / 10.52×` |
| `manip_adversarial_poke` | **PASS** | `1.56e-03` | **`2.51e-09`** | `2.73e-10` | `2.96e-10` | **`1.00×`** | `0/0` | `0.87` | `219.8 / 572.2 / 4708.7` | **`3.36× / 12.77×`** |
| `manip_overconstrain_jam` | **PASS** | `6.40e-02` | **`1.84e-07`** | `4.39e-04` | `4.35e-08` | **`1.00×`** | `0/0` | `1.40` | `238.0 / 988.9 / 12789.2` | `0.86× / 26.04×` |

### 4.3 Per-Scene Breakdown at `K=15` (RTX 4090)

| Scene | Gate | Orig NeDO gap | NeDO V2 gap | PCG gap | Newton gap | V2 / Newton | `pen/tun` | `disp` | ms (V2 / PCG / Newt) | EqAcc Spdup (PCG / Newt) |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `manip_cloth_fold_drag` | **PASS** | `5.69e-02` | `1.47e-02` | `1.01e-01` | `4.52e-07` | `14658.30×` | `0/0` | `1.03` | `125.4 / 143.4 / 2622.6` | `1.14× / 7.83×` |
| `manip_thin_scoop` | **PASS** | `4.71e-02` | `1.31e-02` | `1.15e-01` | `4.70e-05` | `278.40×` | `0/0` | `0.66` | `135.6 / 159.3 / 2529.6` | `1.17× / 11.17×` |
| `manip_adversarial_poke` | **PASS** | `5.48e-02` | **`3.38e-09`** | `2.70e-10` | `1.23e-07` | **`1.00×`** | `0/0` | `1.18` | `114.5 / 300.1 / 2138.1` | **`3.38× / 12.41×`** |
| `manip_overconstrain_jam` | **PASS** | `2.60e-01` | **`2.43e-07`** | `4.70e-04` | `4.38e-08` | **`1.00×`** | `0/0` | `0.78` | `122.0 / 442.8 / 5901.2` | `0.88× / 25.83×` |

### 4.4 Diagnostic Takeaways
- **Strong discrimination & zero freeze-cheating**: `BlockJacobiPCG` fails Stage-1 hard gates on `manip_thin_scoop` (`disp=0.42`) and `manip_overconstrain_jam` (`disp=0.19`), whereas NeDO V2 passes **4/4** at both `K=15` and `K=30` with strictly `0/0` penetrations/tunneling and `221×–669×` lower energy gap than Original NeDO.
- **Exact Newton parity already reached on 2/4 Wave-2 scenes**: `manip_adversarial_poke` (`2.51e-09`, `12.8×` eq-acc speedup over Newton) and `manip_overconstrain_jam` (`1.84e-07`, `26.0×` eq-acc speedup over Newton) achieve `1.00×` Newton parity even at `K=15`.
- **Two crisp next-frontier headroom targets**: `manip_cloth_fold_drag` (`1,040×` Newton gap at `K=30`) and `manip_thin_scoop` (`6,718×` Newton gap at `K=30`) — both involving large-displacement free-sheet frictional sliding/peeling with rapidly evolving cloth-body & self-contact topology — remain completely unsaturated and expose clear solver/training headroom for subsequent iterations.

---

## 5. CLI Usage

```bash
# Run Wave-2 shadow evaluation against cached RTX-4090 baselines (never touches standard/extended caches):
.venv/bin/python scripts/bench.py --cluster --profile wave2 \
    --anchor-ckpt /data/workspace/nedo-foundation/checkpoints/2026-12-05.pt \
    --ckpt /data/shared/runs/unified/t2_soup_hoi_us1_us2_v3/weights_ema_000200.pt \
    --name champion_wave2_shadow --no-ledger --pool gpu-133:1,gpu-133:2,gpu-133:3

# Run Tier-3 Sealed Holdout (explicit --allow-holdout required; forbidden in autoresearch):
.venv/bin/python scripts/bench.py --cluster --profile holdout_sealed --allow-holdout \
    --build-baselines --newton-proto-a-only \
    --anchor-ckpt /data/workspace/nedo-foundation/checkpoints/2026-12-05.pt \
    --ckpt /data/shared/runs/unified/t2_soup_hoi_us1_us2_v3/weights_ema_000200.pt \
    --name champion_tier3_sealed --no-ledger --pool gpu-133:1,gpu-133:2,gpu-133:3
```
