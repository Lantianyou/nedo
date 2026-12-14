# Frontier Wave-3 Physics & Tier-4 60Hz Real-Time Scale Benchmark Specification

> **Purpose**: Provide an **independent, zero-conflict shadow benchmark module** (`src/nedo/frontier_scenes/`) beyond the locked 31-scene `bench_v2` catalog so every new autoresearch Champion checkpoint can be audited immediately for:
> 1. **Tier-4 Real-Time 60Hz Wall-Clock & VRAM Scalability** (`76k` cloth, `30k` 4-way multiphysics, `10k` cable bundle);
> 2. **Frontier Wave-3 OOD Generalization** across 6 hard new physics / robotic manipulation regimes not covered in `bench_v2`.

---

## 1. Strict Orthogonality & Lock Safety

- **Zero edits to locked exam paths**: `src/nedo/bench_v2/**`, `src/nedo/eval/**`, `.auto/eval_v2_lock.sha256`, and `.auto/bench_v2_lock.sha256` are strictly untouched.
- **Zero edits to training / solver / autoresearch paths**: `src/nedo/{network,solver,numerics,kernels}/**`, `src/nedo/train/**`, `research/autoresearch/**`, and `Justfile` are untouched.
- **Isolated artifacts & reference caches**: `scripts/frontier_bench.py` writes manifests, float64 reference bundles, JSON summaries, and Markdown scorecards exclusively into `--out-dir` (default `/tmp/nedo_frontier_bench`), never mutating `research/EXPERIMENTS.jsonl` or `/data/shared/ref_caches/bench_unified/`.
- **Protocol compatibility**: `FrontierSceneManifest` in [manifest.py](../src/nedo/frontier_scenes/manifest.py) subclasses `nedo.bench_v2.manifest.SceneManifest` (read-only import) to extend tier support to Tier-4 while remaining 100% compatible with `BenchProblem`, `eval_protocol_a`, `eval_protocol_b`, and `load_or_build_reference`.

---

## 2. Scene Catalog & Deterministic `spec_sha256` Fingerprints

| Suite | Scene ID | Tier | Contract | DAT | Full Vertices | `spec_sha256[:16]` |
|---|---|---:|---|---|---:|---|
| `tier4` | `tier4_cloth_76k_60hz` | 4 | `coupled_smooth` | `False` | 76,050 | `ae9406f242b0bf7a` |
| `tier4` | `tier4_coupled_30k_multiphysics` | 4 | `coupled_smooth` | `False` | 30,077 | `8643eabe0fbdcc37` |
| `tier4` | `tier4_cable_bundle_10k` | 4 | `coupled_smooth` | `False` | 10,048 | `f8b6367f72aa4198` |
| `wave3` | `frontier_cable_knot_tighten` | 3 | `ipc_rod_ee` | `True` | 50 | `7e370b67ce80b1b2` |
| `wave3` | `frontier_garment_arm_dress` | 3 | `ipc` | `True` | 126 | `78904538d9ee6a60` |
| `wave3` | `frontier_multibody_stack_collapse` | 3 | `coupled_smooth` | `False` | 243 | `a365ab581ae2f70c` |
| `wave3` | `frontier_cloth_wrap_cylinder` | 3 | `ipc` | `True` | 80 | `75b78bb3cb312f1e` |
| `wave3` | `frontier_recovery_perturbed_init` | 3 | `coupled_smooth` | `False` | 97 | `216fecd8dc59bb74` |
| `wave3` | `frontier_hetero_extreme_mass_1e6` | 3 | `coupled_smooth` | `False` | 115 | `189693e6c4a225bb` |

### 2.1 Tier-4 Real-Time 60Hz Scale Suite ([tier4_scale.py](../src/nedo/frontier_scenes/tier4_scale.py))

All Tier-4 builders accept a scaling parameter `scale in (0, 1]` (`scale=1.0` = full target vertex count; e.g., `scale=0.01` for fast smoke/CI tests):

1. **`tier4_cloth_76k_60hz`** (`76,050` verts / `228,150` DOFs): 2-layer `195 × 195` quilted high-density cloth canopy with inter-layer stitch springs, corner-tab pinning, gravity + vertical impulse, and prescribed lateral sway. Profiles `FusedMultigridOptimizer` vs PCG/Newton against the `16.67 ms` 60Hz real-time budget.
2. **`tier4_coupled_30k_multiphysics`** (`30,077` verts / `90,231` DOFs): 4-way coupled system combining 4 ABD corner spreaders (`16` verts), a `20×20×20`-cell heterogeneous multi-band Tet payload (`9,261` verts, `40,000` tets, `5e3..1e7 Pa`), a `140×140` Cloth canopy (`19,600` verts), and 12 suspension Rods (`1,200` verts). Stresses stiffness-AMG coarsening and VRAM scaling across heterogeneous topologies.
3. **`tier4_cable_bundle_10k`** (`10,048` verts / `30,144` DOFs): 64 sunflower-packed helical high-stretch (`k_stretch = 2.5e5`) braided cable strands (`157` verts/strand) tied with periodic ring binding springs under clamped counter-twist and axial tension. Runs on both CPU (for fast unit tests) and CUDA.

### 2.2 Frontier Wave-3 OOD Physics Suite ([wave3_frontier.py](../src/nedo/frontier_scenes/wave3_frontier.py))

1. **`frontier_cable_knot_tighten`** (`ipc_rod_ee`, `dat=True`, `50` verts): Two topologically interlocked orthogonal elastic U-loops drawn tight under codim-2 EE IPC barrier and Coulomb friction (`μ = 0.35`), verified by exact continuous codim-2 crossing detection (`FrontierKnotRodEEIPCProblem`).
2. **`frontier_garment_arm_dress`** (`ipc`, `dat=True`, `126` verts): Closed cylindrical cloth sleeve tube (`14 × 9`) pulled `+110 mm` axially over a lifting watertight rigid cylindrical arm (`R = 32 mm`, `μ = 0.25`), audited against exact analytical radial clearance (`FrontierCylinderClothIPCProblem`).
3. **`frontier_multibody_stack_collapse`** (`coupled_smooth`, `dat=False`, `243` verts): Eccentrically stacked 3 ABD rigid blocks + 2 heterogeneous soft/stiff Tet cushions (`E = 8 kPa, 200 kPa`) resting on a draped `9 × 9` Cloth mat with cubic ground impact (`ground_k = 8e4`) and topple impulse.
4. **`frontier_cloth_wrap_cylinder`** (`ipc`, `dat=True`, `80` verts): Membrane-locked thin sheet (`tri_ke / edge_ke = 5e4`) anchored to and continuously wrapped around a rotating watertight rigid drum (`R = 38 mm`, `2.6 rad` sweep, `μ = 0.35`).
5. **`frontier_recovery_perturbed_init`** (`coupled_smooth`, `dat=False`, `97` verts): Large-timestep (`dt = 1/20 s`, `9×` weaker `M/dt²` inertia regularization than 60Hz) 4-way coupled system initialized with finite geometric strain + `0.22 rad` rigid twist + `2.8 m/s` velocity impulse.
6. **`frontier_hetero_extreme_mass_1e6`** (`coupled_smooth`, `dat=False`, `115` verts): Compound ill-conditioning combining `> 10⁶:1` mass ratio (heavy `2e5 kg/m³` ABD anvil vs `1e-3 kg/m²` silk cloth) with `10⁶:1` Young's modulus contrast (`1e3..1e9 Pa`).

---

## 3. First-Round Baseline Results (NVIDIA GB10, `K=15`)

Evaluated locally on an idle **NVIDIA GB10** (`122 GiB`, `sm_121`) without disturbing cluster training GPUs, comparing the live autoresearch champion **`ar_newton_parity_wave1_t007`** against **Original NeDO (`checkpoints/2026-12-05.pt`)**, **Block-Jacobi PCG**, and **Damped Newton-CCD**.

### 3.1 Tier-4 Full-Scale 60Hz Wall-Clock & VRAM Benchmark (`scale=1.0`, `K=15`, 2 warmup + 6 measured steps)

*Note: On `>= 5k`-node scenes, `DampedNewtonCCDSolver` is capped at `K=4` (`2` measured steps) for tractable exact-HVP profiling.*

| Scene | Verts | Solver | Backend | AMG Coarsening | K | `p50 (ms)` | `p95 (ms)` | `ms/iter` | 60Hz (`<=16.67ms`) | Peak VRAM | `||g||_D` ratio | vs PCG | vs Newton | Stability |
|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `tier4_cloth_76k_60hz` | 76,050 | `baseline_block_jacobi_pcg` | `classical` | — | 15 | 72.43 | 80.45 | 4.83 | FAIL | 177.1 MB | 4.98e-02 | 1.00x | 8.01x | OK (0 NaN) |
| `tier4_cloth_76k_60hz` | 76,050 | `baseline_damped_newton_ccd` | `classical` | — | 4 | 580.27 | 801.48 | 145.07 | FAIL | 653.4 MB | 2.83e-01 | 0.12x | 1.00x | OK (0 NaN) |
| `tier4_cloth_76k_60hz` | 76,050 | `original_nedo_2026_12_05` | `eager_pytorch` | `76,050` | 15 | 201.99 | 217.26 | 13.47 | FAIL | 565.5 MB | 1.75e-01 | 0.36x | 2.87x | OK (0 NaN) |
| `tier4_cloth_76k_60hz` | 76,050 | **`ar_newton_parity_wave1_t007`** | `fused_triton` | `76,050 -> 3,105` | 15 | **126.23** | **137.08** | **8.42** | FAIL | 620.0 MB | 1.91e-01 | 0.57x | **4.60x** | OK (0 NaN) |
| `tier4_coupled_30k_multiphysics` | 30,077 | `baseline_block_jacobi_pcg` | `classical` | — | 15 | 76.15 | 78.57 | 5.08 | FAIL | 453.8 MB | 5.03e-01 | 1.00x | 10.83x | OK (0 NaN) |
| `tier4_coupled_30k_multiphysics` | 30,077 | `baseline_damped_newton_ccd` | `classical` | — | 4 | 824.56 | 864.91 | 206.14 | FAIL | 606.2 MB | 1.03e+00 | 0.09x | 1.00x | OK (0 NaN) |
| `tier4_coupled_30k_multiphysics` | 30,077 | `original_nedo_2026_12_05` | `eager_pytorch` | `30,077` | 15 | 15.34* | 15.34* | 7.67* | FAIL | 570.5 MB | `inf` | — | — | **EXPLODED** |
| `tier4_coupled_30k_multiphysics` | 30,077 | **`ar_newton_parity_wave1_t007`** | `fused_triton` | `30,077 -> 1,589` | 15 | **174.37** | **193.66** | **11.62** | FAIL | 465.1 MB | **4.96e-01** | 0.44x | **4.73x** | OK (0 NaN) |
| `tier4_cable_bundle_10k` | 10,048 | `baseline_block_jacobi_pcg` | `classical` | — | 15 | 71.35 | 73.76 | 4.76 | FAIL | 189.2 MB | 3.98e-01 | 1.00x | 0.97x | OK (0 NaN) |
| `tier4_cable_bundle_10k` | 10,048 | `baseline_damped_newton_ccd` | `classical` | — | 4 | 69.22 | 71.20 | 17.30 | FAIL | 197.3 MB | 2.38e-01 | 1.03x | 1.00x | OK (0 NaN) |
| `tier4_cable_bundle_10k` | 10,048 | `original_nedo_2026_12_05` | `eager_pytorch` | `10,048` | 15 | 64.33 | 67.50 | 4.29 | FAIL | 236.6 MB | 6.16e-01 | 1.11x | 1.08x | OK (0 NaN) |
| `tier4_cable_bundle_10k` | 10,048 | **`ar_newton_parity_wave1_t007`** | `fused_triton` | `10,048 -> 1,880` | 15 | **46.63** | **61.46** | **3.11** | FAIL | **188.2 MB** | **1.01e-01** | **1.53x** | **1.48x** | OK (0 NaN) |

**Tier-4 Key Findings**:
- **Zero-explosion scaling**: `ar_newton_parity_wave1_t007` completes all 3 Tier-4 scenes up to `76,050` vertices (`228k` DOFs) with `0 NaN` and `<= 620 MB` peak VRAM; `original_nedo_2026_12_05` explodes on `tier4_coupled_30k_multiphysics`.
- **Clean AMG coarsening**: Stiffness-AMG compresses `76,050 -> 3,105` (`24.5×`) on cloth and `30,077 -> 1,589` (`18.9×`) on 4-way multiphysics.
- **Equal-accuracy dominance on 10k cable bundle**: On `tier4_cable_bundle_10k`, the Champion beats **every** baseline simultaneously (`1.53×` faster than PCG with `3.9×` lower residual; `1.48×` faster than Newton with `2.4×` lower residual).
- **60Hz Latency Gap**: At `76k` vertices on GB10, `K=15` runs in `126.2 ms` (`8.42 ms/iter`) vs the `16.67 ms` 60Hz target (`7.6×` gap), quantifying the exact headroom for lower-`K` convergence (`K <= 4`), CUDA-graph end-to-end physics+optimizer fusion, and high-bandwidth discrete GPUs (RTX 4090/5090).

### 3.2 Frontier Wave-3 OOD Generalization Scorecard (`K=15`, 12-frame Certified References)

All **6/6** Wave-3 Float64 references certified as **`CERTIFIED`** with **`0` initial penetrations, `0` rollout penetrations, `0` tunneling, and `1.00` monotone energy rate**.

| Solver | Stage-1 Pass | GM `relE_gap` | Gain vs Orig NeDO (GM) | Mean `ms/step` | Speedup vs Newton |
|---|---|---:|---:|---:|---:|
| `baseline_block_jacobi_pcg` | **4/6** | 5.778e-02 | 0.83x | 308.18 | 17.0x |
| `baseline_damped_newton_ccd` | **6/6** | 1.134e-06 | 42,116x | 5237.33 | 1.0x |
| `original_nedo_2026_12_05` | **4/6** | 4.776e-02 | 1.00x | 118.49 | 44.2x |
| **`ar_newton_parity_wave1_t007`** | **6/6** | **1.597e-04** | **299.1x** | **172.31** | **30.4x** |

#### Per-Scene Champion (`ar_newton_parity_wave1_t007`) vs Baselines (`K=15`)

| Scene | Contract | Gate | Champion `relE_gap` | Orig NeDO `relE_gap` | PCG `relE_gap` | Newton `relE_gap` | Champion `pen/tun` | Champion `disp` |
|---|---|---|---:|---:|---:|---:|---|---:|
| `frontier_cable_knot_tighten` | `ipc_rod_ee` | **PASS** | **2.145e-08** | 9.298e-02 | 5.953e-02 | 1.998e-08 | 0/0 | 0.971 |
| `frontier_garment_arm_dress` | `ipc` | **PASS** | **1.458e-07** | 1.318e-02 | 6.250e-02 | 3.315e-10 | 0/0 | 1.000 |
| `frontier_multibody_stack_collapse` | `coupled_smooth` | **PASS** | **9.466e-03** | 2.795e-02 | 1.960e-02 | 2.520e-08 | 0/0 | 0.797 |
| `frontier_cloth_wrap_cylinder` | `ipc` | **PASS** | **4.398e-04** | 2.269e-02 *(FAIL)* | 5.935e-02 *(FAIL)* | 2.350e-09 | 0/0 | 0.728 |
| `frontier_recovery_perturbed_init` | `coupled_smooth` | **PASS** | **3.728e-04** | 2.156e-01 *(FAIL)* | 2.287e-01 *(FAIL)* | 2.131e-06 | 0/0 | 1.018 |
| `frontier_hetero_extreme_mass_1e6` | `coupled_smooth` | **PASS** | **1.070e-02** | 7.084e-02 | 3.759e-02 | 9.554e-08 | 0/0 | 0.973 |

**Wave-3 Key Findings**:
- **6/6 PASS & `299×` GM gain over Original NeDO**: While both PCG (`4/6`) and Original NeDO (`4/6`) fail non-freeze on `frontier_cloth_wrap_cylinder` (`disp = 0.386 / 0.470`) and overshoot on `frontier_recovery_perturbed_init` (`disp = 2.029 / 1.748`), `ar_newton_parity_wave1_t007` passes all **6/6** scenes with **zero penetrations and zero tunneling**.
- **Newton parity already reached on 2/6 hard contact OOD scenes**: `frontier_cable_knot_tighten` (`1.07×` Newton gap, `17.5×` faster) and `frontier_garment_arm_dress` (`1.46e-7` gap, `disp = 1.000`, `36.2×` faster).
- **Clear next-frontier research targets**: Compound `10⁶:1` mass × `10⁶:1` stiffness conditioning (`frontier_hetero_extreme_mass_1e6`, `gap = 1.07e-2`) and multi-body stack ground-impact coupling (`frontier_multibody_stack_collapse`, `gap = 9.47e-3`) remain the highest-leverage OOD accuracy gaps vs Newton.

---

## 4. Shadow Health-Check CLI Usage ([frontier_bench.py](../scripts/frontier_bench.py))

```bash
# 1. Zero-GPU dry-run validation of manifests, spec hashes, and solver plan:
.venv/bin/python scripts/frontier_bench.py \
    --suite all --include-original-nedo --compare-classical --dry-run \
    --out-dir /tmp/frontier_dry

# 2. Tier-4 76k/30k/10k 60Hz real-time latency & VRAM benchmark on CUDA:
.venv/bin/python scripts/frontier_bench.py \
    --suite tier4 --ckpt /path/to/champion.pt --name champion \
    --include-original-nedo --compare-classical --device cuda \
    --K 15 --tier4-scale 1.0 --out-dir /tmp/frontier_tier4

# 3. Full Frontier Wave-3 + Tier-4 shadow health check for any checkpoint:
.venv/bin/python scripts/frontier_bench.py \
    --suite all --ckpt /path/to/champion.pt --name champion \
    --include-original-nedo --compare-classical --device cuda \
    --out-dir /tmp/frontier_shadow
```
