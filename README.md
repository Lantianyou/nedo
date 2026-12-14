# NeDO — Unified Neural Dynamics Optimizer (Research Fork)

An independently maintained research fork of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) unifying learned variational optimization into a single-path, physics-preconditioned general dynamics solver (**NPCO v2**) spanning **Cloth**, **3D Volumetric Tets**, **Articulated Affine Body Dynamics (ABD)**, **1D Discrete Rods/Cables**, and **$C^2$ IPC/DAT Contact**.

Development and pull requests target [Lantianyou/nedo](https://github.com/Lantianyou/nedo) on `main`. Run `just leaderboard` for recorded results.

---

## Original NeDO Research

The original **[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo)** was developed by the following authors:

**Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†**
<sub>\* Equal contribution · † Corresponding authors</sub>

[Upstream Repo](https://github.com/zhojyu/nedo) · [Project Page](https://zhoujingyu.com/nedo/) · [Paper](https://zhoujingyu.com/nedo.pdf) · [X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587) · [YouTube](https://www.youtube.com/watch?v=L8yE6wU7ZVw) · [BiliBili](https://www.bilibili.com/video/BV1CiCwzBE62) · [Newton `SolverNeDO` PR #8](https://github.com/newton-physics/newton-neural/pull/8)

![Teaser of Neural Deformable Optimizer](./assets/teaser.jpg)

Upstream NeDO established that a compact, self-supervised neural network trained directly on variational physical energy minimization can act as a learned iterative solver for nonlinear deformable dynamics—generalizing zero-shot to unseen mesh topologies, stitching energies, and volumetric elasticity in real time on a single GPU.

---

## Unified NPCO v2 Architecture

NeDO executes a **single canonical forward solver loop** (`UnifiedSolver`) across training, offline inference, and locked benchmark evaluation (`train == eval` forward physics and numerics):

- **Learned SPD Multigrid & 6-DOF SA-AMG (`nedo.numerics`, `nedo.network`)**: Stiffness-aware algebraic multigrid (`stiffness_twin_amg` + dynamic contact aggregation) paired with `NPCOv2Net` learned V-cycle damping, coarse attention, and local metric preconditioning (`diag3x3` SPD block Hessians) targeting extreme spectral conditioning ($\nu \le 0.499$, $10^6\text{–}10^8\text{:}1$ heterogeneity, rigid-soft coupling).
- **0-HVP Surrogate-Anchored Secant Micro-Subspace (`nedo.solver`)**: Unified trust-weighted 4D subspace optimization (`w_d`, `w_c`) with per-vertex V-cycle norm clipping (`proposal_vcycle_clip`), exact zero-duplicate BFGS secant updates, and on-demand Tier-1 PCG escalation reusing the already-built SA-AMG hierarchy.
- **$C^2$ IPC Contact, Rigid-Consistent DAT & Safety Gate (`nedo.collision`, `nedo.solver.safety`)**: Log-barrier surface IPC contact, tangent-STE Divide and Truncate (DAT) projection, fixed-lag Coulomb friction, and continuous quadratic/cubic 1D line search guaranteeing monotone descent and zero penetration.
- **Fused Warp/Triton Kernels & CUDA Graphs (`nedo.kernels`)**: Fused local metric, 4D secant subspace, dynamic contact AMG, and static-shape CUDA-graph core execution across all 4 Lagrangian solid families (Cloth, Volumetric Tets, Articulated ABD, and 1D Rods/Cables).

See [BENCH_V2_EXTENDED_SPEC.md](docs/BENCH_V2_EXTENDED_SPEC.md), [NEDO_HOI_SPEC.md](docs/NEDO_HOI_SPEC.md), and [PROBLEMS.md](research/PROBLEMS.md) for benchmark and governance specifications.

---

## Installation

Tested on Linux with Python 3.12+ and an NVIDIA GPU (CUDA 12). Dependencies are managed via `uv` and [`pyproject.toml`](pyproject.toml):

```bash
uv sync                       # Core solver + dev tools (pytest, ruff, ty)
uv sync --extra train         # Add SMPL training dependencies
uv sync --extra render        # Add PyVista + ffmpeg video rendering
```

---

## Pretrained Checkpoints

| Checkpoint | Architecture | Notes |
|---|---|---|
| `checkpoints/npco_v2.pt` | `NPCOv2Net` (`npco_v2`, schema v1) | Canonical unified 4-family + HOI + garment NPCO v2 checkpoint |

---

## Usage (`nedo` CLI)

All inference, rendering, data preparation, training, and evaluation entrypoints live under the unified `nedo` Typer CLI (`nedo --help`):

```bash
# Inspect the canonical NPCO v2 checkpoint (architecture, params, config, SHA256)
nedo inspect checkpoints/npco_v2.pt

# Run inference on any scene config with the unified NPCO v2 solver
nedo infer --config examples/configs/two-layers.yaml \
  --weights checkpoints/npco_v2.pt \
  --output outputs/two-layers

# Render a saved rollout to MP4
nedo render outputs/two-layers

# Prepare cached garment training meshes & motion sequences
nedo prepare --config configs/default.yaml

# Train the canonical NPCO v2 solver (or `just train-npco ...`)
nedo train --help

# Certify an NPCO v2 checkpoint across Core 13 / Extended 10 / HOI L2-MVP (`just eval-npco ...`)
nedo eval npco --help
nedo eval bench --help
```

### Example Scenes & Training Data

All 15 scene configs live in [`examples/configs/`](examples/configs/) (`two-layers`, `basketball`, `breakdancing`, `jump`, `ballet`, `sphere`, `twist`, `franka`, `rumba`, `kick`, `squishy-ball`, `teapot-random`, `teapot-flat`, `beam-mass-ratio`, `beam-stiffness-ratio`), inheriting default material/physics/solver parameters from [`configs/default.yaml`](configs/default.yaml).

- **Inference examples**: Download upstream's [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it as `../nedo-examples/` next to `nedo/`, then run `nedo infer --config examples/configs/<scene>.yaml --weights checkpoints/npco_v2.pt --output outputs/<scene>`.
- **Cloth training datasets**: Unpack [HOOD](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing), [ContourCraft](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing), [SMPL v1.1.0](https://smpl.is.tue.mpg.de), and [VTO-Dataset](https://github.com/isantesteban/vto-dataset) under `../datasets/` (`SMPL_python_v.1.1.0/`, `hood_data/`, `ccraft_data/`, `vto-dataset/`), then run `nedo prepare --config configs/default.yaml`.

---

## Development & Research Docs

Run `just --list` for verification, training, cluster, benchmark, and ledger recipes (`just check-fast`, `just check`, `just test-cpu`, `just train-npco`, `just eval-npco`, `just leaderboard`).

- [`AGENTS.md`](AGENTS.md) — Agent operating guide, VCS/worktree rules, and locked-exam verification.
- [Checkpoint screening and training diagnostics](docs/CHECKPOINT_SCREENING.md) — `just screen-cluster`, `just train-screen`, and `just queue-screen`.
- [Experiment ledger](research/EXPERIMENTS.jsonl) — Recorded experiments queried via `just leaderboard`.
- [Problem set registry](research/PROBLEMS.md) — Structured root-cause tracking and anti-seesaw guardrails.

### Repository Layout

```text
nedo/
├── src/nedo/
│   ├── network/        # Canonical NPCOv2Net, blocks, and atomic checkpoint I/O
│   ├── solver/         # Forward-consistent UnifiedSolver, NPCOv2Config, SceneOracle, safety & subspace
│   ├── numerics/       # 6-DOF SA-AMG, dynamic contact AMG, coarsening, local metrics, V-cycle
│   ├── kernels/        # Fused Warp/Triton kernels, surface IPC, CUDA graph capture & dispatch
│   ├── inference/      # Unified NPCO v2 rollout runner (`nedo infer`)
│   ├── benchmark/      # NPCOv2BenchSolver adapter & certification harness (`nedo eval npco`)
│   ├── train/          # Unified W=1 multi-family NPCO v2 trainer (`python -m nedo.train`)
│   ├── data/           # Procedural cloth/tet/coupled/HOI samplers & garment dataset preparation
│   ├── physics/        # Cloth, volumetric Tet, Articulated ABD, Rod, and CoupledSystem physics
│   ├── collision/      # Spatial hash, BVH, CCD, and rigid-consistent DAT projection
│   ├── energy/         # Variational energy & analytical block-Hessian kernels
│   ├── cli/            # Unified Typer CLI (`nedo`)
│   ├── eval/           # Locked evaluation primitives (SHA256-guarded)
│   ├── bench_v2/       # Locked Core-13 & Extended-10 benchmark suite (SHA256-guarded)
│   ├── bench_hoi/      # Isolated L2-MVP Hand-Object Interaction benchmark suite
│   └── frontier_scenes/# Shadow Tier-4 60Hz scale & Wave-3 OOD benchmark scenes
├── configs/            # Default physics/solver YAML (`configs/default.yaml`)
├── checkpoints/        # Pretrained NPCO v2 weights (`checkpoints/npco_v2.pt`)
├── examples/           # Scene configs and procedural builders
├── research/           # Experiment ledger, problem cards, and playbooks
├── docs/               # Benchmark specifications, HOI spec, and training diagnostics
├── scripts/            # Cluster orchestration (`scripts/cluster/`), HOI & ledger utilities
├── tests/              # pytest suites (`@pytest.mark.cuda` for GPU; CPU auto-applied)
├── Justfile            # Unified command center
└── pyproject.toml      # Packaging, CLI entrypoints, ruff, ty, and pytest config
```

---

## Citation

If you use NeDO or build upon this work, please cite the original NeDO paper:

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## Acknowledgements

We are deeply grateful to the upstream NeDO authors (**Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen**) for open-sourcing both the inference and training code and establishing the variational learned-optimizer paradigm this fork builds on.

The Divide and Truncate (DAT) implementation in `src/nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton). Inference examples use assets from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), and [ContourCraft](https://github.com/dolorousrtur/ContourCraft). Cloth training data comes from [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

## License

Licensed under [Apache License 2.0](LICENSE).
