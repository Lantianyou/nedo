# NeDO — General Neural Dynamics Optimizer (Research Fork)

An experimental research fork of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) pushing learned variational optimization from cloth simulation to a unified, physics-preconditioned general dynamics solver spanning **Cloth**, **3D Volumetric Tets**, **Articulated Affine Body Dynamics (ABD)**, **1D Discrete Rods/Cables**, and **$C^2$ IPC/DAT Contact**.

> **Mainline Status**: Unified Multigrid + Galerkin Neural Krylov + CUDA-Graph-safe Newton Trust-Region + IPC/DAT solver achieving **`K=30` ALL PASS (13/13 Stage-1 Hard Gates green, 0 violations)** and **33×–385× lower error than `BlockJacobiPCG`** across all 4 Tier-1 benchmark groups on RTX 4090. See [`docs/MAINLINE_HANDOFF.md`](docs/MAINLINE_HANDOFF.md).

---

## Standing on Upstream NeDO

This repository exists because of the breakthrough discovery introduced by the original **[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo)** authors:

**Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†**
<sub>\* Equal contribution · † Corresponding authors</sub>

[Upstream Repo](https://github.com/zhojyu/nedo) · [Project Page](https://zhoujingyu.com/nedo/) · [Paper](https://zhoujingyu.com/nedo.pdf) · [X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587) · [YouTube](https://www.youtube.com/watch?v=L8yE6wU7ZVw) · [BiliBili](https://www.bilibili.com/video/BV1CiCwzBE62) · [Newton `SolverNeDO` PR #8](https://github.com/newton-physics/newton-neural/pull/8)

![Teaser of Neural Deformable Optimizer](./assets/teaser.jpg)

Upstream NeDO demonstrated a remarkably clean and powerful insight: a compact, self-supervised neural network trained directly on variational physical energy minimization can act as a learned iterative solver for nonlinear deformable dynamics—generalizing zero-shot to unseen mesh topologies, stitching energies, and volumetric elasticity while running in real time on a single GPU. All multi-physics, Hessian-preconditioned, and Krylov extensions in this fork build directly on that formulation and preserve backward compatibility with upstream checkpoints (`checkpoints/2026-12-05.pt`, `checkpoints/2026-12-08.pt`).

---

## What This Fork Adds

Every extension is opt-in and composable while keeping upstream defaults and checkpoints intact:

- **Physics-Preconditioned Multigrid & Stiffness-Aware AMG**: 9D scale-invariant `diag3x3` block-Hessian features, `stiffness_twin_amg` coarsening (preventing coarse-node merging across stiffness jumps and rigid cliques), zero-scatter Spectral FiLM, and deep coarse hierarchies (`cd=6` at `w=128`) targeting extreme spectral conditioning ($\nu \le 0.499$, $10^4\text{–}10^6\text{:}1$ heterogeneity, rigid-soft coupling).
- **Galerkin Neural Krylov + CUDA-Graph-Safe Newton Trust-Region**: Exact Galerkin steps on clean SPD subspaces with H-scale-normalized `s3_err`, 1D posterior secant backtracking, and frame-boundary momentum gating.
- **$C^2$ IPC Contact & DAT-in-the-Loop Training**: Log-barrier IPC contact (`ipc_cloth` / `ipc`), tangent-STE Divide and Truncate (DAT) training, and damped elastic `iter 0` cloth relaxation against `body_next`.
- **4-Family Multi-Physics & Fused Triton / CUDA-Graph Inference**: Unified training and evaluation across Cloth, 3D Volumetric Tets, Articulated ABD + rigid-soft coupling, and 1D Rods/Cables, running on `FusedMultigridOptimizer` (`0.181 ms/iter` at 10k verts on RTX 4090).

Full technical writeup and scaling-ladder tables live in [`docs/general_dynamics_foundation.md`](docs/general_dynamics_foundation.md) and [`docs/benchmarks/`](docs/benchmarks/).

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

| Checkpoint | Origin | Notes |
|---|---|---|
| `checkpoints/2026-12-05.pt`, `2026-12-08.pt` | Upstream NeDO | Original self-supervised cloth optimizer (`FusedOptimizer`) |
| `checkpoints/2026-12-09-multigrid.pt` | Fork | 2-level Multigrid + short-unroll (`232k` params, `FusedMultigridOptimizer`) |
| `checkpoints/2026-12-09-dat-ipc.pt` | Fork | $C^2$ IPC + DAT-in-the-loop (`110k` params, zero inference overhead) |
| `checkpoints/2026-12-10-foundation-v2-w128.pt` | Fork | Recommended 4-family DAT/IPC Foundation V2 (`410k` params / 1.6 MB) |
| `checkpoints/2026-12-10-foundation-v2-w128-smooth.pt` | Fork | Smooth-elasticity & rod Foundation V2 (`410k` params / 1.6 MB) |
| `checkpoints/2026-12-10-foundation-v2-w192.pt` | Fork | High-capacity cloth & rigid-soft Foundation V2 (`909k` params / 3.5 MB) |

---

## Usage (`nedo` CLI)

All inference, rendering, training, and evaluation entrypoints live under the unified `nedo` Typer CLI (`nedo --help`):

```bash
# Inspect any checkpoint (architecture, param count, lineage, fused backend)
nedo inspect checkpoints/2026-12-10-foundation-v2-w128.pt

# Run inference (auto-dispatches FusedOptimizer / FusedMultigridOptimizer)
nedo infer --config examples/configs/two-layers.yaml \
  --weights checkpoints/2026-12-10-foundation-v2-w128.pt \
  --output outputs/two-layers

# Render a rollout to MP4
nedo render outputs/two-layers

# Prepare cloth training data and train
nedo prepare --config configs/train/cloth.yaml
nedo train --config configs/train/multigrid.yaml --output outputs/train_multigrid
nedo train --config configs/train/dat_ipc.yaml --output outputs/train_dat_ipc

# Multi-physics specialist / generalist training & evaluation
nedo multiphysics generalist --help
nedo eval suite --ckpt checkpoints/2026-12-10-foundation-v2-w128.pt \
  --name foundation_w128 --fused --out outputs/eval_foundation
```

### Upstream Example Scenes & Training Data

All 15 upstream scene configs live in [`examples/configs/`](examples/configs/) (`two-layers`, `basketball`, `breakdancing`, `jump`, `ballet`, `sphere`, `twist`, `franka`, `rumba`, `kick`, `squishy-ball`, `teapot-random`, `teapot-flat`, `beam-mass-ratio`, `beam-stiffness-ratio`).

- **Inference examples**: Download upstream's [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it as `../nedo-examples/` next to `nedo/`, then run `nedo infer --config examples/configs/<scene>.yaml --weights <ckpt> --output outputs/<scene>`.
- **Cloth training datasets**: Unpack [HOOD](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing), [ContourCraft](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing), [SMPL v1.1.0](https://smpl.is.tue.mpg.de), and [VTO-Dataset](https://github.com/isantesteban/vto-dataset) under `../datasets/` (`SMPL_python_v.1.1.0/`, `hood_data/`, `ccraft_data/`, `vto-dataset/`), then run `nedo prepare --config configs/train/cloth.yaml`.

---

## Development & Research Docs

Run `just --list` for all verification, cluster, benchmark, and ledger recipes (`just check-fast`, `just check`, `just test-cpu`, `just leaderboard`).

- [`AGENTS.md`](AGENTS.md) — Agent operating guide, VCS/worktree rules, and locked-exam verification.
- [`research/PROGRAM.md`](research/PROGRAM.md) & [`research/HYPOTHESES.md`](research/HYPOTHESES.md) — Experiment funnel, Keep/Discard ratchet, priority gaps, and falsified blacklist.
- [`docs/MAINLINE_HANDOFF.md`](docs/MAINLINE_HANDOFF.md) — Current champion table, baselines, and next research priorities.
- [`docs/general_dynamics_foundation.md`](docs/general_dynamics_foundation.md) — Technical report and benchmark analysis.

### Repository Layout

```text
nedo/
├── src/nedo/        # Core package (cli, nn + fused Triton kernels, energy, physics/{abd,rod}, collision, solver, train, eval, bench_v2)
├── configs/         # Default inference & layered training YAML configs
├── checkpoints/     # Upstream and fork pretrained weights
├── examples/        # Scene configs and procedural builders
├── research/        # Research program, hypothesis queue, and EXPERIMENTS.jsonl ledger
├── docs/            # Mainline handoff, technical report, and benchmark CSVs
├── scripts/         # Cluster submission, experiment logging, and diagnostic scripts
├── tests/           # pytest suites (marked cpu, cuda, slow)
├── Justfile         # Unified command center
└── pyproject.toml   # Packaging, CLI entrypoints, ruff, ty, and pytest config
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
