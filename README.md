# NeDO Research Fork — Towards a 100× Better Neural Dynamics Solver

> **Repository Mission (`main`)**: This repository is an experimental research lab built on top of upstream [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) (`origin/main`), with one primary goal: **build a 100× better general neural dynamics solver through systematic, falsifiable experiments** across Cloth, 3D Volumetric Tets, Articulated Rigid/ABD Bodies, 1D Rods/Cables, and Tight Multi-Physics IPC Contact.
>
> **Current Mainline Status**: Unified physics-preconditioned Multigrid + Galerkin Neural Krylov + Newton Trust-Region + IPC/DAT solver achieving **`K=30` ALL PASS (13/13 Stage-1 Hard Gates GREEN, 0 violations)** and **33×–385× lower error than `BlockJacobiPCG`** across all 4 Tier-1 groups on RTX 4090.
>
> **Key Research & Engineering Docs**:
> - [`research/PROGRAM.md`](research/PROGRAM.md) — Experiment mission, 2-stage funnel, and binary Keep/Discard ratchet.
> - [`research/HYPOTHESES.md`](research/HYPOTHESES.md) — Active priority gaps, proven keeps, and falsified blacklist.
> - [`docs/MAINLINE_HANDOFF.md`](docs/MAINLINE_HANDOFF.md) — Current champion table, cluster topology, and next priorities.
> - [`AGENTS.md`](AGENTS.md) & [`Justfile`](Justfile) — Colocated `jj` + Git workflow, immutable exam locks, and `just` commands (`just check`, `just status`, `just train`, `just scout`, `just gate`, `just leaderboard`).

---

## Upstream NeDO Overview

### Neural Deformable Optimizer

Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†

\* Equal contribution † Corresponding authors

[Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

This repository provides a standalone implementation of Neural Deformable Optimizer (NeDO).

We are also actively integrating NeDO into [Newton](https://github.com/newton-physics/newton-neural) as `SolverNeDO`, expanding the "D" from *Deformable* to *Dynamics* with experimental support for rigid bodies, articulations, and more. See [PR #8](https://github.com/newton-physics/newton-neural/pull/8).

- **2026-12-08** We released the training code.
- **2026-12-06** We released the simplified implementation and [posted about it on X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587).
- **2026-12-04** We released the [paper](https://zhoujingyu.com/nedo.pdf) and [video](https://www.youtube.com/watch?v=L8yE6wU7ZVw).

## Installation

Tested Environment: Linux with an NVIDIA GPU (CUDA 12).

```bash
conda env create -f environment.yml
conda activate nedo
```

Optional dependencies for rendering videos:

```bash
python -m pip install pyvista imageio-ffmpeg
```

## Inference

### Pretrained Checkpoint

The pretrained checkpoint (`checkpoints/2026-12-05.pt`) was trained fully self-supervised for 500,000 steps on 15 single-layer garments and 56 human motion sequences, taking ~~98 minutes~~ **48 minutes and 47 seconds** on a single NVIDIA RTX 4090. Additional checkpoints will be released in the future.

### Examples

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it next to `nedo/`:

```text
path/to/workspace/
├── nedo/
└── nedo-examples/
```

Then run the following commands:

```bash
# Climbing stairs with two garments
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt --output outputs/two-layers
python render.py outputs/two-layers

# Playing basketball with three garments
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-05.pt --output outputs/basketball
python render.py outputs/basketball

# Breakdancing with three garments
python infer.py --config examples/configs/breakdancing.yaml --weights checkpoints/2026-12-05.pt --output outputs/breakdancing
python render.py outputs/breakdancing

# Jumping with a sleeveless dress
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-05.pt --output outputs/jump
python render.py outputs/jump

# Ballet with two garments
python infer.py --config examples/configs/ballet.yaml --weights checkpoints/2026-12-05.pt --output outputs/ballet
python render.py outputs/ballet

# Five cloth sheets on a rotating sphere
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --output outputs/sphere
python render.py outputs/sphere

# Twisting a cloth mesh
python infer.py --config examples/configs/twist.yaml --weights checkpoints/2026-12-05.pt --output outputs/twist
python render.py outputs/twist

# Folding a T-shirt with a Franka robot
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-05.pt --output outputs/franka
python render.py outputs/franka

# Rumba with a dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-05.pt --output outputs/rumba
python render.py outputs/rumba

# High kick with a multi-layer dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/kick.yaml --weights checkpoints/2026-12-05.pt --output outputs/kick
python render.py outputs/kick

# Dropping a squishy ball onto the ground (unseen volumetric elasticity)
python infer.py --config examples/configs/squishy-ball.yaml --weights checkpoints/2026-12-05.pt --output outputs/squishy-ball
python render.py outputs/squishy-ball

# Recovering a volumetric teapot from random vertex positions (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-random.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-random
python render.py outputs/teapot-random

# Recovering a volumetric teapot from a flattened plane (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat
python render.py outputs/teapot-flat

# Hanging volumetric beam with a 100:1 mass ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-mass-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-mass-ratio
python render.py outputs/beam-mass-ratio

# Cantilever volumetric beam with a 100:1 stiffness ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-stiffness-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-stiffness-ratio
python render.py outputs/beam-stiffness-ratio
```

## Training

### Training Data

Training uses 15 garment assets from [HOOD](https://github.com/dolorousrtur/hood) and [ContourCraft](https://github.com/dolorousrtur/ContourCraft), 56 human motion sequences from [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and the [SMPL](https://smpl.is.tue.mpg.de) body model.

1. Download [hood_data.zip](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing) and [ccraft_data.zip](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing).
2. Download `SMPL_python_v.1.1.0.zip` from [SMPL](https://smpl.is.tue.mpg.de).
3. Clone `vto-dataset`:

   ```bash
   git clone https://github.com/isantesteban/vto-dataset.git
   ```

Unpack the archives and place all datasets under a `datasets/` directory next to `nedo/`:

```text
path/to/workspace/
├── nedo/
└── datasets/
    ├── SMPL_python_v.1.1.0/
    ├── hood_data/
    ├── ccraft_data/
    └── vto-dataset/
```

Then prepare the cached garment meshes and motion sequences:

```bash
python prepare_data.py --config train.yaml
```

### Start Training

In our test, training takes 48 minutes on a single NVIDIA RTX 4090, using ~9-10 GB of GPU memory.

```bash
python train.py --config train.yaml --output outputs/train

# Resume
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

### Extensions in This Fork

This fork extends upstream NeDO with three composable architecture/training upgrades (strictly opt-in, preserving upstream defaults and checkpoints):

1. **2-Level Multigrid Architecture, Fused Triton Inference, & Short-Unroll Training** (`network.multigrid: true`, `train.unroll_steps: 4`):
   - Pretrained weights: `checkpoints/2026-12-09-multigrid.pt` (232k params, runs on `FusedMultigridOptimizer` + CUDA Graphs).
   - Training config: `configs/train/multigrid.yaml`.
2. **$C^2$ IPC Log-Barrier Contact & DAT-in-the-Loop Training** (`physics.contact_model: ipc_cloth | ipc`, `solver.dat: true`, `train.dat_ste_mode: tangent`, `train.dat_unproj_weight`, `train.grad_norm_mode: asinh`):
   - Pretrained weights: `checkpoints/2026-12-09-dat-ipc.pt` (110k params, runs directly on `FusedOptimizer` with zero inference overhead).
   - Training config: `configs/train/dat_ipc.yaml`.
   - Composes directly with `MultigridOptimizer` and `UnrolledTrainingBatch`.
3. **Physics-Preconditioned General Dynamics Optimizer** (`network.hessian_features: diag3x3`, `network.coarsen_mode: stiffness_amg`, `network.coarse_depth: 4`, `network.coarse_skip: true`, `network.offset_min: -9.0`, `network.offset_max: 2.0`):
   - Unified physics-preconditioned optimizer solving **Cloth (cubic + IPC + DAT)**, **3D Volumetric Tets** ($\nu \le 0.499$, 10,000:1 heterogeneity), **Articulated Affine Body Dynamics (ABD + rigid-soft coupling)**, and **1D Rods/Cables/Nets** ($10^5:1$ stretch/bend) with **0/30 explosions**, **net positive cross-family transfer (`0.94×–1.20×` of 4 single-family specialists)**, and **`0.181 ms/iter` (`K=15` in `2.71 ms` @ 10k verts on RTX 4090)** via `FusedMultigridOptimizer`.
   - Pretrained weights:
     - `checkpoints/2026-12-10-foundation-v2-w128.pt` (410k params / 1.6 MB — recommended all-around DAT/IPC-ready champion).
     - `checkpoints/2026-12-10-foundation-v2-w128-smooth.pt` (410k params / 1.6 MB — net positive-transfer `GM_r = 0.94` smooth-elasticity & rod champion).
     - `checkpoints/2026-12-10-foundation-v2-w192.pt` (909k params / 3.5 MB — high-capacity cloth & rigid-soft coupling champion).
   - Full report and benchmark tables: [`docs/general_dynamics_foundation.md`](docs/general_dynamics_foundation.md) and [`docs/benchmarks/`](docs/benchmarks/).

### CLI & Developer Workflow (`typer`, `ty`, `ruff`, `pytest`)

All workflows are exposed through the unified `nedo` Typer CLI:

```bash
# Inspect any checkpoint (architecture, param count, fused backend)
nedo inspect checkpoints/2026-12-10-foundation-v2-w128.pt

# Run inference (auto-dispatches FusedOptimizer / FusedMultigridOptimizer)
nedo infer --config examples/configs/two-layers.yaml \
  --weights checkpoints/2026-12-10-foundation-v2-w128.pt \
  --output outputs/two_layers

# Render rollout to MP4
nedo render outputs/two_layers

# Prepare training data & train cloth / multigrid / DAT-IPC
nedo prepare --config configs/train/cloth.yaml
nedo train --config configs/train/multigrid.yaml --output outputs/train_multigrid
nedo train --config configs/train/dat_ipc.yaml --output outputs/train_dat_ipc

# Multi-physics specialist & generalist training
nedo multiphysics generalist --help

# Evaluate on the unified 30-scene 4-family benchmark suite
nedo eval suite --ckpt checkpoints/2026-12-10-foundation-v2-w128.pt \
  --name foundation_w128 --fused --out outputs/eval_foundation

# Type-check, lint, and test
ty check
ruff check
pytest
```

## Repository Structure

```text
nedo/
├── configs/                  # Default inference & layered training YAML configs
│   ├── default.yaml
│   └── train/                # cloth.yaml, multigrid.yaml, dat_ipc.yaml
├── checkpoints/              # Pretrained weights
├── docs/                     # Technical report and benchmark CSV tables
├── examples/                 # Example scene configs and procedural builders
├── src/nedo/                 # Core Python package (src layout)
│   ├── cli/                  # Typer CLI (infer, train, prepare, render, eval, multiphysics, inspect)
│   ├── collision/            # Spatial-hash broad phase, body BVH, DAT, joint body
│   ├── data/                 # Datasets, SMPL helpers, and procedural cloth/tet generators
│   │   ├── cloth/            # geometry, stitches, loading, curriculum
│   │   └── tet/              # geometry, materials, curriculum
│   ├── energy/               # Cloth/Tet elasticity, IPC/cubic contact, stitches, 3x3 Hessians
│   ├── eval/                 # Unified 4-family benchmark suites and metric aggregation
│   ├── nn/                   # LearnedOptimizer, MultigridOptimizer, coarsening, features
│   │   └── fused/            # Unified Triton FP16/FP32 inference kernels + CUDA-Graph replay
│   ├── physics/              # Vectorized PyTorch physics subpackages
│   │   ├── abd/              # Affine Body Dynamics (math, energies, joints, system)
│   │   └── rod/              # 1D Discrete Rods / Cables / Nets (system, curriculum)
│   ├── solver/               # Time-stepper, CUDA Graph resident loop, JointBody
│   ├── train/                # Self-supervised cloth trainer + multiphysics specialist/generalist trainers
│   ├── checkpoint.py         # Centralized checkpoint serialization & schema loader
│   ├── config.py             # Frozen dataclass configuration schema
│   ├── inference.py          # Scene rollout runner and asynchronous recorder
│   ├── model.py              # Cloth & Tet ModelBuilders
│   ├── render.py             # PyVista + ffmpeg rollout video renderer
│   ├── scene.py              # Scene container and trajectory interpolation
│   └── state.py              # Simulation state, contacts, and optimizer history
├── tests/                    # pytest unit & GPU regression tests
└── pyproject.toml            # Packaging, CLI scripts, ruff, ty, and pytest configuration
```

## Citation

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## Acknowledgements

The Divide and Truncate (DAT) implementation in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton).

The inference examples use assets from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), and [ContourCraft](https://github.com/dolorousrtur/ContourCraft). The pretrained checkpoint was trained on data from [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), and [VTO-Dataset](https://github.com/isantesteban/vto-dataset).

## License

This repository is licensed under [Apache License 2.0](LICENSE).
