# NeDO Research Fork — Neural Dynamics Optimizer

Experimental research fork of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) targeting a 100× better general neural dynamics solver across Cloth (cubic + IPC + DAT), 3D Volumetric Tets, Articulated Rigid/ABD Bodies, 1D Rods/Cables, and Multi-Physics Contact.

- Research ledger: `just leaderboard` (`research/EXPERIMENTS.jsonl`)
- Active hypotheses & falsified blacklist: [`research/HYPOTHESES.md`](research/HYPOTHESES.md)
- Developer/agent commands: `just --list` ([`Justfile`](Justfile)) and [`AGENTS.md`](AGENTS.md)

---

## Upstream NeDO

Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen† (\* Equal contribution, † Corresponding authors)

[Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## Installation

Tested on Linux with an NVIDIA GPU (CUDA 12, Python >= 3.12):

```bash
conda env create -f environment.yml
conda activate nedo
pip install -e .
```

Optional rendering dependencies:

```bash
python -m pip install pyvista imageio-ffmpeg
```

## CLI Quickstart (`nedo`)

All inference, rendering, training, and evaluation workflows are exposed via the `nedo` Typer CLI (`nedo --help`):

```bash
# Inspect checkpoint architecture & backend
nedo inspect checkpoints/2026-12-10-foundation-v2-w128.pt

# Run inference (download nedo-examples.zip next to nedo/ for example configs in examples/configs/)
nedo infer --config examples/configs/two-layers.yaml \
  --weights checkpoints/2026-12-10-foundation-v2-w128.pt \
  --output outputs/two-layers
nedo render outputs/two-layers

# Prepare dataset (place SMPL, HOOD, ContourCraft, VTO-Dataset under ../datasets/) and train
nedo prepare --config configs/train/cloth.yaml
nedo train --config configs/train/multigrid.yaml --output outputs/train_multigrid
nedo train --config configs/train/dat_ipc.yaml --output outputs/train_dat_ipc

# Multi-physics specialist & generalist training
nedo multiphysics generalist --help

# Evaluate on the 30-scene 4-family benchmark suite
nedo eval suite --ckpt checkpoints/2026-12-10-foundation-v2-w128.pt \
  --name foundation_w128 --fused --out outputs/eval_foundation

# Verify lint, types, exam locks, and tests
just check-fast
just check
```

## Bundled Checkpoints

- `checkpoints/2026-12-05.pt` — Upstream NeDO cloth checkpoint (114k params)
- `checkpoints/2026-12-09-multigrid.pt` — 2-level Multigrid checkpoint (232k params)
- `checkpoints/2026-12-09-dat-ipc.pt` — $C^2$ IPC + DAT checkpoint (110k params)
- `checkpoints/2026-12-10-foundation-v2-w128.pt` — Foundation V2 DAT/IPC generalist (410k params)
- `checkpoints/2026-12-10-foundation-v2-w128-smooth.pt` — Foundation V2 smooth-elasticity generalist (410k params)
- `checkpoints/2026-12-10-foundation-v2-w192.pt` — Foundation V2 high-capacity generalist (909k params)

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

The Divide and Truncate (DAT) implementation in `src/nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton). Inference examples and training datasets use assets from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [HOOD](https://github.com/dolorousrtur/hood), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

## License

Licensed under [Apache License 2.0](LICENSE).
