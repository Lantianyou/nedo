# NeDO — O(3)-Equivariant Learned Optimizer Research

An independently maintained research repository studying pure-learned, O(3)-equivariant neural optimizers against the pinned upstream **[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo)** release (`5f9e94f`), backed by a 23-GPU RTX 4090 cluster harness.

Development and pull requests target [Lantianyou/nedo](https://github.com/Lantianyou/nedo) on `main`.

---

## Mainline optimizer

[progress.md](progress.md) is the source of truth for model selection, comparisons with the pinned official release, and validation limits.

- Train the [base optimizer](research/official_lopt/models.py) via `research.official_lopt.train` or `research.domain_study.train_domain` with `--arch equiv_minimal`.
- To evaluate `BoundaryMinimal` on an existing checkpoint, follow the [step-by-step inference and reproduction guide](research/official_lopt/step_study/RECOVERY.md).

## Repository Layout

| Path | Role |
| --- | --- |
| [`research/official_lopt/`](research/official_lopt/README.md) | Pure-learned O(3)-equivariant optimizer models (`models.py`), CUDA-Graph training (`train.py`), paired cold/native evaluation (`matched_eval.py`, `native.py`, `study.py`), and experiment registration/auditing (`experiment.py`, `acceptance.py`). |
| [`research/domain_study/`](research/domain_study/) | Controlled training-distribution & procedural 3D elastic solid studies. |
| [`scripts/cluster/`](scripts/cluster/) | 23-GPU cluster runner (`gpu_run.py`, `batch_run.py`, `submit.py`, `sync_sha.sh`, `board.py`) using immutable SHA checkouts and atomic NFS lane locks. |
| [`scripts/research/`](scripts/research/) | Official checkpoint verification, replay/determinism/perturbation diagnostics, staged native screening, live cold watchers, and experiment ledger logging (`log_exp.py`). |
| [`tests/`](tests/) | CPU & CUDA test suite (`just test-cpu`, `just test-gpu`, `just check`). |
| [`docs/CI.md`](docs/CI.md) | CI workflow, test device markers, and `prek` / `jj` hook setup. |
| [`research/PLAYBOOKS.md`](research/PLAYBOOKS.md) | Cluster batch execution, disconnect recovery, and Vercel Board workflow. |

The pinned official NeDO runtime, scenes, and release checkpoint (`2026-12-08.pt`) are loaded read-only from `/data/shared/assets/official_nedo_5f9e94f` and verified by SHA-256 before every experiment.

---

## Quick Start

```bash
# Install dev environment & git hooks
uv sync
just install-hooks

# List all available recipes
just --list

# Fast local static checks + CPU unit tests
just check-fast

# Parallel GPU tests on free cluster RTX 4090s (auto-snapshots dirty worktrees)
just test-gpu

# Full verification (ruff + ty + repo_lint + CPU tests + cluster GPU tests)
just check

# Run an arbitrary command on 1 leased cluster RTX 4090
just gpu-run -c "import torch; print(torch.cuda.get_device_name(0))"

# Launch a manifest-defined multi-GPU batch with dynamic work-stealing
just batch-run path/to/manifest.json --plan
```

---

## Upstream Attribution

Original **Neural Deformable Optimizer (NeDO)** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen: [zhojyu/nedo](https://github.com/zhojyu/nedo).
