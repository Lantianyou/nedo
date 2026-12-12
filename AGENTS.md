# NeDO Agent Guide

NeDO is a unified physics-preconditioned learned dynamics solver (Cloth, 3D Volumetric Tets, Articulated ABD, 1D Rods/Cables, $C^2$ IPC/DAT contact) in `src/nedo/`, forked from upstream `zhojyu/nedo`.

## VCS & Workspace Isolation

- **Colocated `jj` + Git**: `/home/lantianyou/nedo` is the single local clone (`main` tracks `Lantianyou/nedo` at `origin`; upstream `zhojyu/nedo` lives at `main@upstream`; sealed V3 baseline is tagged `v3-final-baseline`). Use `jj` for daily version control.
- **Parallel isolation**: Run concurrent editing tasks in separate worktrees or `jj` workspaces (`just ws-new <name> [rev]`, cleaned up with `just ws-rm <name>`). Both T3 worktrees and `just ws-new` symlink `.venv` from the main clone.
- **Mainline advancement**: Advance `main` via `jj bookmark set main -r @-` after passing verification; push to `origin` only when explicitly approved.

## Verification & Locked Exam

- **Locked exam files (hard guardrail)**: `src/nedo/eval/*`, `src/nedo/bench_v2/*`, and `.auto/eval_v2_lock.sha256` are read-only during engineering and research loops. Run `just verify-diff` before advancing `main` or syncing to the cluster — this check is mandatory because `jj` bypasses Git `pre-commit` hooks. Edit locked exam paths only in an explicit human-approved commit with `NEDO_ALLOW_EXAM_EDIT=1`.
- **Standard gates**:
  - `just check-fast` — fast CPU pre-flight (`ruff`, `ty`, exam SHA256 lock, core CPU tests).
  - `just check` — full gate (`.auto/checks.sh`: lint, types, exam lock, FD checks, canaries, core GPU tests).
  - `just test-cpu` — CPU-only unit tests (runs without a CUDA GPU).

## Codebase Conventions & Gotchas

- **Python environment**: Run project commands via `just` or `.venv/bin/python` (`uv`-managed `pyproject.toml`).
- **GPU DSL kernels**: `src/nedo/nn/fused/`, `src/nedo/collision/`, `src/nedo/energy/`, and `src/nedo/solver/` use NVIDIA Warp (`@wp.kernel`) and Triton (`@triton.jit`). In Warp kernels, initialize mutable loop scalars with `float(0.0)` / `int(0)` (why `ruff` ignores `UP018`); these modules are excluded from `ty`.
- **Experiment metrics**: Record experiment results from script-generated JSON via `just log-exp --metrics-json <path>`.
- **Ops boundary**: Handle host/cluster infrastructure (drivers, BIOS, Tailscale, Grafana, NFS maintenance) in the separate `cluster-ops` project.

## Where to Read Next

| When your task involves… | Read / run |
|---|---|
| Running experiments, DDP training, or Keep/Discard decisions | [`research/PROGRAM.md`](research/PROGRAM.md), [`research/HYPOTHESES.md`](research/HYPOTHESES.md), and `just leaderboard` |
| Current champion metrics, baselines, or recent mainline changes | [`docs/MAINLINE_HANDOFF.md`](docs/MAINLINE_HANDOFF.md) |
| Cluster launch, sync, eval (`scout`/`gate`), workspace, or ledger recipes | `just --list` or [`Justfile`](Justfile) |
| Physics formulation, architecture, and scaling-ladder reports | [`docs/general_dynamics_foundation.md`](docs/general_dynamics_foundation.md) |
