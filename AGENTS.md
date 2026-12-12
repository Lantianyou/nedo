# NeDO Agent Operating Rules (T3-First Full-Neon Edition)

## 1. Repository & Version Control (Colocated `jj` + Git)
- **Single local clone (colocated `jj`)**: `/home/lantianyou/nedo` is the only local clone, initialized with **`jj git init --colocate`** (`.jj/` + `.git/` coexist). Never clone extra `~/nedo-*` directories.
- **Primary VCS**: Use **`jj`** for daily version control (`jj status`, `jj diff`, `jj log`, `jj describe`, `jj commit`, `jj new`, `jj rebase`, `jj abandon`, `jj op undo`, `jj git fetch`, `jj git push`).
- **Active integration bookmark**: `main` (tracks `main@origin` at `Lantianyou/nedo`; upstream `zhojyu/nedo` lives at `main@upstream`, and the sealed V3 baseline is preserved at tag `v3-final-baseline`).
  - Advance mainline cleanly after passing `just verify-diff` + `just check`: `jj bookmark set main -r @-`.
  - Push to `origin` (`Lantianyou/nedo`) when approved: `jj git push --remote origin --bookmark main`.
- **Parallel isolation (T3 worktrees + `jj` workspaces)**: Never let multiple editing agents mutate `/home/lantianyou/nedo` concurrently.
  - Default T3 workflow: top-level Coordinator thread (Gemini 4 Neon) delegates 2–4 parallel Neon children via **`delegate_task(isolation="worktree", mode="async")`** (1:1 aligned with `lane0..lane3`). T3 creates Git worktrees under `~/.t3/worktrees/nedo/`; colocated `jj` automatically imports their commits on the next `jj` command in `/home/lantianyou/nedo`, and `just verify-diff` / `just sync` / `just train` / `just bench` / `just log-exp` work identically in both `jj` workspaces and T3 Git worktrees.
  - T3 project setup (`worktree-setup`) automatically symlinks `/home/lantianyou/nedo/.venv` into every new worktree (`.venv` is gitignored so `jj` never auto-snapshots the symlink).
  - For manual CLI isolation: use **`just ws-new <name> [rev]`** and **`just ws-rm <name>`** (`jj workspace add` / `remove`, sharing `.venv`). Inspect state with `just vcs-status`.
- **Ops separation**: Hardware, NVIDIA drivers, BIOS, Tailscale, Grafana, and NFS cleanup belong in the separate T3 project `cluster-ops` (`/home/lantianyou/Projects/cluster-ops`), never in `nedo` threads.

## 2. Hard Red Lines (Immutable Exam & Anti-Clutter)
- **Never edit locked evaluation files** during research loops: `src/nedo/eval/*` (enforced by `.auto/eval_v2_lock.sha256` and `scripts/hooks/pre-commit`) and `src/nedo/bench_v2/*`. Because `jj` does not run Git `pre-commit` hooks, **always run `just verify-diff`** before advancing `main` or syncing to the cluster. Upgrading the benchmark requires a dedicated human-approved commit with `NEDO_ALLOW_EXAM_EDIT=1`.
- **Never hand-transcribe experiment metrics**: always ingest script-generated JSON via `just log-exp --metrics-json ...` into `research/EXPERIMENTS.jsonl` and query with `just leaderboard` / `just query` / `just cluster-ledger`.
- **Never leave `wip/*` clutter or stale anonymous heads**: every experiment ends in a binary `KEEP` (rebased/merged and `jj bookmark set main`) or `DISCARD` (logged to `research/EXPERIMENTS.jsonl` + falsified lesson added to `research/HYPOTHESES.md`, then `jj abandon <rev>` and workspace/worktree removed).
- **Never poll GPUs or child delegates with sleep loops**: rely on T3 async wakeup, `scripts/cluster/submit.py` atomic NFS lane locks, and `--auto-bench` event hooks.

## 3. Standard Commands (Always Use `just`)
- `just status` — 3-node GPU utilization & atomic NFS lane leases (`lane0`..`lane3`).
- `just check-fast` — `ruff` + `ty` + `eval-v2` SHA256 lock + cluster unit tests.
- `just check` — full `.auto/checks.sh` gate (lint, types, exam lock, FD checks, canaries, core tests).
- `just verify-diff [base]` — pre-merge audit (`jj diff fork_point(base | @)..@` or `git diff`) confirming zero edits to locked exam paths + `just check-fast`.
- `just ws-new <name> [rev]` / `just ws-rm <name>` / `just vcs-status` — manage isolated `jj` workspaces sharing `.venv` and inspect bookmarks/worktrees.
- `just train <name> [lane] -- <generalist args>` — resolve `jj` revset or Git ref to immutable SHA on NFS, atomically claim a 4-GPU DDP lane, and launch in an isolated process group (`setsid`).
- `just kill-lane <lane>` / `just kill-run <name>` — cleanly kill remote process group and release its NFS lock.
- `just scout <name> <ckpt>` — Stage 1 fast cluster gate (`--profile fast`, ~60–90s).
- `just gate <name> <ckpt>` — Stage 2 full cluster gate (`--profile standard`).
- `just leaderboard` / `just cluster-ledger` — DuckDB summaries of local and cluster ledgers.

## 4. T3 Full-Neon Orchestration Protocol (Hub-and-Spoke)
1. **Context bootstrap (read 3 files only)**: `research/PROGRAM.md`, `research/HYPOTHESES.md`, and `just leaderboard`.
2. **Parallel fan-out**: Coordinator (Gemini 4 Neon) decomposes up to 4 orthogonal hypotheses (1:1 with `lane0..lane3`) and launches Neon child tasks via `delegate_task` with `isolation: "worktree"` and `mode: "async"`.
3. **Child done criteria**: passes `just check-fast`, commits to its worktree branch, runs `just train` / `just scout` (or `just gate`) from the committed SHA, and reports `branch + SHA + JSON metrics path`.
4. **Ratchet closeout**: Coordinator runs `just verify-diff`, merges only a strict winner surpassing the `±5.23%` noise floor with zero guard regressions, logs every run via `just log-exp`, updates `research/HYPOTHESES.md`, and settles/cleans discarded worktrees.
