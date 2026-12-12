# NeDO Agent Operating Rules (T3-First Full-Neon Edition)

## 1. Repository & Version Control (Colocated `jj` + Git)
- **Single local clone (colocated `jj`)**: `/home/lantianyou/nedo` is the only local clone, initialized with **`jj git init --colocate`** (`.jj/` + `.git/` coexist). Never clone extra `~/nedo-*` directories.
- **Primary VCS**: Use **`jj`** for daily version control (`jj status`, `jj diff`, `jj log`, `jj describe`, `jj commit`, `jj new`, `jj rebase`, `jj abandon`, `jj op undo`, `jj git fetch`, `jj git push`).
- **Active integration bookmark**: `nedo/unified` (`main` tracks sealed V3 baseline `main@fork`).
  - Advance mainline cleanly after passing `just verify-diff` + `just check`: `jj bookmark set nedo/unified -r @-`.
  - Push to fork when approved: `jj git push --remote fork --bookmark nedo/unified`.
- **Parallel isolation (T3 worktrees + `jj` workspaces)**: Never let multiple editing agents mutate `/home/lantianyou/nedo` concurrently.
  - When parallel research is requested, the coordinator gives each independent hypothesis its own T3 worktree via **`delegate_task(isolation="worktree", mode="async")`**. An owner claims a question on the board. Only the executor acquires GPUs, at dispatch time. T3 creates Git worktrees under `~/.t3/worktrees/nedo/`; colocated `jj` automatically imports their commits on the next `jj` command in `/home/lantianyou/nedo`, and `just verify-diff` / `just sync` / `just train` / `just bench` / `just log-exp` work identically in both `jj` workspaces and T3 Git worktrees.
  - T3 project setup (`worktree-setup`) automatically symlinks `/home/lantianyou/nedo/.venv` into every new worktree (`.venv` is gitignored so `jj` never auto-snapshots the symlink).
  - For manual CLI isolation: use **`just ws-new <name> [rev]`** and **`just ws-rm <name>`** (`jj workspace add` / `remove`, sharing `.venv`). Inspect state with `just vcs-status`.
- **Ops separation**: Hardware, NVIDIA drivers, BIOS, Tailscale, Grafana, and NFS cleanup belong in the separate T3 project `cluster-ops` (`/home/lantianyou/Projects/cluster-ops`), never in `nedo` threads.

## 2. Hard Red Lines (Immutable Exam & Anti-Clutter)
- **Never edit locked evaluation files** during research loops: `src/nedo/eval/*` (enforced by `.auto/eval_v2_lock.sha256` and `scripts/hooks/pre-commit`) and `src/nedo/bench_v2/*`. Because `jj` does not run Git `pre-commit` hooks, **always run `just verify-diff`** before advancing `nedo/unified` or syncing to the cluster. Upgrading the benchmark requires a dedicated human-approved commit with `NEDO_ALLOW_EXAM_EDIT=1`.
- **Never hand-transcribe experiment metrics**: always ingest script-generated JSON via `just log-exp --metrics-json ...` into `research/EXPERIMENTS.jsonl` and query with `just leaderboard` / `just query` / `just cluster-ledger`.
- **Never leave `wip/*` clutter or stale anonymous heads**: every experiment ends in a binary `KEEP` (rebased/merged and `jj bookmark set nedo/unified`) or `DISCARD` (logged to `research/EXPERIMENTS.jsonl` + falsified lesson added to `research/HYPOTHESES.md`, then `jj abandon <rev>` and workspace/worktree removed).
- **Never poll GPUs or child delegates with sleep loops**: rely on T3 async wakeup, `scripts/cluster/submit.py` atomic NFS lane locks, and `--auto-bench` event hooks.

## 3. Standard Commands (Always Use `just`)
- `just board list` and `just board claim <owner> [id]` — find existing work before implementing a hypothesis. Keep the returned token private.
- `just sweep <name> --param alpha_n=1,.1,.01 --scenes membrane --K 8 --plan` — preview a single-factor diagnostic. Remove `--plan` after verification to submit through T3. Pass `--claim "$token"` to transfer the task.
- `just preflight --funnel -- <generalist args>` then `just queue-screen <name> any-4gpu -- <generalist args>` — validate on CPU, queue by resource demand, screen checkpoints and return decisions through T3.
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

## 4. T3 research protocol

1. Bootstrap from `research/PROGRAM.md`, `research/HYPOTHESES.md`, and `just leaderboard`. Follow [the relevant playbook](research/PLAYBOOKS.md) when planning or submitting work.
2. Check `just board list` before allocating work. Record the control, one mechanism, primary metric, guards and a stop condition. Reuse existing issues and measurements. Separate owner, GPU job and review. Never reserve a lane in a prompt.
3. Commit in the isolated worktree, run `just verify-diff`, then use the cheapest falsifying diagnostic. Prefer an array of independent points over sequential local GPU loops. Use `queue-screen` for justified DDP runs. While T3 owns the job, work on another ready question or wait for completion.
4. Return the branch, SHA, job ID and JSON evidence. On review, check actual backend, coverage and numerical drift. Log every run with `just log-exp --metrics-json ...`. Record discarded hypotheses, close the review with evidence and clean up the finished experiment.
5. Run `just verify-diff` and `just check` before integration. A solver KEEP requires a strict improvement beyond the ±5.23% noise floor with zero guard regressions. Workflow completion and development screens carry no promotion authority.
