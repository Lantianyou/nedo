# NeDO Agent Operating Rules (Full-Neon Swarm Edition)

## 1. Repository & Branch Topology
- **Single local clone**: `/home/lantianyou/nedo` is the only local clone. Never `git clone` extra `~/nedo-*` directories.
- **Active integration branch**: `nedo/unified` (`main` tracks sealed V3 baseline `fork/main`).
- **Parallel isolation**: Never let multiple editing agents mutate `/home/lantianyou/nedo` concurrently. Use `/swarm` with `workspace: "share"`, T3 `delegate_task` with `isolation: "worktree"`, or `just worktree-new <name>` (shares `.venv` via symlink; zero 6 GB duplication).

## 2. Hard Red Lines (Immutable Exam & Anti-Clutter)
- **Never edit locked evaluation files** during research loops: `src/nedo/eval/*` (enforced by `.auto/eval_v2_lock.sha256`) and `src/nedo/bench_v2/*`. Upgrading the benchmark requires a dedicated human-approved infrastructure commit, never a side effect of an experiment.
- **Never hand-transcribe experiment metrics**: always write results via `just log-exp ...` (ingesting script-generated JSON) into `research/EXPERIMENTS.jsonl` and query with `just leaderboard` / `just query`.
- **Never leave `git stash` or `wip/*` clutter**: every experiment ends in a binary `KEEP` (merged into integration branch) or `DISCARD` (logged to `research/EXPERIMENTS.jsonl` + falsified lesson added to `research/HYPOTHESES.md`, then worktree & branch deleted).
- **Never poll GPUs with LLM sleep loops**: rely on `scripts/cluster/submit.py` atomic NFS lane locks and `--auto-bench` event hooks.

## 3. Standard Commands (Always Use `just`)
- `just status` — 3-node GPU utilization & NFS lane lease locks (`lane0`..`lane3`).
- `just check-fast` — `ruff` + `ty` + `eval-v2` SHA256 lock + cluster unit tests.
- `just check` — full `.auto/checks.sh` gate (lint, types, exam lock, FD checks, canaries, core tests).
- `just train <name> [lane] -- <generalist args>` — sync exact Git SHA to NFS, atomically claim a 4-GPU DDP lane, and launch in an isolated process group (`setsid`).
- `just kill-lane <lane>` / `just kill-run <name>` — cleanly kill remote process group and release its NFS lock.
- `just bench <name> [ckpt] [profile]` — run parallel benchmark across the 6-GPU eval pool.
- `just leaderboard` — DuckDB summary of `research/EXPERIMENTS.jsonl`.

## 4. Full-Neon Swarm Protocol
1. **Context bootstrap (read 3 files only)**: `research/PROGRAM.md`, `research/HYPOTHESES.md`, and `just leaderboard`.
2. **Parallel execution**: Coordinator (Gemini 4 Neon) decomposes up to 4 orthogonal hypotheses (1:1 with `lane0..lane3`) and spawns Neon workers with `workspace: "share"`.
3. **Worker done criteria**: passes `just check-fast`, commits to branch, runs `just train` / `just bench` from committed SHA, reports SHA + JSON metrics.
4. **Ratchet closeout**: Coordinator verifies zero exam-file diff, merges only a strict winner surpassing the `±5.23%` noise floor with zero guard regressions, logs every run via `just log-exp`, updates `research/HYPOTHESES.md`, and kills/removes all worker worktrees.
