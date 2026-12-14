# NeDO Agent Rules

## Repository and integration

- `Lantianyou/nedo` is independent: use only `origin` and `main` (legacy `nedo/unified` is retired; never recreate or push it). Never open, retarget, or merge PRs against `zhojyu/nedo` or any upstream; always target `--repo Lantianyou/nedo --base main`.
- Keep research branches ahead of `main`: each iteration and before cluster sync, run `just check-main-sync` and rebase/merge `main` when it advances.
- Promote verified `KEEP` wins to `main` promptly after `just verify-diff` and `just check` via T3 `pull_request_create` (`base="main"`) or `jj bookmark set main -r @-`.
- Use colocated jj + Git at `/home/lantianyou/nedo`; isolate concurrent edits in T3 worktrees or `just ws-new`/`ws-rm` sharing `.venv`.

## Cluster GPU-first and verification

- **Default to the 23-GPU RTX 4090 cluster and GPU parallelism (including all subagents)**: wall-clock parallelism is top priority—run directly on cluster GPUs via `just gpu-run`, `just test-gpu`, `just test-fast`, `just batch-run`, `just sweep`, and `just train` instead of CPU-first trial loops or running GPU workloads on the local desktop GB10 (`alan`, `--local` only when explicitly requested). `just gpu-run` and `just test-gpu` auto-snapshot dirty worktrees onto free leased cluster cards.
- Keep `src/nedo/eval/`, `src/nedo/bench_v2/`, and `.auto/*_lock.sha256` locked (human approval + `NEDO_ALLOW_EXAM_EDIT=1`). Run `just verify-diff` before cluster sync.
- Use `just --list`, `just check-changed`/`test-gpu` for dev loops (`just check` to promote), `just leaderboard`, and `just log-exp --metrics-json`. Promote only beyond ±5.23% noise with zero regressions/explosions.
- Use checkpoint events, lane leases, `/data/shared/assets/`, and `just board` (`--kind running`). Never poll GPUs or delegates. See [checkpoint screening](docs/CHECKPOINT_SCREENING.md) and [playbooks](research/PLAYBOOKS.md).
- Initialize mutable Warp loop scalars with `float(0.0)`/`int(0)`. Keep host/driver/BIOS/Tailscale/Grafana/NFS ops in `cluster-ops`.
