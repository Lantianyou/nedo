# NeDO Agent Rules

## Repository and integration

- `Lantianyou/nedo` is independent. Use only `origin` and `main` (legacy `nedo/unified` is retired; never recreate or push it). Never open, retarget or merge PRs against `zhojyu/nedo` or any upstream repo. Verify the remote owner before publishing; always target `--repo Lantianyou/nedo --base main`.
- Treat any research branch as a developing branch strictly ahead of `main`: each iteration and before cluster sync, run `just check-main-sync` (fetches `origin/main`) and rebase onto or merge `main` whenever it advances so orthogonal wins are absorbed.
- Promote verified wins to `main` promptly: once a `KEEP` change passes `just verify-diff` and `just check`, open a PR to `Lantianyou/nedo` `main` via T3 `pull_request_create` (`base="main"`) or advance `main` (`jj bookmark set main -r @-`) instead of stranding wins on a research branch.
- Use colocated jj and Git in the single clone at `/home/lantianyou/nedo`. Isolate concurrent edits in T3 worktrees or jj workspaces (`just ws-new`, `just ws-rm`) sharing the main `.venv`.

## Verification and research

- Keep `src/nedo/eval/`, `src/nedo/bench_v2/` and both `.auto/*_lock.sha256` files locked. Upgrades require explicit human approval and a dedicated commit with `NEDO_ALLOW_EXAM_EDIT=1`. Run `just verify-diff` before cluster sync because jj skips Git hooks.
- Use `just --list` for commands, `just check-changed`/`check-fast` for dev loops (`just check` to promote), and `just leaderboard`. Log metrics via `just log-exp --metrics-json`. Promote only beyond ±5.23% noise with zero regressions or explosions.
- Use checkpoint events, lane leases, `just sweep`, `just batch-run`, `/data/shared/assets/`, and `just board` (`--kind running`). Never poll GPUs or delegates. See [checkpoint screening](docs/CHECKPOINT_SCREENING.md) and [playbooks](research/PLAYBOOKS.md).
- Initialize mutable Warp kernel loop scalars with `float(0.0)` or `int(0)`. Keep hardware, drivers, BIOS, Tailscale, Grafana and NFS maintenance in `cluster-ops`.
