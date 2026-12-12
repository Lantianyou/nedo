# NeDO Agent Rules

- **Single local clone**: `/home/lantianyou/nedo` (colocated `jj` + Git). Never clone extra `~/nedo-*` directories. Run `just --list` for repo commands (`just verify-diff`, `just check-fast`, `just check`, `just status`, `just train`, `just scout`, `just gate`, `just leaderboard`, `just log-exp`).
- **Ops boundary**: Hardware, NVIDIA drivers, BIOS, Tailscale, Grafana, and NFS cleanup belong in the `cluster-ops` project, never here.
- **Ratchet**: Merge to `main` only after `just verify-diff` passes and a candidate strictly beats the incumbent beyond the calibrated noise floor (`docs/benchmarks/eval_v2/noise_floor.json`, `±5.23%`) with zero guard regressions and zero explosions.
- **Domain context**: Read `research/HYPOTHESES.md` before designing solver experiments to avoid re-running falsified ideas.
