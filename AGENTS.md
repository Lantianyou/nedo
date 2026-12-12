# NeDO Agent Rules

- **Independent repository** — `Lantianyou/nedo` is the sole development repository. Use `origin` and integrate into `main`. Never open, retarget or merge PRs against `zhojyu/nedo` or any upstream repository. Never push or sync changes upstream. Explicitly set the PR repository to `Lantianyou/nedo` and verify the remote owner before publishing.
- **Small, frequent merges** — Start from current `main`. Keep each change focused, check its diff against `main`, and integrate verified work promptly. Run `just verify-diff` and `just check` before merging. Preserve the locked exams. Benchmark upgrades require explicit approval and a separate commit.
- **Single local clone** — Use colocated jj and Git in `/home/lantianyou/nedo`. Never create extra clones. Run `just --list` for repo commands.
- **Research ratchet** — Model candidates must beat the calibrated noise floor (`docs/benchmarks/eval_v2/noise_floor.json`, ±5.23%) with zero guard regressions and zero explosions. Ingest script-generated metrics via `just log-exp --metrics-json`.
- **Ops boundary** — Hardware, NVIDIA drivers, BIOS, Tailscale, Grafana and NFS cleanup belong in `cluster-ops`.
