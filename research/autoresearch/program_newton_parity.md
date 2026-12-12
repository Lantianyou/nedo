# NeDO Autoresearch Program: Wave-1 Extended 10 Newton-Parity

> Inspired by Karpathy's `autoresearch` loop, adapted for NeDO's 3-node, 23-GPU RTX 4090 cluster and locked `bench_v2` evaluation contract. See [PLAYBOOKS.md](../PLAYBOOKS.md) and [BENCH_V2_EXTENDED_SPEC.md](../../docs/BENCH_V2_EXTENDED_SPEC.md).

## Mission & Strict Orthogonality

- **Primary Goal**: Drive NeDO V2's learned checkpoint quality to satisfy the **Wave 1 -> Wave 2 Promotion Rule** (`>= 3 of 4` active Extended 10 groups at `<= 2.0x` Newton-Parity ratio) with **zero Core 13 regressions** (`13/13 PASS` at both `K=15` and `K=30`).
- **Baseline Anchor** (`namg_v2_r055_4dc@750` on `4bd6b66` / `c146da7` f32 secant guard):
  - Core 13: `K=15` & `K=30` both `13/13 PASS`.
  - Extended 10: `K=30` `10/10 PASS` (0 violations). `ratios_vs_newton` (`K=30` / `K=15`):
    - `contact_filter`: `1.01x` / `1.06x` (already `<= 2.0x`)
    - `nonlin_lowfreq`: `5.91x` / `101.82x`
    - `manip`: `14.40x` / `96.33x`
    - `friction_time`: `73.57x` / `13913.76x`
- **Strict Orthogonality Contract**:
  - **NEVER modify** `src/nedo/nn/fused/**` (owned by concurrent inference/solver stabilization work).
  - **NEVER modify** locked evaluation paths (`src/nedo/eval/**`, `src/nedo/bench_v2/**`, `.auto/*_lock.sha256`).
  - **Lane Saturation & Coexistence**: Prefer `lane1`, `lane2`, `lane3` (12 GPUs); automatically overflow onto `lane0` (4 GPUs) and `scout0` (3 GPUs) when free & unlocked for 19-GPU concurrent training, leaving `scout1` + `solo0` (4 GPUs) always ready for async eval and fanning out to up to 13 GPUs (`--all-free --include-latency-slot`) during drain.

## Dual-Tier Mutation Surface

1. **Tier 1 (Config & Curriculum Evolution — default fast loop)**:
   - Mutates validated `GeneralistConfig` fields (loss preconditioning `precond_h025/h050`, family weights, `sa_amg_nn_residual`, `cloth_dat_unproj_weight`, `iter_budgets`, `unroll_steps`, `lr_max`, `ema_decay`) with fixed 500-step 4-GPU DDP runs (~8.5 min/trial).
   - Warm-starts from the current promoted champion checkpoint once a candidate beats the incumbent beyond the `+-5.23%` noise floor.
2. **Tier 2 (Isolated Worktree Code Mutations — scoped to `train/nn`)**:
   - Allowed files ONLY: `src/nedo/train/multiphysics/**`, `src/nedo/nn/multigrid.py`, `src/nedo/nn/features.py`, `src/nedo/nn/coarsening.py`, `src/nedo/nn/sa_amg.py`.
   - Every Tier-2 patch runs inside an isolated git worktree (`ar/<campaign>/<trial_id>`), must pass path guardrails + `ruff` + `ty` + `eval_lock` + `repo_lint` + CPU pytest before syncing to NFS, and is auto-deleted on DISCARD or preserved for PR review on KEEP.

## Ratchet Rule (Tiered Pareto Anti-Seesaw Gate · `NEDO_HOI_SPEC.md` §5.2)

1. **Stage-1 Hard Redlines (Zero Tolerance -> immediate `DISCARD`)**:
   - Core 13 `K=15` and `K=30` MUST both remain `stage1_pass=True` with `0` violations (`13/13 PASS`).
   - Extended 10 violation counts (`K=15`, `K=30`) MUST NOT regress relative to the current incumbent.
2. **Tiered Pareto Anti-Seesaw Guardrails (Extended 10 `K=30` per-group ratios vs Newton)**:
   - **Green-zone groups (incumbent `<= 2.0x` Newton)**: pass if candidate stays `<= 1.5x`, OR stays `<= 2.0x` with `<= 15%` regression vs historical champion best (`<= 1.15x` best). Prevents noise in already-solved groups (e.g. `contact_filter` `1.01x -> 1.08x`) from blocking cross-group wins.
   - **Unmet gap groups (incumbent `> 2.0x` Newton)**: **strictly forbidden to regress more than `10%` relative to current incumbent (`candidate / incumbent > 1.10x`)**. Any candidate that improves `composite_score` (or structural milestones) while breaching this guardrail is forcibly demoted to **`SCOUT`** (recording `pareto_seesaw_blocked` and the offending group deltas) and **never promoted to Champion** (blocking `t007`-style `manip` `+44.7%` seesaws).
3. **Promote to `KEEP / NEW CHAMPION`** iff Stage-1 passes, Tiered Pareto guard passes with zero breaches, AND:
   - Strictly fewer Extended 10 `K=30` violations or strictly more groups at `<= 2.0x` Newton-Parity (without composite regression `> 5.23%`), OR
   - Composite Newton-Parity score improves by `> 5.23%` over current incumbent.

## Commands

```bash
just autoresearch-plan
just autoresearch-dry-run
just autoresearch-run
just autoresearch-status
just autoresearch-stop
```
