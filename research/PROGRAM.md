# NeDO Autoresearch Program (`research/PROGRAM.md`)

> Modeled on Karpathy's `autoresearch` ratchet + T3 Code native Hub-and-Spoke orchestration (`delegate_task` with `isolation: "worktree"`, all-Neon) over the 3-node 23×4090 cluster.

## 1. Mission
Build a **100× better general neural dynamics solver** on top of upstream NeDO (`zhojyu/nedo`) through systematic, falsifiable experiments on `main` — advancing our physics-preconditioned learned dynamics solver on the locked `bench_v2` / `eval-v2.2` physical gates to eliminate stiff articulated freezing, rod locking, large-`dt` rotational drift, and contact penetration while pushing RTX 4090 E2E latency and cross-family accuracy orders of magnitude beyond classical and baseline neural solvers.

## 2. Cluster Budget & Two-Stage Funnel
- **Training lanes (4 × 4-GPU PCIe x16 DDP, atomically locked via NFS)**:
  - `lane0`: `gpu-130:0,1,2,3`
  - `lane1`: `gpu-130:4,5,6,7`
  - `lane2`: `gpu-131:0,3,4,5`
  - `lane3`: `gpu-133:4,5,6,7`
- **Eval pool (6 GPUs)**: `gpu-131:1,2,6` + `gpu-133:1,2,3`
- **Exclusive latency GPU**: `gpu-133:0`
- **Fixed wall-clock funnel**:
  - **Stage 1 (`just scout` — `--profile fast`, ~60–90s eval after 10–15 min train)**: Fast canary + target physical axis. Discard immediately unless the target axis improves beyond the `±5.23%` noise floor with 0 explosions.
  - **Stage 2 (`just gate` — `--profile standard`, after 30–60 min train)**: Only Stage 1 survivors run full `bench_v2` / `eval-v2.2` + 300f rollout + latency check.

## 3. Binary Keep-or-Discard Ratchet
An experiment is `KEEP` if and only if:
1. `just verify-diff` and `just check` pass (zero edits to locked exam files; `.auto/eval_lock.py --verify` green).
2. Primary objective improves strictly beyond the noise floor (`> 5.23%`) over the current champion SHA.
3. Zero regressions on single-family guards (Cloth / Tet / ABD / Rod), zero explosions (`0/28`), and zero unapproved latency regression.

Otherwise the experiment is `DISCARD`:
- Append the script-measured row to `research/EXPERIMENTS.jsonl` via `just log-exp --metrics-json ...`.
- Record the physical failure mode in `research/HYPOTHESES.md` under **Falsified / Discarded**.
- Abandon the discarded change (`jj abandon <rev>`) and delete the workspace / worktree immediately (no `wip/*` or stale anonymous heads).

## 4. Forbidden Write Scope During Loops (Enforced by `just verify-diff` & `scripts/hooks/pre-commit`)
- `src/nedo/eval/*` (SHA256-locked in `.auto/eval_v2_lock.sha256`)
- `src/nedo/bench_v2/*`
- Manual edits to numerical columns in `research/EXPERIMENTS.jsonl`

## 5. T3 Operating Pattern (No `/swarm` Needed)
1. Open one top-level thread in T3 Code `nedo` (defaults to Gemini 4 Neon High + worktree mode).
2. Read only 3 sources: `research/PROGRAM.md`, `research/HYPOTHESES.md`, and `just leaderboard`.
3. Ask the Coordinator to fan out 2–4 orthogonal hypotheses using T3 `delegate_task(isolation="worktree", mode="async")` (Neon calling Neon).
4. Review results from `EXPERIMENTS.jsonl` / `just cluster-ledger`, merge only the single verified winner into `main`, and settle finished threads via T3.

## 6. Human Checkpoints
Humans retain exclusive control over:
1. Changing research objectives or benchmark/gate definitions (commits with `NEDO_ALLOW_EXAM_EDIT=1`).
2. Approving new external dependencies or cluster infrastructure changes (in T3 project `cluster-ops`).
3. Pushing milestones to `origin` (`Lantianyou/nedo`) / opening upstream PRs.
