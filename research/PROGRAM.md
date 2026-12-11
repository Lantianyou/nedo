# NeDO Autoresearch Program (`research/PROGRAM.md`)

> Modeled on Karpathy's `autoresearch` ratchet + Gemini 4 Neon `/swarm` coordination over the 3-node 23×4090 cluster.

## 1. Mission
Advance NeDO's unified physics-preconditioned learned dynamics solver (`nedo/unified`) on the locked `bench_v2` / `eval-v2.2` physical gates — eliminating stiff articulated freezing, rod locking, and contact penetration while preserving single-family accuracy and RTX 4090 E2E latency.

## 2. Cluster Budget & Two-Stage Funnel
- **Training lanes (4 × 4-GPU PCIe x16 DDP, atomically locked via NFS)**:
  - `lane0`: `gpu-130:0,1,2,3`
  - `lane1`: `gpu-130:4,5,6,7`
  - `lane2`: `gpu-131:0,3,4,5`
  - `lane3`: `gpu-133:4,5,6,7`
- **Eval pool (6 GPUs)**: `gpu-131:1,2,6` + `gpu-133:1,2,3`
- **Exclusive latency GPU**: `gpu-133:0`
- **Fixed wall-clock funnel**:
  - **Stage 1 (Scout — 10–15 min)**: Fast canary + target physical axis (`--profile fast`). Discard immediately unless the target axis improves beyond the `±5.23%` noise floor with 0 explosions.
  - **Stage 2 (Full Gate — 30–60 min)**: Only Stage 1 survivors run full `--profile standard` / `eval-v2.2` + 300f rollout + latency check.

## 3. Binary Keep-or-Discard Ratchet
An experiment is `KEEP` if and only if:
1. `just check` passes (including `.auto/eval_lock.py --verify` — zero edits to locked exam files).
2. Primary objective improves strictly beyond noise floor (`> 5.23%`) over the current champion SHA.
3. Zero regressions on single-family guards (Cloth / Tet / ABD / Rod), zero explosions (`0/28`), and zero unapproved latency regression.

Otherwise the experiment is `DISCARD`:
- Append the exact script-measured row to `research/EXPERIMENTS.jsonl` via `just log-exp`.
- Record the physical failure mode in `research/HYPOTHESES.md` under **Falsified / Discarded**.
- Destroy the worker worktree and temporary branch immediately.

## 4. Forbidden Write Scope During Loops
- `src/nedo/eval/*` (SHA256-locked in `.auto/eval_v2_lock.sha256`)
- `src/nedo/bench_v2/*`
- Manual edits to numerical columns in `research/EXPERIMENTS.jsonl`

## 5. Human Checkpoints
Humans retain exclusive control over:
1. Changing research objectives or benchmark/gate definitions.
2. Approving new external dependencies or cluster infrastructure changes.
3. Pushing milestones to `fork` / opening upstream PRs.
