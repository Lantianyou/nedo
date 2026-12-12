# NeDO Autoresearch Program (`research/PROGRAM.md`)

> Modeled on Karpathy's `autoresearch` ratchet + T3 Code durable workflows and isolated research worktrees over the 3-node 23×4090 cluster.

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
- **Before DDP** use [the research playbooks](PLAYBOOKS.md) to freeze the control, verify the mechanism, and run one-factor development diagnostics. An agent owns a hypothesis. The cluster assigns devices only when work is ready. The scheduler can lend idle DDP lanes to short sweeps, drains in-flight points when training queues, and excludes the latency card from sweeps.
- **Promotion funnel**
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

## 5. T3 operating pattern

1. Bootstrap with this program, `research/HYPOTHESES.md`, and `just leaderboard`. Use `just board list` to identify duplicates and unmet prerequisites before starting any GPU work.
2. Claim one question per owner. Independent edits can use isolated T3 worktrees. Keep a shared control and label deliberate replication explicitly. Give a second owner a different method or an independent verification question.
3. Follow [PLAYBOOKS.md](PLAYBOOKS.md). Run `just sweep` for independent parameter values or `just queue-screen` for training. T3 continues submitted work while the coordinator handles another question. The executor posts JSON evidence and a review task.
4. Compare the evidence against the frozen control. After two negative variants with the same premise, test the premise directly. Log each decision, close the review with evidence, and apply the ratchet above.
5. Measure time to first usable result, time to decision, actual occupied devices, repeat drift and failed work separately. A peak utilization sample cannot establish useful throughput.

## 6. Human Checkpoints
Humans retain exclusive control over:
1. Changing research objectives or benchmark/gate definitions (commits with `NEDO_ALLOW_EXAM_EDIT=1`).
2. Approving new external dependencies or cluster infrastructure changes (in T3 project `cluster-ops`).
3. Pushing milestones to `fork` / opening upstream PRs.
