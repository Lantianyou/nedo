# NeDO Unified Command Center (T3 Code + Gemini 4 Neon)
set shell := ["bash", "-euo", "pipefail", "-c"]

export PYTHONPATH := justfile_directory() + "/src"
py := ".venv/bin/python"
nedo := ".venv/bin/nedo"
ruff := ".venv/bin/ruff"
ty := ".venv/bin/ty"
pytest := ".venv/bin/pytest"
prek := ".venv/bin/prek"

# List available recipes
default:
    @just --list

# Install prek git hooks from .pre-commit-config.yaml (pre-commit: exam lock, ruff, locks, repo lint; pre-push: + ty, CPU tests)
install-hooks:
    @if [ -x "{{prek}}" ]; then \
        if [ -n "$(git config --get core.hooksPath || true)" ]; then git config --unset-all core.hooksPath; echo "[hooks] removed legacy core.hooksPath"; fi; \
        {{prek}} install --hook-type pre-commit --hook-type pre-push; \
        echo "[hooks] prek hooks installed (jj skips git hooks: run 'just jj-setup' once, then push with 'jj ship')"; \
    elif command -v prek >/dev/null 2>&1; then \
        if [ -n "$(git config --get core.hooksPath || true)" ]; then git config --unset-all core.hooksPath; echo "[hooks] removed legacy core.hooksPath"; fi; \
        prek install --hook-type pre-commit --hook-type pre-push; \
        echo "[hooks] prek hooks installed via PATH (jj skips git hooks: run 'just jj-setup' once, then push with 'jj ship')"; \
    else \
        chmod +x scripts/hooks/pre-commit; \
        git config core.hooksPath scripts/hooks; \
        echo "[hooks] prek not found; installed fallback core.hooksPath=scripts/hooks (run 'uv sync' to enable full prek pre-commit/pre-push hooks)"; \
    fi

# Add repo-level jj alias `jj ship [jj git push args]`: runs `just pre-push`, then `jj git push` (jj skips git hooks)
jj-setup:
    jj --no-pager config set --repo aliases.ship '["util", "exec", "--", "bash", "-c", "cd \"$JJ_WORKSPACE_ROOT\" && just pre-push && jj git push \"$@\"", ""]'
    @echo "[jj] alias installed: 'jj ship -b <bookmark>' == just pre-push && jj git push -b <bookmark>"

# Pre-push gate (`jj ship`): prek pre-push stage in git checkouts, check-fast in non-colocated jj workspaces
pre-push:
    @if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then just ci-local; else just check-fast; fi

# Run exactly what the GitHub Actions `cpu` job runs (all prek hooks at the pre-push stage over all files)
ci-local:
    {{prek}} run --all-files --hook-stage pre-push

# Fast local pre-flight (same checks as `ci-local`, without prek/git: also works in jj workspaces)
check-fast:
    {{ruff}} check .
    {{ty}} check
    {{py}} .auto/eval_lock.py --verify
    {{py}} .auto/repo_lint.py --check-docs
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {{pytest}} -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"

# Ultra-fast incremental pre-flight: lint + ty + locks + parallel cluster GPU/CPU tests on touched test files
check-changed base="main":
    {{ruff}} check .
    {{ty}} check
    {{py}} .auto/eval_lock.py --verify
    {{py}} .auto/repo_lint.py --check-docs
    @CHANGED="$(git diff --name-only {{base}}...HEAD -- 'tests/test_*.py' 2>/dev/null || true; git diff --name-only -- 'tests/test_*.py' 2>/dev/null || true)"; \
    CHANGED="$(echo "$CHANGED" | sort -u | awk 'NF && system("[ -f \"" $0 "\" ]") == 0')"; \
    if [ -n "$CHANGED" ]; then \
        echo "[check-changed] running touched test files on cluster GPUs in parallel:"; echo "$CHANGED"; \
        {{py}} scripts/cluster/gpu_run.py pytest -q -m "not slow" $CHANGED; \
    else \
        CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {{pytest}} --lf --lfnf=none -q -m "cpu and not slow" || true; \
    fi

# Run CPU unit tests with the GPU hidden (mirrors CI `cpu` job; prefer `just test-gpu` / `just test-fast` for dev)
test-cpu:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {{pytest}} -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"

# Run any Python script, module, pytest, or command on 1 leased free cluster RTX 4090 (supports dirty worktree snapshots)
[positional-arguments]
gpu-run +args:
    {{py}} scripts/cluster/gpu_run.py exec "$@"

# Run fast GPU tests sharded across free cluster RTX 4090s in parallel (pass --local for local host)
[positional-arguments]
test-gpu *args:
    {{py}} scripts/cluster/gpu_run.py pytest -q -m "cuda and not slow" "$@"

# Run all GPU tests including slow tests sharded across free cluster RTX 4090s in parallel
[positional-arguments]
test-gpu-all *args:
    {{py}} scripts/cluster/gpu_run.py pytest -q -m cuda "$@"

# Run full fast suite (GPU + CPU tests together) sharded across free cluster RTX 4090s in parallel
[positional-arguments]
test-fast *args:
    {{py}} scripts/cluster/gpu_run.py pytest -q -m "not slow" "$@"

# Full verification suite (.auto/checks.sh: lint, ty, locks, then CPU + parallel cluster GPU tests concurrently)
check:
    bash .auto/checks.sh

# Check that HEAD is not behind main/origin/main (fetches origin/main best-effort) and surface PR promotion reminder
check-main-sync base="main":
    {{py}} .auto/repo_lint.py --check-main-sync --fetch --base {{base}}

# Pre-merge audit: confirm HEAD includes base/main, zero diff in locked exam paths vs base, no wip/* branches + check-fast
verify-diff base="main":
    {{py}} .auto/repo_lint.py --check-main-sync --base {{base}}
    @if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then \
        TOUCHED="$(jj --no-pager diff --from "fork_point({{base}} | @)" --to "@" --summary src/nedo/eval src/nedo/bench_v2 .auto/eval_v2_lock.sha256 .auto/bench_v2_lock.sha256 | awk '!($1 == "A" && $2 == ".auto/bench_v2_lock.sha256") { print $2 }' | sort -u || true)"; \
    else \
        TOUCHED="$( { git diff --name-only {{base}}...HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256; git diff --name-only HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256; git diff --diff-filter=MD --name-only {{base}}...HEAD -- .auto/bench_v2_lock.sha256; git diff --diff-filter=MD --name-only HEAD -- .auto/bench_v2_lock.sha256; } | sort -u || true )"; \
    fi; \
    if [ -n "$TOUCHED" ]; then \
        echo "[verify-diff] FAIL: locked evaluation files modified vs {{base}}:" >&2; \
        echo "$TOUCHED" >&2; \
        exit 1; \
    fi; \
    WIP_BRANCHES="$(git branch --list 'wip/*' 2>/dev/null || true)"; \
    if [ -n "$WIP_BRANCHES" ]; then \
        echo "[verify-diff] FAIL: stale wip/* branches present (delete or settle first):" >&2; \
        echo "$WIP_BRANCHES" >&2; \
        exit 1; \
    fi; \
    echo "[verify-diff] PASS: zero edits to locked exam paths vs {{base}} and zero wip/* branches"
    just check-fast

# Live 3-node GPU status + active NFS lane leases + nedod warm pool
status *args="":
    {{py}} scripts/cluster/submit.py status {{args}}

# Deploy or restart nedod control plane (gpu-130:8765) and 3-node warm GPU agents
daemon-deploy *args="":
    {{py}} scripts/cluster/deploy_daemon.py {{args}}

# Launch 1-GPU independent training experiment via nedod atomic slot lease
train-1gpu name *args="":
    {{py}} scripts/cluster/submit.py train --name {{name}} --lane auto-1gpu -- {{args}}

# Fast 2-stage funnel benchmark: ~15s Stage-0 K=30 screen, auto-promotes winners to full Stage-2
bench-funnel name ckpt profile="extended":
    {{py}} scripts/cluster/submit.py bench --name {{name}} --profile {{profile}} --ckpt {{ckpt}} --funnel

# Instant (<20ms, 0 SSH) live benchmark leaderboard from nedod SQLite WAL
nedod-leaderboard *args="":
    {{py}} scripts/cluster/submit.py leaderboard {{args}}

# Push jj revset or git ref to immutable NFS checkout (/data/shared/checkouts/<sha>)
sync ref="HEAD":
    {{py}} scripts/cluster/submit.py sync --ref {{ref}}

# Launch training on an atomically locked lane (default: auto=4-GPU DDP; auto-flex/auto-all for 23-GPU saturation)
train name lane="auto" *args="":
    {{py}} scripts/cluster/submit.py train --name {{name}} --lane {{lane}} -- {{args}}

# Enqueue a zero-gap chained training run (dispatches immediately if a matching lane is free)
queue-add name target="any-4gpu" *args="":
    {{py}} scripts/cluster/submit.py queue add --name {{name}} --target {{target}} -- {{args}}

# Screen each numbered checkpoint and promote survivors on an evaluation GPU
train-screen name lane="auto" *args="":
    {{py}} scripts/cluster/submit.py train --name {{name}} --lane {{lane}} --auto-bench funnel -- {{args}}

queue-screen name target="any-4gpu" *args="":
    {{py}} scripts/cluster/submit.py queue add --name {{name}} --target {{target}} --auto-bench funnel -- {{args}}

# Replay unfinished auto-bench events using the original checkout
retry-bench name:
    {{py}} scripts/cluster/submit.py retry-bench --name {{name}}

# Run a single diagnostic against an existing immutable NFS checkpoint
screen-cluster name ckpt scene="extreme_stiff_1e8_coupled" k="30":
    {{py}} scripts/cluster/submit.py screen --name {{quote(name)}} --ckpt {{quote(ckpt)}} --scene {{quote(scene)}} --k {{k}}

# Local development diagnostic on a cached certified reference, no ledger entry
screen ckpt out *args="":
    {{py}} scripts/cluster/screen.py --ckpt {{quote(ckpt)}} --out {{quote(out)}} {{args}}

# List pending zero-gap queued training runs
queue-list:
    {{py}} scripts/cluster/submit.py queue list

# Clear pending queued training runs
queue-clear:
    {{py}} scripts/cluster/submit.py queue clear

# Cleanly kill remote DDP process group by lane and release NFS lock
kill-lane lane:
    {{py}} scripts/cluster/submit.py kill --lane {{lane}}

# Cleanly kill remote DDP process group by run name and release NFS lock
kill-run name:
    {{py}} scripts/cluster/submit.py kill --name {{name}}

# Stage 1 Scout: fast 60-90s cluster benchmark gate across 6 eval GPUs
scout name ckpt:
    {{py}} scripts/cluster/submit.py bench --name {{name}} --profile fast --ckpt {{ckpt}}

# Stage 2 Full Gate: standard protocol A+B + K-scaling benchmark across 6 eval GPUs
gate name ckpt:
    {{py}} scripts/cluster/submit.py bench --name {{name}} --profile standard --ckpt {{ckpt}}

# Generic cluster benchmark wrapper
bench name ckpt="" profile="standard":
    @if [ -n "{{ckpt}}" ]; then \
        {{py}} scripts/cluster/submit.py bench --name {{name}} --profile {{profile}} --ckpt {{ckpt}}; \
    else \
        {{py}} scripts/cluster/submit.py bench --name {{name}} --profile {{profile}}; \
    fi

# Query research/EXPERIMENTS.jsonl via DuckDB SQL
query sql:
    duckdb -c "{{sql}}"

# Print Keep/Discard experiment leaderboard from research/EXPERIMENTS.jsonl
leaderboard:
    duckdb -c "SELECT ts, exp_id, decision, sha, lane, dev_gm, holdout_gm, p50_ms, note FROM read_json_auto('research/EXPERIMENTS.jsonl') ORDER BY ts DESC LIMIT 20;"

# Query cluster unified benchmark ledger directly over SSH via DuckDB
cluster-ledger:
    ssh -o ConnectTimeout=10 gpu-130 'cat /data/shared/runs/unified/experiments.jsonl 2>/dev/null || true' | duckdb -c "SELECT ts, name, git_sha, profile, stage1_pass, tier0_pass, ipc_zero_pen_pass, non_freeze_pass, n_violations, wall_s FROM read_json('/dev/stdin', format='newline_delimited', columns={ts:'VARCHAR',name:'VARCHAR',git_sha:'VARCHAR',profile:'VARCHAR',stage1_pass:'BOOLEAN',tier0_pass:'BOOLEAN',ipc_zero_pen_pass:'BOOLEAN',non_freeze_pass:'BOOLEAN',n_violations:'INTEGER',wall_s:'DOUBLE'}) ORDER BY ts DESC LIMIT 20;"

# Append a structured experiment row via script (supports local or /data/... summary JSON)
log-exp *args:
    {{py}} scripts/research/log_exp.py {{args}}

# Zero-invasion sidecar sync from NFS run logs into a local SSD Aim repository
aim-sync *args:
    {{py}} scripts/research/aim_sync.py {{args}}

# Bootstrap isolated Python 3.11 Aim sidecar venv & local SSD repo on gpu-130 (avoids NFS RocksDB locks)
aim-setup-remote host="gpu-130" aim_dir="/data/local/aim":
    ssh -o ConnectTimeout=10 {{host}} "mkdir -p {{aim_dir}}/repo && uv venv --python 3.11 {{aim_dir}}/.venv && uv pip install --python {{aim_dir}}/.venv/bin/python 'aim>=3.21' PyYAML && {{aim_dir}}/.venv/bin/aim init --repo {{aim_dir}}/repo"
    @echo "[aim] ready on {{host}}:{{aim_dir}} — run sync via: ssh {{host}} '{{aim_dir}}/.venv/bin/python <checkout>/scripts/research/aim_sync.py --runs-root /data/shared/runs/unified --aim-repo {{aim_dir}}/repo'"
    @echo "[aim] UI forward: ssh -L 43800:127.0.0.1:43800 {{host}} '{{aim_dir}}/.venv/bin/aim up --repo {{aim_dir}}/repo --host 127.0.0.1 --port 43800'"

# Train canonical NPCO v2 solver locally (`python -m nedo.train`)
train-npco *args="":
    {{py}} -m nedo.train {{args}}

# Certify an NPCO v2 checkpoint across Core 13 / Extended 10 / HOI L2-MVP (`nedo eval npco`)
eval-npco *args="":
    {{nedo}} eval npco {{args}}

# Run canonical NPCO v2 inference rollout (`nedo infer`)
infer *args="":
    {{nedo}} infer {{args}}

# Inspect an NPCO v2 checkpoint (`nedo inspect`)
inspect-ckpt ckpt="checkpoints/npco_v2.pt":
    {{nedo}} inspect {{quote(ckpt)}}

# Create an isolated jj workspace sharing the main .venv (zero duplicate 6GB venv)
ws-new name rev="main":
    @mkdir -p "$HOME/.t3/worktrees/nedo"
    @WS="$HOME/.t3/worktrees/nedo/{{name}}"; \
    MAIN_ROOT="$(dirname "$(jj --no-pager git root)")"; \
    jj --no-pager workspace add "$WS" --name "{{name}}" -r "{{rev}}" && \
    ln -sfn "$MAIN_ROOT/.venv" "$WS/.venv" && \
    echo "[jj-ws] ready at $WS (workspace={{name}}, rev={{rev}}, shared .venv)"

# Remove an isolated jj workspace and forget it in jj
ws-rm name:
    @WS="$HOME/.t3/worktrees/nedo/{{name}}"; \
    jj --no-pager workspace remove "{{name}}" 2>/dev/null || (jj --no-pager workspace forget "{{name}}" 2>/dev/null || true; rm -rf "$WS"); \
    echo "[jj-ws] removed workspace {{name}} ($WS)"

# Show colocated jj workspaces, bookmarks, recent log, and T3 git worktrees
vcs-status:
    @if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then \
        echo "=== jj workspaces ==="; jj --no-pager workspace list; \
        echo "=== jj bookmarks ==="; jj --no-pager bookmark list; \
        echo "=== jj log (top 8) ==="; jj --no-pager log -n 8; \
    fi
    @echo "=== git worktrees ==="
    @git worktree list 2>/dev/null || true

# Prune stale git worktrees and show current jj/git state
clean-vcs:
    @git worktree prune 2>/dev/null || true
    just vcs-status

# Legacy Git fallback: create an isolated CLI git worktree sharing the main .venv
worktree-new name base="HEAD":
    @mkdir -p "$HOME/.t3/worktrees/nedo"
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree add -b "exp/{{name}}" "$WT" {{base}} && \
    ln -sfn "$(pwd)/.venv" "$WT/.venv" && \
    echo "[worktree] ready at $WT (branch exp/{{name}}, shared .venv)"

# Legacy Git fallback: remove an isolated CLI git worktree and its exp/ branch
worktree-rm name:
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree remove --force "$WT" 2>/dev/null || rm -rf "$WT"; \
    git worktree prune; \
    git branch -D "exp/{{name}}" 2>/dev/null || true; \
    echo "[worktree] removed $WT and branch exp/{{name}}"

# Alias for clean-vcs (backwards compatible)
clean-git:
    just clean-vcs

# CPU validation with the same parser and network factory as training
[positional-arguments]
preflight *args:
    {{py}} scripts/cluster/preflight.py "$@"

# Submit a research sweep to T3 or preview with --plan
[positional-arguments]
sweep +args:
    {{py}} scripts/cluster/sweep.py "$@"

# Run any manifest-defined GPU batch on leased free slots with dynamic work stealing
[positional-arguments]
batch-run +args:
    {{py}} scripts/cluster/batch_run.py "$@"

sweep-status job:
    {{py}} scripts/cluster/sweep.py stage status {{quote(job)}}

# Stop unstarted work and allow in-flight points to finish
sweep-cancel job:
    {{py}} scripts/cluster/sweep.py stage cancel {{quote(job)}}

# Official Vercel Board CLI wrapper (`vb`) for research tasks, claims, and threads
[positional-arguments]
board *args:
    {{py}} scripts/cluster/board.py "$@"

# Resume pending queued training after a non-training slot release
queue-dispatch:
    {{py}} scripts/cluster/submit.py queue dispatch

# Install or upgrade T3 durable workflows and runtime drivers
install-workflow:
    {{py}} scripts/cluster/install_workflow.py

# Reconnect T3 to a submitted training run without relaunching it
follow-training name:
    {{py}} scripts/cluster/follow.py start {{quote(name)}}

# Compare complete, uncached sweep runs with matching inputs and GPU models
[positional-arguments]
compare-sweeps +jobs:
    {{py}} scripts/cluster/compare_sweeps.py "$@"

# Certify NeDO-HOI L2-MVP Float64 references on a free cluster RTX 4090 (use NEDO_GPU_TARGET=local for local)
[positional-arguments]
hoi-certify *args:
    {{py}} scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py certify "$@"

# Run NeDO-HOI L2-MVP multi-solver Guard Set benchmark on a free cluster RTX 4090
[positional-arguments]
hoi-bench *args:
    {{py}} scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py bench "$@"

# Run NeDO-HOI executable Problem-Set diagnostic probes on a free cluster RTX 4090
[positional-arguments]
hoi-probes *args:
    {{py}} scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py probes "$@"

# Generate procedural NeDO-HOI multi-axis dataset on a free cluster RTX 4090
[positional-arguments]
hoi-dataset *args:
    {{py}} scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py dataset "$@"

# Run full NeDO-HOI certify + bench + probes + dataset pipeline on a free cluster RTX 4090
[positional-arguments]
hoi-all *args:
    {{py}} scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py all "$@"
