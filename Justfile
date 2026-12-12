# NeDO Unified Command Center (T3 Code + Gemini 4 Neon)
set shell := ["bash", "-euo", "pipefail", "-c"]

export PYTHONPATH := justfile_directory() + "/src"
py := ".venv/bin/python"
ruff := ".venv/bin/ruff"
ty := ".venv/bin/ty"
pytest := ".venv/bin/pytest"

# List available recipes
default:
    @just --list

# Install repo git hooks (guards git commits / T3 worktrees; jj users enforce exam lock via `just verify-diff`)
install-hooks:
    chmod +x scripts/hooks/pre-commit
    git config core.hooksPath scripts/hooks
    @echo "[hooks] installed core.hooksPath=scripts/hooks (note: jj skips git pre-commit hooks; run 'just verify-diff' before bookmarking/syncing)"

# Fast local pre-flight check (lint + typecheck + eval-v2 exam lock + CPU tests)
check-fast:
    {{ruff}} check src tests examples scripts/cluster/*.py scripts/research/log_exp.py
    {{ty}} check
    {{py}} .auto/eval_lock.py --verify
    {{pytest}} -q tests/test_cluster_submit.py tests/test_research_queue.py tests/test_autobench.py tests/test_training_health.py tests/test_sa_amg_krylov.py

# Full verification suite (.auto/checks.sh: lint, ty, SHA256 exam lock, FD & canary suites)
check:
    bash .auto/checks.sh

# Pre-merge audit: confirm zero diff in locked exam paths vs base (jj or git) + run check-fast
verify-diff base="nedo/unified":
    @if command -v jj >/dev/null 2>&1 && jj --no-pager root >/dev/null 2>&1; then \
        TOUCHED="$(jj --no-pager diff --from "fork_point({{base}} | @)" --to "@" --name-only src/nedo/eval src/nedo/bench_v2 .auto/eval_v2_lock.sha256)"; \
    else \
        TOUCHED="$( { git diff --name-only {{quote(base)}}...HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256 && git diff --name-only HEAD -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256; } | sort -u )"; \
    fi; \
    if [ -n "$TOUCHED" ]; then \
        echo "[verify-diff] FAIL: locked evaluation files modified vs {{base}}:" >&2; \
        echo "$TOUCHED" >&2; \
        exit 1; \
    fi; \
    echo "[verify-diff] PASS: zero edits to locked exam paths vs {{base}}"
    just check-fast

# Live 3-node GPU status + active NFS lane leases
status:
    {{py}} scripts/cluster/submit.py status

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
[positional-arguments]
log-exp *args:
    {{py}} scripts/research/log_exp.py "$@"

# Create an isolated jj workspace sharing the main .venv (zero duplicate 6GB venv)
ws-new name rev="nedo/unified":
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

sweep-status job:
    {{py}} scripts/cluster/sweep.py stage status {{quote(job)}}

# Stop unstarted work and allow in-flight points to finish
sweep-cancel job:
    {{py}} scripts/cluster/sweep.py stage cancel {{quote(job)}}

# Cross-worktree research ownership, dependencies and evidence
[positional-arguments]
board +args:
    {{py}} scripts/cluster/board.py "$@"

queue-dispatch:
    {{py}} scripts/cluster/submit.py queue dispatch

install-workflow:
    {{py}} scripts/cluster/install_workflow.py

# Reconnect T3 to a submitted training run without relaunching it
follow-training name:
    {{py}} scripts/cluster/follow.py start {{quote(name)}}

# Compare complete, uncached runs with matching inputs and GPU models
[positional-arguments]
compare-sweeps +jobs:
    {{py}} scripts/cluster/compare_sweeps.py "$@"
