# NeDO Unified Command Center (humans + Gemini 4 Neon Swarms)
set shell := ["bash", "-euo", "pipefail", "-c"]

py := ".venv/bin/python"
ruff := ".venv/bin/ruff"
ty := ".venv/bin/ty"
pytest := ".venv/bin/pytest"

# List available recipes
default:
    @just --list

# Fast local pre-flight check (lint + typecheck + eval-v2 exam lock + CPU tests)
check-fast:
    {{ruff}} check src tests examples
    {{ty}} check
    {{py}} .auto/eval_lock.py --verify
    {{pytest}} -q tests/test_cluster_submit.py

# Full verification suite (.auto/checks.sh: lint, ty, SHA256 exam lock, FD & canary suites)
check:
    bash .auto/checks.sh

# Live 3-node GPU status + active NFS lane leases
status:
    {{py}} scripts/cluster/submit.py status

# Push git ref to immutable NFS checkout (/data/shared/checkouts/<sha>)
sync ref="HEAD":
    {{py}} scripts/cluster/submit.py sync --ref {{ref}}

# Launch 4-GPU DDP training on an atomically locked lane (default: auto)
train name lane="auto" *args="":
    {{py}} scripts/cluster/submit.py train --name {{name}} --lane {{lane}} -- {{args}}

# Cleanly kill remote DDP process group by lane and release NFS lock
kill-lane lane:
    {{py}} scripts/cluster/submit.py kill --lane {{lane}}

# Cleanly kill remote DDP process group by run name and release NFS lock
kill-run name:
    {{py}} scripts/cluster/submit.py kill --name {{name}}

# Run unified parallel cluster benchmark across the 6-GPU eval pool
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

# Append a structured experiment row via script (never hand-edit JSONL)
log-exp *args:
    {{py}} scripts/research/log_exp.py {{args}}

# Create an isolated git worktree sharing the main .venv (zero duplicate 6GB venv)
worktree-new name base="HEAD":
    @mkdir -p "$HOME/.t3/worktrees/nedo"
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree add -b "exp/{{name}}" "$WT" {{base}} && \
    ln -sfn "$(pwd)/.venv" "$WT/.venv" && \
    echo "[worktree] ready at $WT (branch exp/{{name}}, shared .venv)"

# Remove an isolated worktree and its exp/ branch
worktree-rm name:
    @WT="$HOME/.t3/worktrees/nedo/{{name}}"; \
    git worktree remove --force "$WT" 2>/dev/null || rm -rf "$WT"; \
    git worktree prune; \
    git branch -D "exp/{{name}}" 2>/dev/null || true; \
    echo "[worktree] removed $WT and branch exp/{{name}}"

# Prune stale git worktrees and list current branches
clean-git:
    git worktree prune
    git branch -a
    git worktree list
