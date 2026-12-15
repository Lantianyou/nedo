# NeDO Research Command Center (Official NeDO Alignment + 23-GPU Cluster)
set shell := ["bash", "-euo", "pipefail", "-c"]

export PYTHONPATH := justfile_directory()
py := ".venv/bin/python"
ruff := ".venv/bin/ruff"
ty := ".venv/bin/ty"
pytest := ".venv/bin/pytest"
prek := ".venv/bin/prek"

# List available recipes
default:
    @just --list

# Install prek git hooks from .pre-commit-config.yaml (pre-commit: ruff, repo lint; pre-push: + ty, CPU tests)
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
    {{py}} .auto/repo_lint.py --check-docs
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {{pytest}} -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"

# Ultra-fast incremental pre-flight: lint + ty + repo invariants + parallel cluster GPU/CPU tests on touched test files
check-changed base="main":
    {{ruff}} check .
    {{ty}} check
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

# Full verification suite (.auto/checks.sh: lint, ty, repo invariants, then CPU + parallel cluster GPU tests concurrently)
check:
    bash .auto/checks.sh

# Check that HEAD is not behind main/origin/main (fetches origin/main best-effort) and surface PR promotion reminder
check-main-sync base="main":
    {{py}} .auto/repo_lint.py --check-main-sync --fetch --base {{base}}

# Pre-merge audit: confirm HEAD includes base/main, no wip/* branches + check-fast
verify-diff base="main":
    {{py}} .auto/repo_lint.py --check-main-sync --base {{base}}
    @WIP_BRANCHES="$(git branch --list 'wip/*' 2>/dev/null || true)"; \
    if [ -n "$WIP_BRANCHES" ]; then \
        echo "[verify-diff] FAIL: stale wip/* branches present (delete or settle first):" >&2; \
        echo "$WIP_BRANCHES" >&2; \
        exit 1; \
    fi; \
    echo "[verify-diff] PASS: main ancestry verified and zero wip/* branches"
    just check-fast

# Live 3-node GPU status + active NFS lane leases
status *args="":
    {{py}} scripts/cluster/submit.py status {{args}}

# Push jj revset or git ref to immutable NFS checkout (/data/shared/checkouts/<sha>)
sync ref="HEAD":
    {{py}} scripts/cluster/submit.py sync --ref {{ref}}

# Run any manifest-defined GPU batch on leased free slots with dynamic work stealing
[positional-arguments]
batch-run +args:
    {{py}} scripts/cluster/batch_run.py "$@"

# List pending queued jobs on NFS
queue-list:
    {{py}} scripts/cluster/submit.py queue list

# Clear pending queued jobs on NFS
queue-clear:
    {{py}} scripts/cluster/submit.py queue clear

# Cleanly kill remote process group by lane and release NFS lock
kill-lane lane:
    {{py}} scripts/cluster/submit.py kill --lane {{lane}}

# Cleanly kill remote process group by run name and release NFS lock
kill-run name:
    {{py}} scripts/cluster/submit.py kill --name {{name}}

# Official Vercel Board CLI wrapper (`vb`) for research tasks, claims, and threads
[positional-arguments]
board *args:
    {{py}} scripts/cluster/board.py "$@"

# Query research/EXPERIMENTS.jsonl via DuckDB SQL
query sql:
    duckdb -c "{{sql}}"

# Print Keep/Discard experiment leaderboard from research/EXPERIMENTS.jsonl
leaderboard:
    duckdb -c "SELECT ts, exp_id, decision, sha, lane, dev_gm, holdout_gm, p50_ms, note FROM read_json_auto('research/EXPERIMENTS.jsonl') ORDER BY ts DESC LIMIT 20;"

# Append a structured experiment row via script (supports local or /data/... summary JSON)
log-exp *args:
    {{py}} scripts/research/log_exp.py {{args}}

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
