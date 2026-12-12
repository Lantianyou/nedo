#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
RUFF="${ROOT}/.venv/bin/ruff"
TY="${ROOT}/.venv/bin/ty"
PYTEST="${ROOT}/.venv/bin/pytest"

echo "[checks] 1/6 ruff check"
"$RUFF" check src tests examples scripts/cluster/submit.py scripts/research/log_exp.py .auto/eval_lock.py .auto/repo_lint.py

echo "[checks] 2/6 ty check"
"$TY" check

echo "[checks] 3/6 eval-v2.2 & bench_v2 read-only SHA256 exam locks + repo invariants"
"$PY" .auto/eval_lock.py --verify
"$PY" .auto/repo_lint.py --check-docs

echo "[checks] 4/6 single-assembly-path + 4-family & contact FD checks"
"$PYTEST" -q tests/test_eval_v2_integrity.py

echo "[checks] 5/6 eval-v2.2 Dual-Oracle + 4/4 Canary refutation suite"
"$PYTEST" -q tests/test_eval_v2_canaries.py

echo "[checks] 6/6 pytest core suite"
"$PYTEST" -q tests/test_harness_invariants.py tests/test_cli_and_checkpoints.py tests/test_phase0_infrastructure.py tests/test_precond_network.py tests/test_fused_multigrid.py tests/test_cluster_submit.py tests/test_repo_invariants.py

echo "[checks] ALL PASSED"
