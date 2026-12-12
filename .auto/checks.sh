#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
RUFF="${ROOT}/.venv/bin/ruff"
TY="${ROOT}/.venv/bin/ty"
PYTEST="${ROOT}/.venv/bin/pytest"

echo "[checks] 1/5 ruff check"
"$RUFF" check src tests examples scripts/cluster/submit.py scripts/research/log_exp.py .auto/eval_lock.py .auto/repo_lint.py

echo "[checks] 2/5 ty check"
"$TY" check

echo "[checks] 3/5 SHA256 exam locks + repo invariants"
"$PY" .auto/eval_lock.py --verify
"$PY" .auto/repo_lint.py --check-docs

echo "[checks] 4/5 bench_v2 + SA-AMG/Krylov + Fused V2 suites"
"$PYTEST" -q tests/test_bench_v2.py tests/test_sa_amg_krylov.py tests/test_fused_v2.py

echo "[checks] 5/5 pytest core suite"
"$PYTEST" -q tests/test_harness_invariants.py tests/test_cli_and_checkpoints.py tests/test_precond_network.py tests/test_cluster_submit.py tests/test_repo_invariants.py

echo "[checks] ALL PASSED"
