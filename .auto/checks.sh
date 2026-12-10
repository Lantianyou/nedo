#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
RUFF="${ROOT}/.venv/bin/ruff"
TY="${ROOT}/.venv/bin/ty"
PYTEST="${ROOT}/.venv/bin/pytest"

echo "[checks] 1/6 ruff check"
"$RUFF" check src tests examples

echo "[checks] 2/6 ty check"
"$TY" check

echo "[checks] 3/6 eval-v2.1 read-only SHA256 exam lock"
"$PY" .auto/eval_lock.py --verify

echo "[checks] 4/6 single-assembly-path + 4-family & contact FD checks"
"$PYTEST" -q tests/test_eval_v2_integrity.py

echo "[checks] 5/6 eval-v2.1 4/4 Canary refutation & ref-certifier suite"
"$PYTEST" -q tests/test_eval_v2_canaries.py

echo "[checks] 6/6 pytest core suite"
"$PYTEST" -q tests/test_cli_and_checkpoints.py tests/test_phase0_infrastructure.py tests/test_precond_network.py tests/test_fused_multigrid.py

echo "[checks] ALL PASSED"
