#!/usr/bin/env bash
# Full verification suite (`just check`): the CI `cpu` job checks plus GPU tests when a GPU is visible.
# Test selection is by marker (see tests/conftest.py): `cuda` tests need a GPU, everything else is `cpu`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
RUFF="${ROOT}/.venv/bin/ruff"
TY="${ROOT}/.venv/bin/ty"
PYTEST="${ROOT}/.venv/bin/pytest"

echo "[checks] 1/5 ruff check"
"$RUFF" check .

echo "[checks] 2/5 ty check"
"$TY" check

echo "[checks] 3/5 SHA256 exam locks + repo invariants"
"$PY" .auto/eval_lock.py --verify
"$PY" .auto/repo_lint.py --check-docs

echo "[checks] 4/5 pytest -m 'cpu and not slow' (GPU hidden, xdist)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PYTEST" -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"

echo "[checks] 5/5 pytest -m 'cuda and not slow' (auto-skipped without a CUDA GPU)"
"$PYTEST" -q -m "cuda and not slow"

echo "[checks] ALL PASSED"
