#!/usr/bin/env bash
# Full verification suite (`just check`): static checks, then CPU tests and parallel cluster GPU tests concurrently.
# Set NEDO_GPU_TARGET=local (or run inside GITHUB_ACTIONS) to run GPU tests on the local host instead of the cluster.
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

GPU_TARGET="${NEDO_GPU_TARGET:-cluster}"
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  GPU_TARGET="local"
fi

if [ "$GPU_TARGET" = "local" ]; then
  echo "[checks] 4/5 pytest -m 'cpu and not slow' (GPU hidden, xdist)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$PYTEST" -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"

  echo "[checks] 5/5 pytest -m 'cuda and not slow' (local GPU; auto-skipped without CUDA)"
  "$PYTEST" -q -m "cuda and not slow"
else
  echo "[checks] 4-5/5 running CPU tests + parallel cluster GPU tests concurrently"
  TMP_CPU_LOG="$(mktemp "${TMPDIR:-/tmp}/nedo-checks-cpu.XXXXXX")"
  trap 'rm -f "${TMP_CPU_LOG:-}"' EXIT

  (
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$PYTEST" -n auto --maxprocesses=8 --dist worksteal -q -m "cpu and not slow"
  ) >"$TMP_CPU_LOG" 2>&1 &
  CPU_PID=$!

  GPU_RC=0
  "$PY" scripts/cluster/gpu_run.py pytest -q -m "cuda and not slow" || GPU_RC=$?

  CPU_RC=0
  wait "$CPU_PID" || CPU_RC=$?

  echo "[checks] --- CPU suite output (rc=${CPU_RC}) ---"
  cat "$TMP_CPU_LOG"

  if [ "$CPU_RC" -ne 0 ] || [ "$GPU_RC" -ne 0 ]; then
    echo "[checks] FAILED (cpu_rc=${CPU_RC}, cluster_gpu_rc=${GPU_RC})" >&2
    exit 1
  fi
fi

echo "[checks] ALL PASSED"
