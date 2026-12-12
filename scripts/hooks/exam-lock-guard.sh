#!/usr/bin/env bash
# Exam-lock guard (prek `pre-commit` hook, see .pre-commit-config.yaml).
# Blocks staged edits to the locked evaluation harness during research loops:
#   src/nedo/eval/, src/nedo/bench_v2/, .auto/eval_v2_lock.sha256 (any change)
#   .auto/bench_v2_lock.sha256 (modify/delete; first-time creation is allowed)
# For an intentional, human-approved exam upgrade (dedicated commit):
#   NEDO_ALLOW_EXAM_EDIT=1 git commit ...
# CI enforces the same rule on PRs via the `exam-lock` job (label `exam-edit-approved`).
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if [ "${NEDO_ALLOW_EXAM_EDIT:-0}" = "1" ]; then
  exit 0
fi

BLOCKED="$( {
  git diff --cached --name-only -- src/nedo/eval/ src/nedo/bench_v2/ .auto/eval_v2_lock.sha256
  git diff --cached --diff-filter=MD --name-only -- .auto/bench_v2_lock.sha256
} | sort -u || true )"

if [ -n "$BLOCKED" ]; then
  echo "[exam-lock] BLOCKED: locked evaluation/benchmark files staged during research loop:" >&2
  echo "$BLOCKED" | sed 's/^/  - /' >&2
  echo "[exam-lock] If this is an intentional human-approved exam upgrade, re-run with NEDO_ALLOW_EXAM_EDIT=1." >&2
  exit 1
fi
