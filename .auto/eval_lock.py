#!/usr/bin/env python3
"""Read-only SHA256 exam lock for eval-v2.

During autoresearch loops, `.auto/checks.sh` runs `--verify` to guarantee the
agent cannot modify eval scripts, scene definitions, thresholds, or renderers.
Fixing an exam bug requires stopping the loop, editing the exam in a dedicated
commit, bumping EVAL_VERSION, and regenerating the lock with `--update`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = REPO_ROOT / ".auto" / "eval_v2_lock.sha256"

LOCKED_FILES: tuple[str, ...] = (
    "src/nedo/eval/eval_v2.py",
    "src/nedo/eval/ref_cache.py",
    "src/nedo/eval/holdout_coupled.py",
    "src/nedo/eval/canaries.py",
    "src/nedo/eval/fd_checks.py",
    "src/nedo/eval/phase0_gate.py",
    "src/nedo/eval/coupled_benchmarks.py",
    "src/nedo/eval/suite.py",
    "src/nedo/eval/cloth_suite.py",
    "src/nedo/eval/tet_benchmarks.py",
    "src/nedo/eval/abd_benchmarks.py",
    "src/nedo/eval/rod_benchmarks.py",
    "src/nedo/eval/vis_v2.py",
    "src/nedo/eval/vlm_veto.py",
    "src/nedo/eval/report_v2.py",
)


def compute_manifest() -> dict[str, str]:
    manifest: dict[str, str] = {}
    for rel in LOCKED_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Locked eval file missing: {rel}")
        manifest[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Verify or update eval-v2 read-only SHA256 lock.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--update", action="store_true")
    args = p.parse_args()

    current = compute_manifest()
    if args.update:
        LOCK_FILE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[eval_lock] Updated {LOCK_FILE} ({len(current)} files locked)")
        return

    if not LOCK_FILE.exists():
        raise SystemExit(f"[eval_lock] FAIL: lock file missing at {LOCK_FILE}")
    expected = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    diffs: list[str] = []
    for rel, sha in expected.items():
        cur = current.get(rel)
        if cur != sha:
            diffs.append(f"  MODIFIED: {rel} (expected {sha[:12]}, got {str(cur)[:12]})")
    for rel in current:
        if rel not in expected:
            diffs.append(f"  UNLOCKED NEW FILE: {rel}")
    if diffs:
        print("[eval_lock] FAIL: eval-v2 read-only exam files modified during loop!")
        print("\n".join(diffs))
        raise SystemExit(1)
    print(f"[eval_lock] PASS: {len(expected)}/{len(expected)} locked eval-v2 files match SHA256")


if __name__ == "__main__":
    main()
