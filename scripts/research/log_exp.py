#!/usr/bin/env python3
"""Append a validated, DuckDB-queryable experiment record to research/EXPERIMENTS.jsonl."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER = REPO_ROOT / "research" / "EXPERIMENTS.jsonl"


def _git_short_sha(ref: str = "HEAD") -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", ref],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Append a structured experiment row to research/EXPERIMENTS.jsonl")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--decision", choices=("KEEP", "DISCARD", "BASELINE", "SCOUT"), required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--sha", default=None, help="Git short SHA (defaults to current HEAD)")
    ap.add_argument("--lane", default="unknown")
    ap.add_argument("--dev-gm", type=float, default=None)
    ap.add_argument("--holdout-gm", type=float, default=None)
    ap.add_argument("--p50-ms", type=float, default=None)
    ap.add_argument("--explosions", type=int, default=None)
    ap.add_argument("--inv-tet-frames", type=int, default=None)
    ap.add_argument("--metrics-json", default=None, help="Optional path to script-generated summary JSON")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    dev_gm = args.dev_gm
    holdout_gm = args.holdout_gm
    p50_ms = args.p50_ms
    explosions = args.explosions
    inv_tet = args.inv_tet_frames

    if args.metrics_json:
        mp = Path(args.metrics_json)
        if mp.exists() and mp.suffix == ".json":
            payload = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                if dev_gm is None and "dev_gm" in payload:
                    dev_gm = float(payload["dev_gm"])
                if holdout_gm is None and "holdout_gm" in payload:
                    holdout_gm = float(payload["holdout_gm"])
                if p50_ms is None and "p50_ms" in payload:
                    p50_ms = float(payload["p50_ms"])
                if explosions is None and "explosions" in payload:
                    explosions = int(payload["explosions"])
                if inv_tet is None and "inv_tet_frames" in payload:
                    inv_tet = int(payload["inv_tet_frames"])

    row = {
        "ts": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "exp_id": args.exp_id,
        "decision": args.decision,
        "sha": args.sha or _git_short_sha(),
        "lane": args.lane,
        "hypothesis": args.hypothesis,
        "dev_gm": dev_gm,
        "holdout_gm": holdout_gm,
        "p50_ms": p50_ms,
        "explosions": explosions,
        "inv_tet_frames": inv_tet,
        "metrics_json": args.metrics_json or "",
        "note": args.note,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[log_exp] appended {args.exp_id} ({args.decision}) -> {LEDGER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
