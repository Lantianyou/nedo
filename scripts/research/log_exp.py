#!/usr/bin/env python3
"""Append a validated, DuckDB-queryable experiment record to research/EXPERIMENTS.jsonl.

Supports ingesting local OR remote NFS (`gpu-130:/data/shared/...` or `/data/shared/...`)
`bench_summary.json` / `eval_v2` JSON outputs so metrics are never hand-transcribed.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER = REPO_ROOT / "research" / "EXPERIMENTS.jsonl"
DEFAULT_SSH_HOST = "gpu-130"


def _git_short_sha(ref: str = "HEAD") -> str:
    if (REPO_ROOT / ".jj").exists():
        try:
            target = ref
            if ref == "HEAD":
                empty = subprocess.check_output(
                    ["jj", "--no-pager", "-R", str(REPO_ROOT), "log", "--no-graph", "-r", "@", "-T", "empty"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                desc = subprocess.check_output(
                    [
                        "jj",
                        "--no-pager",
                        "-R",
                        str(REPO_ROOT),
                        "log",
                        "--no-graph",
                        "-r",
                        "@",
                        "-T",
                        "description.first_line()",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                target = "@-" if (empty == "true" and not desc) else "@"
            sha = subprocess.check_output(
                [
                    "jj",
                    "--no-pager",
                    "-R",
                    str(REPO_ROOT),
                    "log",
                    "--no-graph",
                    "-r",
                    target,
                    "-T",
                    "commit_id.short(7)",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if sha:
                return sha
        except Exception:
            pass
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", ref],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _load_json_local_or_remote(spec: str) -> dict[str, object] | None:
    p = Path(spec)
    if p.exists() and p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    host = DEFAULT_SSH_HOST
    remote_path = spec
    if ":" in spec and not spec.startswith("/"):
        host, remote_path = spec.split(":", 1)
    if remote_path.startswith("/data/"):
        proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", host, f"cat {shlex.quote(remote_path)}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            return data if isinstance(data, dict) else None
    return None


def _extract_unified_bench_metrics(payload: dict[str, object]) -> dict[str, object]:
    """Extract canonical metrics from `bench_v2.unified` `bench_summary.json`."""
    out: dict[str, object] = {}
    if "git_sha" in payload and isinstance(payload["git_sha"], str):
        out["sha"] = payload["git_sha"][:7]
    if "wall_s" in payload and payload["wall_s"] is not None:
        out["wall_s"] = float(payload["wall_s"])  # type: ignore[arg-type]

    ks = payload.get("ks")
    by_k = payload.get("by_k")
    if isinstance(ks, list) and ks and isinstance(by_k, dict):
        primary_k = str(max(int(k) for k in ks))
        kb = by_k.get(primary_k)
        if isinstance(kb, dict):
            reports = kb.get("reports")
            sname = str(payload.get("name", ""))
            rep = None
            if isinstance(reports, dict) and reports:
                rep = reports.get(sname) or next(iter(reports.values()))
            if isinstance(rep, dict):
                out["stage1_pass"] = bool(rep.get("stage1_pass", False))
                out["tier0_pass"] = bool(rep.get("tier0_pass", False))
                out["ipc_zero_pen_pass"] = bool(rep.get("ipc_zero_pen_pass", False))
                out["non_freeze_pass"] = bool(rep.get("non_freeze_pass", False))
                violations = rep.get("violations")
                if isinstance(violations, list):
                    out["n_violations"] = len(violations)
                group_gm = rep.get("group_gm_rel_energy_gap")
                if isinstance(group_gm, dict) and group_gm:
                    vals = [float(v) for v in group_gm.values() if isinstance(v, (int, float))]
                    if vals:
                        out["dev_gm"] = round(sum(vals) / len(vals), 6)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Append a structured experiment row to research/EXPERIMENTS.jsonl")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--decision", choices=("KEEP", "DISCARD", "BASELINE", "SCOUT"), required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--sha", default=None, help="Git short SHA (defaults to JSON git_sha or HEAD)")
    ap.add_argument("--lane", default="unknown")
    ap.add_argument("--dev-gm", type=float, default=None)
    ap.add_argument("--holdout-gm", type=float, default=None)
    ap.add_argument("--p50-ms", type=float, default=None)
    ap.add_argument("--explosions", type=int, default=None)
    ap.add_argument("--inv-tet-frames", type=int, default=None)
    ap.add_argument("--metrics-json", default=None, help="Local or remote (/data/...) summary JSON path")
    ap.add_argument(
        "--allow-manual-baseline",
        action="store_true",
        help="Allow manual metrics ONLY when --decision BASELINE records a historical anchor without JSON.",
    )
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    manual_metric_flags = [
        flag
        for flag, val in (
            ("--dev-gm", args.dev_gm),
            ("--holdout-gm", args.holdout_gm),
            ("--p50-ms", args.p50_ms),
            ("--explosions", args.explosions),
            ("--inv-tet-frames", args.inv_tet_frames),
        )
        if val is not None
    ]
    if not args.metrics_json:
        if not (args.decision == "BASELINE" and args.allow_manual_baseline):
            print(
                "ERROR: --metrics-json is required (never hand-transcribe experiment metrics; "
                "pass --allow-manual-baseline only for historical BASELINE anchors).",
                file=sys.stderr,
            )
            return 2
    elif manual_metric_flags:
        print(
            f"ERROR: manual numeric override(s) {', '.join(manual_metric_flags)} cannot be combined "
            "with --metrics-json (metrics must come verbatim from script-generated JSON).",
            file=sys.stderr,
        )
        return 2

    sha = args.sha
    dev_gm = args.dev_gm
    holdout_gm = args.holdout_gm
    p50_ms = args.p50_ms
    explosions = args.explosions
    inv_tet = args.inv_tet_frames
    extra_fields: dict[str, object] = {}

    if args.metrics_json:
        payload = _load_json_local_or_remote(args.metrics_json)
        if payload is None:
            print(f"ERROR: could not read JSON from {args.metrics_json}", file=sys.stderr)
            return 1
        extracted = _extract_unified_bench_metrics(payload)
        if sha is None and "sha" in extracted:
            sha = str(extracted["sha"])
        if dev_gm is None:
            if "dev_gm" in payload and payload["dev_gm"] is not None:
                dev_gm = float(payload["dev_gm"])  # type: ignore[arg-type]
            elif "dev_gm" in extracted:
                dev_gm = float(extracted["dev_gm"])  # type: ignore[arg-type]
        if holdout_gm is None and "holdout_gm" in payload and payload["holdout_gm"] is not None:
            holdout_gm = float(payload["holdout_gm"])  # type: ignore[arg-type]
        if p50_ms is None and "p50_ms" in payload and payload["p50_ms"] is not None:
            p50_ms = float(payload["p50_ms"])  # type: ignore[arg-type]
        if explosions is None and "explosions" in payload and payload["explosions"] is not None:
            explosions = int(payload["explosions"])  # type: ignore[arg-type]
        if inv_tet is None and "inv_tet_frames" in payload and payload["inv_tet_frames"] is not None:
            inv_tet = int(payload["inv_tet_frames"])  # type: ignore[arg-type]
        for k in ("stage1_pass", "tier0_pass", "ipc_zero_pen_pass", "non_freeze_pass", "n_violations", "wall_s"):
            if k in extracted:
                extra_fields[k] = extracted[k]

    row: dict[str, object] = {
        "ts": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "exp_id": args.exp_id,
        "decision": args.decision,
        "sha": sha or _git_short_sha(),
        "lane": args.lane,
        "hypothesis": args.hypothesis,
        "dev_gm": dev_gm,
        "holdout_gm": holdout_gm,
        "p50_ms": p50_ms,
        "explosions": explosions,
        "inv_tet_frames": inv_tet,
        "metrics_json": args.metrics_json or "",
        "note": args.note,
        **extra_fields,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[log_exp] appended {args.exp_id} ({args.decision}) -> {LEDGER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
