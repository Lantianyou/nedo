#!/usr/bin/env python3
"""Append a validated, DuckDB-queryable experiment record to research/EXPERIMENTS.jsonl.

Supports ingesting local OR remote NFS (`gpu-130:/data/shared/...` or `/data/shared/...`)
`bench_summary.json` / `eval_v2` JSON outputs so metrics are never hand-transcribed.
"""

import argparse
import json
import math
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER = REPO_ROOT / "research" / "EXPERIMENTS.jsonl"
DEFAULT_SSH_HOST = "gpu-130"

type _FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
type _NonNegativeInt = Annotated[int, Field(ge=0)]

_OPTIONAL_GATE_FIELDS = (
    "stage1_pass",
    "tier0_pass",
    "ipc_zero_pen_pass",
    "non_freeze_pass",
    "n_violations",
    "wall_s",
    "run_id",
    "algorithm_id",
    "config_hash",
    "parent_ckpt_sha256",
    "ckpt_sha256",
)


class BenchReportSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    stage1_pass: bool = False
    tier0_pass: bool = False
    ipc_zero_pen_pass: bool = False
    non_freeze_pass: bool = False
    violations: list[Any] | None = None
    group_gm_rel_energy_gap: dict[str, Any] | None = None


class BenchKSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    reports: dict[str, BenchReportSummary] = Field(default_factory=dict)


class UnifiedBenchSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    git_sha: str | None = None
    wall_s: _NonNegativeFloat | None = None
    ks: list[int] = Field(default_factory=list)
    by_k: dict[str, BenchKSummary] = Field(default_factory=dict)
    dev_gm: _FiniteFloat | None = None
    holdout_gm: _FiniteFloat | None = None
    p50_ms: _NonNegativeFloat | None = None
    explosions: _NonNegativeInt | None = None
    inv_tet_frames: _NonNegativeInt | None = None


class ExperimentRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: str
    exp_id: str
    decision: Literal["KEEP", "DISCARD", "BASELINE", "SCOUT"]
    sha: str
    lane: str = "unknown"
    hypothesis: str
    dev_gm: _FiniteFloat | None = None
    holdout_gm: _FiniteFloat | None = None
    p50_ms: _NonNegativeFloat | None = None
    explosions: _NonNegativeInt | None = None
    inv_tet_frames: _NonNegativeInt | None = None
    metrics_json: str = ""
    note: str = ""
    stage1_pass: bool | None = None
    tier0_pass: bool | None = None
    ipc_zero_pen_pass: bool | None = None
    non_freeze_pass: bool | None = None
    n_violations: _NonNegativeInt | None = None
    wall_s: _NonNegativeFloat | None = None
    run_id: str | None = None
    algorithm_id: str | None = None
    config_hash: str | None = None
    parent_ckpt_sha256: str | None = None
    ckpt_sha256: str | None = None

    def to_ledger_dict(self) -> dict[str, Any]:
        """Serialize preserving core None columns while omitting unset optional gate fields."""
        data = self.model_dump(mode="json")
        for key in _OPTIONAL_GATE_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        return data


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


def _extract_unified_bench_metrics(payload: dict[str, Any] | UnifiedBenchSummary) -> dict[str, Any]:
    """Extract canonical metrics from `bench_v2.unified` `bench_summary.json`."""
    summary = payload if isinstance(payload, UnifiedBenchSummary) else UnifiedBenchSummary.model_validate(payload)
    out: dict[str, Any] = {}
    if summary.git_sha:
        out["sha"] = summary.git_sha[:7]
    if summary.wall_s is not None:
        out["wall_s"] = summary.wall_s

    if summary.ks and summary.by_k:
        primary_k = str(max(summary.ks))
        kb = summary.by_k.get(primary_k)
        if kb is not None and kb.reports:
            rep = kb.reports.get(summary.name) or next(iter(kb.reports.values()))
            out["stage1_pass"] = rep.stage1_pass
            out["tier0_pass"] = rep.tier0_pass
            out["ipc_zero_pen_pass"] = rep.ipc_zero_pen_pass
            out["non_freeze_pass"] = rep.non_freeze_pass
            if rep.violations is not None:
                out["n_violations"] = len(rep.violations)
            if rep.group_gm_rel_energy_gap:
                vals = [
                    float(v)
                    for v in rep.group_gm_rel_energy_gap.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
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
    ap.add_argument("--manifest", default=None, help="Local or remote (/data/...) run_manifest.json path")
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
        if manual_metric_flags or not args.manifest:
            if not (args.decision == "BASELINE" and args.allow_manual_baseline):
                print(
                    "ERROR: --metrics-json (or --manifest without manual metrics) is required "
                    "(never hand-transcribe experiment metrics; pass --allow-manual-baseline only for historical BASELINE anchors).",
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

    sha: str | None = args.sha
    dev_gm: float | None = args.dev_gm
    holdout_gm: float | None = args.holdout_gm
    p50_ms: float | None = args.p50_ms
    explosions: int | None = args.explosions
    inv_tet: int | None = args.inv_tet_frames
    stage1_pass: bool | None = None
    tier0_pass: bool | None = None
    ipc_zero_pen_pass: bool | None = None
    non_freeze_pass: bool | None = None
    n_violations: int | None = None
    wall_s: float | None = None
    run_id: str | None = None
    algorithm_id: str | None = None
    config_hash: str | None = None
    parent_ckpt_sha256: str | None = None
    ckpt_sha256: str | None = None

    if args.manifest:
        m_payload = _load_json_local_or_remote(args.manifest)
        if m_payload is None:
            print(f"ERROR: could not read manifest JSON from {args.manifest}", file=sys.stderr)
            return 1
        if isinstance(m_payload.get("run_id"), str):
            run_id = str(m_payload["run_id"])
        if isinstance(m_payload.get("algorithm_id"), str):
            algorithm_id = str(m_payload["algorithm_id"])
        if isinstance(m_payload.get("config_hash"), str):
            config_hash = str(m_payload["config_hash"])
        if isinstance(m_payload.get("parent_checkpoint_sha256"), str):
            parent_ckpt_sha256 = str(m_payload["parent_checkpoint_sha256"])
        if isinstance(m_payload.get("latest_checkpoint_sha256"), str):
            ckpt_sha256 = str(m_payload["latest_checkpoint_sha256"])
        if sha is None and isinstance(m_payload.get("git_sha"), str) and m_payload["git_sha"] != "unknown":
            sha = str(m_payload["git_sha"])[:7]

    if args.metrics_json:
        payload = _load_json_local_or_remote(args.metrics_json)
        if payload is None:
            print(f"ERROR: could not read JSON from {args.metrics_json}", file=sys.stderr)
            return 1
        summary = UnifiedBenchSummary.model_validate(payload)
        extracted = _extract_unified_bench_metrics(summary)
        if sha is None and "sha" in extracted:
            sha = str(extracted["sha"])
        if dev_gm is None:
            if summary.dev_gm is not None:
                dev_gm = summary.dev_gm
            elif "dev_gm" in extracted:
                dev_gm = float(extracted["dev_gm"])
        if holdout_gm is None and summary.holdout_gm is not None:
            holdout_gm = summary.holdout_gm
        if p50_ms is None and summary.p50_ms is not None:
            p50_ms = summary.p50_ms
        if explosions is None and summary.explosions is not None:
            explosions = summary.explosions
        if inv_tet is None and summary.inv_tet_frames is not None:
            inv_tet = summary.inv_tet_frames
        if "stage1_pass" in extracted:
            stage1_pass = bool(extracted["stage1_pass"])
        if "tier0_pass" in extracted:
            tier0_pass = bool(extracted["tier0_pass"])
        if "ipc_zero_pen_pass" in extracted:
            ipc_zero_pen_pass = bool(extracted["ipc_zero_pen_pass"])
        if "non_freeze_pass" in extracted:
            non_freeze_pass = bool(extracted["non_freeze_pass"])
        if "n_violations" in extracted:
            n_violations = int(extracted["n_violations"])
        if "wall_s" in extracted:
            wall_s = float(extracted["wall_s"])

    row = ExperimentRow(
        ts=datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        exp_id=args.exp_id,
        decision=args.decision,
        sha=sha or _git_short_sha(),
        lane=args.lane,
        hypothesis=args.hypothesis,
        dev_gm=dev_gm,
        holdout_gm=holdout_gm,
        p50_ms=p50_ms,
        explosions=explosions,
        inv_tet_frames=inv_tet,
        metrics_json=args.metrics_json or "",
        note=args.note,
        stage1_pass=stage1_pass,
        tier0_pass=tier0_pass,
        ipc_zero_pen_pass=ipc_zero_pen_pass,
        non_freeze_pass=non_freeze_pass,
        n_violations=n_violations,
        wall_s=wall_s,
        run_id=run_id,
        algorithm_id=algorithm_id,
        config_hash=config_hash,
        parent_ckpt_sha256=parent_ckpt_sha256,
        ckpt_sha256=ckpt_sha256,
    )
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row.to_ledger_dict(), ensure_ascii=False) + "\n")
    print(f"[log_exp] appended {args.exp_id} ({args.decision}) -> {LEDGER}")
    if args.decision == "KEEP":
        print(
            "[log_exp] KEEP recorded — verify sync with main ('just verify-diff') and promote to "
            'Lantianyou/nedo main via PR (T3 pull_request_create base="main" or '
            "'gh pr create --repo Lantianyou/nedo --base main')."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
