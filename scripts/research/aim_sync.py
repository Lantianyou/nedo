#!/usr/bin/env python3
"""Zero-invasion sidecar sync from NeDO NFS run directories into a local Aim repository.

Reads the structured artifacts already emitted by ``generalist.py`` and ``bench_v2``:
  - ``config.yaml`` (or ``config.json``) -> Aim run hyperparameters
  - ``run_manifest.json`` -> lineage metadata (run_id, algorithm_id, git_sha, config_hash)
  - ``train.jsonl`` -> per-step lr, skipped, seconds, and per-family loss/rho_K/monotone_rate/DAT metrics
  - ``grad_conflict.jsonl`` -> per-family grad norms & pairwise layer-group cosine similarities
  - ``bench_*/bench_summary.json`` -> Stage-1/Stage-2 gate flags, violation counts, and 4-group GMs

Because Aim uses RocksDB (``aimrocks``), NEVER point multiple nodes at a shared NFS ``.aim`` repo.
Instead, run this incremental sync script from a single host (e.g. ``gpu-130``) against a local SSD
Aim repository while reading immutable run artifacts from ``/data/shared/runs/unified``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Protocol, TypeGuard

import yaml


class AimRunWriter(Protocol):
    """Minimal writer interface decoupled from ``aim.Run`` for dry-runs and CPU unit tests."""

    @property
    def run_hash(self) -> str: ...

    def set_metadata(self, *, name: str, params: dict[str, Any], tags: list[str]) -> None: ...

    def track(
        self,
        value: float | int,
        *,
        name: str,
        step: int,
        context: dict[str, str] | None = None,
    ) -> None: ...

    def close(self) -> None: ...


class _DryRunWriter:
    def __init__(self, run_name: str, run_hash: str | None = None) -> None:
        self._hash = run_hash or hashlib.sha1(run_name.encode("utf-8")).hexdigest()[:16]
        self.name = run_name
        self.params: dict[str, Any] = {}
        self.tags: list[str] = []
        self.tracked_count = 0

    @property
    def run_hash(self) -> str:
        return self._hash

    def set_metadata(self, *, name: str, params: dict[str, Any], tags: list[str]) -> None:
        self.name = name
        self.params = params
        self.tags = list(tags)

    def track(
        self,
        value: float | int,
        *,
        name: str,
        step: int,
        context: dict[str, str] | None = None,
    ) -> None:
        del value, name, step, context
        self.tracked_count += 1

    def close(self) -> None:
        return None


class _AimSdkWriter:
    """Lazy wrapper around ``aim.Run`` so this module stays importable without ``aim`` installed."""

    def __init__(self, repo: Path, run_hash: str | None = None) -> None:
        try:
            aim = importlib.import_module("aim")
        except ImportError as exc:
            raise RuntimeError(
                "The 'aim' package is not installed in this Python environment.\n"
                "Recommended sidecar install on x86_64 gpu-130 (local SSD repo, avoiding NFS RocksDB locks):\n"
                "  just aim-setup-remote\n"
                "Or run with --dry-run to validate run ingestion locally."
            ) from exc
        kwargs: dict[str, Any] = {"repo": str(repo), "system_tracking_interval": None}
        if run_hash:
            kwargs["run_hash"] = run_hash
        self._run = aim.Run(**kwargs)

    @property
    def run_hash(self) -> str:
        return str(self._run.hash)

    def set_metadata(self, *, name: str, params: dict[str, Any], tags: list[str]) -> None:
        self._run.name = name
        for k, v in params.items():
            self._run[k] = v
        existing = set(self._run.tags)
        for tag in tags:
            if tag and tag not in existing:
                self._run.add_tag(tag)

    def track(
        self,
        value: float | int,
        *,
        name: str,
        step: int,
        context: dict[str, str] | None = None,
    ) -> None:
        self._run.track(value, name=name, step=step, context=context or {})

    def close(self) -> None:
        self._run.close()


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _load_run_metadata(run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    params: dict[str, Any] = {}
    tags: list[str] = []

    cfg_yaml = run_dir / "config.yaml"
    cfg_json = run_dir / "config.json"
    if cfg_yaml.is_file():
        loaded = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            params["hparams"] = loaded
    elif cfg_json.is_file():
        loaded = json.loads(cfg_json.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            params["hparams"] = loaded.get("args", loaded)
            if isinstance(loaded.get("network_config"), dict):
                params["network_config"] = loaded["network_config"]

    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest, dict):
            params["lineage"] = {
                k: manifest.get(k)
                for k in (
                    "run_id",
                    "run_name",
                    "algorithm_id",
                    "git_sha",
                    "config_hash",
                    "status",
                    "n_params",
                    "parent_checkpoint_sha256",
                    "latest_checkpoint_sha256",
                )
                if manifest.get(k) is not None
            }
            for tag_key in ("algorithm_id", "status"):
                val = manifest.get(tag_key)
                if isinstance(val, str) and val:
                    tags.append(val)
            fams = manifest.get("families")
            if isinstance(fams, list) and fams:
                tags.append("fam:" + "+".join(str(f) for f in fams))
    return params, tags


def _iter_jsonl_from_line(path: Path, start_line: int) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], start_line
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    for raw in lines[start_line:]:
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            # Stop before a potentially half-flushed trailing line.
            return records, start_line + len(records)
        if isinstance(obj, dict):
            records.append(obj)
    return records, len(lines)


def _ingest_train_record(writer: AimRunWriter, rec: dict[str, Any]) -> int:
    step_raw = rec.get("step")
    if not isinstance(step_raw, int) or isinstance(step_raw, bool):
        return 0
    step = step_raw
    count = 0
    for key in ("lr", "seconds", "skipped"):
        val = rec.get(key)
        if _is_finite_number(val):
            writer.track(float(val), name=f"train/{key}", step=step)
            count += 1
    families = rec.get("families")
    if isinstance(families, dict):
        for fam, stats in families.items():
            if not isinstance(stats, dict):
                continue
            ctx = {"family": str(fam)}
            for metric_name, val in stats.items():
                if _is_finite_number(val):
                    writer.track(float(val), name=f"family/{metric_name}", step=step, context=ctx)
                    count += 1
    return count


def _ingest_conflict_record(writer: AimRunWriter, rec: dict[str, Any]) -> int:
    step_raw = rec.get("step")
    if not isinstance(step_raw, int) or isinstance(step_raw, bool):
        return 0
    step = step_raw
    count = 0
    grad_norms = rec.get("grad_norms")
    if isinstance(grad_norms, dict):
        for fam, val in grad_norms.items():
            if _is_finite_number(val):
                writer.track(float(val), name="conflict/grad_norm", step=step, context={"family": str(fam)})
                count += 1
    cosine = rec.get("cosine")
    if isinstance(cosine, dict):
        for group, pairs in cosine.items():
            if not isinstance(pairs, dict):
                continue
            for pair_name, val in pairs.items():
                if _is_finite_number(val):
                    writer.track(
                        float(val),
                        name="conflict/cosine",
                        step=step,
                        context={"group": str(group), "pair": str(pair_name)},
                    )
                    count += 1
    return count


def _parse_bench_step(bench_dir_name: str) -> int:
    digits = "".join(ch for ch in bench_dir_name.rsplit("_", 1)[-1] if ch.isdigit())
    return int(digits) if digits else 0


def _ingest_bench_summary(writer: AimRunWriter, summary_path: Path) -> int:
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(payload, dict):
        return 0
    step = _parse_bench_step(summary_path.parent.name)
    by_k = payload.get("by_k")
    if not isinstance(by_k, dict):
        return 0
    count = 0
    run_name = str(payload.get("name", ""))
    for k_str, kb in by_k.items():
        if not isinstance(kb, dict):
            continue
        reports = kb.get("reports")
        if not isinstance(reports, dict) or not reports:
            continue
        rep = reports.get(run_name) or next(iter(reports.values()))
        if not isinstance(rep, dict):
            continue
        ctx = {"K": str(k_str)}
        for flag in ("stage1_pass", "tier0_pass", "ipc_zero_pen_pass", "non_freeze_pass"):
            if isinstance(rep.get(flag), bool):
                writer.track(1 if rep[flag] else 0, name=f"bench/{flag}", step=step, context=ctx)
                count += 1
        violations = rep.get("violations")
        if isinstance(violations, list):
            writer.track(len(violations), name="bench/n_violations", step=step, context=ctx)
            count += 1
        group_gm = rep.get("group_gm_rel_energy_gap")
        if isinstance(group_gm, dict):
            for grp, val in group_gm.items():
                if _is_finite_number(val):
                    writer.track(
                        float(val),
                        name=f"bench/gm_{grp}",
                        step=step,
                        context=ctx,
                    )
                    count += 1
    return count


def _load_sync_state(state_path: Path) -> dict[str, dict[str, Any]]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _save_sync_state(state_path: Path, state: dict[str, dict[str, Any]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def discover_run_dirs(runs_root: Path) -> list[Path]:
    """Return sorted run directories containing ``train.jsonl`` or ``run_manifest.json``."""
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "train.jsonl").is_file() or (child / "run_manifest.json").is_file():
            found.append(child)
    return found


def sync_runs(
    runs_root: Path,
    aim_repo: Path,
    *,
    dry_run: bool = False,
    run_filter: str | None = None,
    writer_factory: Any | None = None,
) -> dict[str, int]:
    """Incrementally sync all discovered runs under ``runs_root`` into ``aim_repo``."""
    state_path = aim_repo / "nedo_sync_state.json"
    state = _load_sync_state(state_path)

    run_dirs = discover_run_dirs(runs_root)
    if run_filter:
        run_dirs = [d for d in run_dirs if run_filter in d.name]

    runs_updated = 0
    metrics_tracked = 0

    for run_dir in run_dirs:
        key = run_dir.name
        entry = dict(state.get(key, {}))
        prev_hash: str | None = entry.get("aim_run_hash")
        train_cursor = int(entry.get("train_lines", 0))
        conflict_cursor = int(entry.get("conflict_lines", 0))
        synced_benches: set[str] = set(entry.get("bench_files", []))

        train_recs, new_train_cursor = _iter_jsonl_from_line(run_dir / "train.jsonl", train_cursor)
        conflict_recs, new_conflict_cursor = _iter_jsonl_from_line(run_dir / "grad_conflict.jsonl", conflict_cursor)
        bench_files = sorted(run_dir.glob("bench_*/bench_summary.json"))
        new_benches = [bf for bf in bench_files if bf.relative_to(run_dir).as_posix() not in synced_benches]

        if prev_hash is not None and not train_recs and not conflict_recs and not new_benches:
            continue

        writer: AimRunWriter
        if writer_factory is not None:
            writer = writer_factory(key, prev_hash)
        elif dry_run:
            writer = _DryRunWriter(key, prev_hash)
        else:
            writer = _AimSdkWriter(aim_repo, prev_hash)

        try:
            params, tags = _load_run_metadata(run_dir)
            writer.set_metadata(name=key, params=params, tags=tags)
            tracked_here = 0
            for rec in train_recs:
                tracked_here += _ingest_train_record(writer, rec)
            for rec in conflict_recs:
                tracked_here += _ingest_conflict_record(writer, rec)
            for bf in new_benches:
                tracked_here += _ingest_bench_summary(writer, bf)
                synced_benches.add(bf.relative_to(run_dir).as_posix())
            entry = {
                "aim_run_hash": writer.run_hash,
                "train_lines": new_train_cursor,
                "conflict_lines": new_conflict_cursor,
                "bench_files": sorted(synced_benches),
            }
            state[key] = entry
            runs_updated += 1
            metrics_tracked += tracked_here
        finally:
            writer.close()

    if not dry_run:
        _save_sync_state(state_path, state)

    return {
        "runs_scanned": len(run_dirs),
        "runs_updated": runs_updated,
        "metrics_tracked": metrics_tracked,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-invasion sidecar sync from NeDO NFS runs into local Aim repo.")
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path("/data/shared/runs/unified"),
        help="Root directory containing NeDO training run subdirectories.",
    )
    ap.add_argument(
        "--aim-repo",
        type=Path,
        default=Path("/data/local/aim/repo"),
        help="Local SSD Aim repository path (NEVER place an Aim RocksDB repo on shared NFS).",
    )
    ap.add_argument("--filter", default=None, help="Optional substring filter on run directory name.")
    ap.add_argument("--dry-run", action="store_true", help="Parse and count metrics without importing Aim or writing.")
    args = ap.parse_args(argv)

    summary = sync_runs(args.runs_root, args.aim_repo, dry_run=args.dry_run, run_filter=args.filter)
    mode = "DRY-RUN" if args.dry_run else "SYNC"
    print(
        f"[aim_sync:{mode}] scanned={summary['runs_scanned']} "
        f"updated={summary['runs_updated']} metrics={summary['metrics_tracked']} "
        f"root={args.runs_root} repo={args.aim_repo}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
