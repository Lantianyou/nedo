#!/usr/bin/env python3
"""NeDO Cluster Control-Plane Daemon (`nedod`).

Replaces SSH polling, racy NFS lane locks, static unsharded benchmark fan-out,
and duplicate evaluations with a single SQLite-WAL HTTP control plane on `gpu-130`:
  - Sub-20ms `/v1/status` over Tailscale HTTP (zero SSH handshakes), enriched
    with live VictoriaMetrics fleet efficiency stats.
  - Content-addressed scene-level eval cache keyed by
    `(ckpt_sha256, solver_tree_sha, scene_id, ks, stage, ...)` — fixes
    `git_sha="unknown"` and eliminates duplicate evaluations.
  - Atomic `BEGIN IMMEDIATE` work-stealing queue for persistent warm GPU workers
    across all 3 nodes (`gpu-130`, `gpu-131`, `gpu-133`), preferring checkout
    affinity so warm CUDA/Warp workers execute scenes with 0ms import overhead.
  - Fine-grained 1-GPU to 4-GPU atomic lease allocator that respects legacy NFS
    lane locks and live external GPU processes.
  - Automatic job finalization using the locked `nedo.bench_v2.unified` scorer
    and ledger writer (zero modifications to locked exam files).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Support both direct script execution and `scripts.cluster.*` package imports.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from nedod_protocol import (  # noqa: E402
    DEFAULT_DAEMON_PORT,
    compute_file_sha256,
    compute_solver_tree_sha,
    make_eval_cache_key,
)

DEFAULT_DB_PATH = Path("/data/nedod/state.db")
DEFAULT_LOCK_BASE = Path("/data/shared/locks/lanes")
DEFAULT_QUEUE_BASE = Path("/data/shared/queue")
DEFAULT_VM_URL = "http://127.0.0.1:8428"
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"

NODE_STALE_SEC = 45.0
WORKER_STALE_SEC = 45.0
TASK_LEASE_TIMEOUT_SEC = 600.0

# Keep exact topology alignment with scripts/cluster/submit.py
HOSTS: tuple[str, ...] = ("gpu-130", "gpu-131", "gpu-133")
HOST_GPU_COUNTS: dict[str, int] = {"gpu-130": 8, "gpu-131": 7, "gpu-133": 8}
DDP_LANES: dict[str, tuple[str, str, int]] = {
    "lane0": ("gpu-130", "0,1,2,3", 29910),
    "lane1": ("gpu-130", "4,5,6,7", 29911),
    "lane2": ("gpu-131", "0,3,4,5", 29912),
    "lane3": ("gpu-133", "4,5,6,7", 29913),
}
FLEX_LANES: dict[str, tuple[str, str, int]] = {
    "scout0": ("gpu-131", "1,2,6", 29914),
    "scout1": ("gpu-133", "1,2,3", 29915),
    "solo0": ("gpu-133", "0", 29916),
}
ALL_LANES: dict[str, tuple[str, str, int]] = {**DDP_LANES, **FLEX_LANES}

# Preferred 1-GPU slot order: training x16 GPUs first, keeping latency slot gpu-133:0 last.
SLOT_PRIORITY: tuple[str, ...] = (
    *(f"gpu-130:{i}" for i in range(8)),
    *(f"gpu-131:{i}" for i in (0, 3, 4, 5)),
    *(f"gpu-133:{i}" for i in (4, 5, 6, 7)),
    *(f"gpu-131:{i}" for i in (1, 2, 6)),
    *(f"gpu-133:{i}" for i in (1, 2, 3)),
    "gpu-133:0",
)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS nodes (
    host TEXT PRIMARY KEY,
    gpus_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    host TEXT NOT NULL,
    gpu_idx INTEGER NOT NULL,
    slot_idx INTEGER NOT NULL,
    checkout_dir TEXT NOT NULL,
    state TEXT NOT NULL,
    current_task_id TEXT,
    tasks_done INTEGER NOT NULL DEFAULT 0,
    last_seen REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_cache (
    cache_key TEXT PRIMARY KEY,
    scene_id TEXT NOT NULL,
    ckpt_sha256 TEXT NOT NULL,
    solver_tree_sha TEXT NOT NULL,
    shard_json TEXT NOT NULL,
    wall_s REAL NOT NULL,
    created_at REAL NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS bench_jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    profile TEXT NOT NULL,
    checkout_dir TEXT NOT NULL,
    git_sha TEXT NOT NULL,
    solver_tree_sha TEXT NOT NULL,
    ckpt TEXT,
    ckpt_sha256 TEXT NOT NULL,
    out_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    total_scenes INTEGER NOT NULL,
    cached_scenes INTEGER NOT NULL DEFAULT 0,
    completed_scenes INTEGER NOT NULL DEFAULT 0,
    failed_scenes INTEGER NOT NULL DEFAULT 0,
    wall_s REAL,
    summary_path TEXT,
    report_path TEXT,
    summary_json TEXT,
    error TEXT,
    params_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS eval_tasks (
    task_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    scene_id TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    checkout_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    worker_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    shard_json TEXT,
    wall_s REAL,
    error TEXT,
    created_at REAL NOT NULL,
    claimed_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_eval_tasks_status ON eval_tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_eval_tasks_job ON eval_tasks(job_id);

CREATE TABLE IF NOT EXISTS gpu_leases (
    lease_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    host TEXT NOT NULL,
    devs TEXT NOT NULL,
    lane TEXT,
    n_gpus INTEGER NOT NULL,
    slot_idx INTEGER NOT NULL DEFAULT 0,
    max_slots INTEGER NOT NULL DEFAULT 1,
    exclusive INTEGER NOT NULL DEFAULT 1,
    vram_mib_req INTEGER NOT NULL DEFAULT 0,
    lease_kind TEXT NOT NULL DEFAULT 'train',
    pid INTEGER,
    checkout_dir TEXT,
    out_dir TEXT,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    released_at REAL
);
CREATE INDEX IF NOT EXISTS idx_gpu_leases_status ON gpu_leases(status);
"""


def _rename_solver_in_shard(shard: dict[str, Any], target_name: str) -> dict[str, Any]:
    """Re-label the candidate solver inside a cached single-scene shard to `target_name`.

    Preserves classical baselines (`baseline_*`) and anchor names verbatim so a
    content-addressed cache hit can be scored under any user-supplied `--name`.
    """
    out = json.loads(json.dumps(shard))
    by_k = out.get("by_k", {})
    for kb in by_k.values():
        for proto in ("protocol_a", "protocol_b"):
            pmap = kb.get(proto, {})
            non_base = [k for k in pmap if not k.startswith("baseline_") and k != "original_nedo_2026_12_05"]
            if len(non_base) == 1 and non_base[0] != target_name:
                old = non_base[0]
                pmap[target_name] = pmap.pop(old)
    return out


class ControlPlaneStore:
    """Thread-safe SQLite WAL backing store for the `nedod` control plane."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        *,
        lock_base: Path = DEFAULT_LOCK_BASE,
        queue_base: Path = DEFAULT_QUEUE_BASE,
        vm_url: str | None = DEFAULT_VM_URL,
        finalize_fn: Any = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_base = Path(lock_base)
        self.queue_base = Path(queue_base)
        self.vm_url = vm_url
        self._finalize_fn = finalize_fn
        self._write_lock = threading.RLock()
        self._vm_cache: dict[str, Any] = {}
        self._vm_cache_ts = 0.0
        self._profile_cache: dict[tuple[str, str], dict[str, Any]] = {}

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._write_lock:
            self._conn.executescript(SCHEMA_SQL)
            self._ensure_lease_columns()

    def _ensure_lease_columns(self) -> None:
        """Idempotently migrate legacy `gpu_leases` tables with multi-slot columns."""
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(gpu_leases)").fetchall()
        }
        migrations = (
            ("slot_idx", "INTEGER NOT NULL DEFAULT 0"),
            ("max_slots", "INTEGER NOT NULL DEFAULT 1"),
            ("exclusive", "INTEGER NOT NULL DEFAULT 1"),
            ("vram_mib_req", "INTEGER NOT NULL DEFAULT 0"),
            ("lease_kind", "TEXT NOT NULL DEFAULT 'train'"),
        )
        for col, ddl in migrations:
            if col not in cols:
                self._conn.execute(f"ALTER TABLE gpu_leases ADD COLUMN {col} {ddl}")

    def close(self) -> None:
        with self._write_lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Legacy NFS lane-lock & queue inspection (local on gpu-130: 0 SSH!)
    # ------------------------------------------------------------------

    def _read_legacy_lane_locks(self) -> dict[str, dict[str, Any]]:
        locks: dict[str, dict[str, Any]] = {}
        if not self.lock_base.is_dir():
            return locks
        for lname in ALL_LANES:
            ldir = self.lock_base / f"{lname}.lock"
            if not ldir.is_dir():
                continue
            lease_file = ldir / "lease.json"
            if lease_file.is_file():
                try:
                    locks[lname] = json.loads(lease_file.read_text(encoding="utf-8"))
                except Exception:
                    locks[lname] = {"lane": lname, "name": "?", "pid": None}
            else:
                locks[lname] = {"lane": lname, "name": "claiming", "pid": None}
        return locks

    def _count_legacy_queue(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if not self.queue_base.is_dir():
            return counts
        for child in sorted(self.queue_base.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            n = sum(1 for p in child.glob("*.json") if p.is_file())
            if n > 0:
                counts[child.name] = n
        return counts

    # ------------------------------------------------------------------
    # VictoriaMetrics live 1h/24h efficiency summary (local HTTP, cached 30s)
    # ------------------------------------------------------------------

    def _get_vm_summary(self) -> dict[str, Any]:
        if not self.vm_url:
            return {}
        now = time.time()
        if now - self._vm_cache_ts < 30.0 and self._vm_cache:
            return self._vm_cache
        out: dict[str, Any] = {}
        try:
            for key, expr in (
                ("fleet_util_now_pct", "avg(DCGM_FI_DEV_GPU_UTIL)"),
                ("fleet_power_now_w", "avg(DCGM_FI_DEV_POWER_USAGE)"),
                ("fleet_util_1h_pct", "avg(avg_over_time(DCGM_FI_DEV_GPU_UTIL[1h]))"),
                ("fleet_power_1h_w", "avg(avg_over_time(DCGM_FI_DEV_POWER_USAGE[1h]))"),
            ):
                url = f"{self.vm_url.rstrip('/')}/api/v1/query?{urllib.parse.urlencode({'query': expr})}"
                with urllib.request.urlopen(url, timeout=1.5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))["data"]["result"]
                    if res:
                        out[key] = round(float(res[0]["value"][1]), 1)
            self._vm_cache = out
            self._vm_cache_ts = now
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------
    # Heartbeats & Status
    # ------------------------------------------------------------------

    def record_heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        host = str(payload["host"])
        gpus = payload.get("gpus", [])
        workers = payload.get("workers", [])
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO nodes(host, gpus_json, updated_at) VALUES(?, ?, ?) "
                    "ON CONFLICT(host) DO UPDATE SET gpus_json=excluded.gpus_json, updated_at=excluded.updated_at",
                    (host, json.dumps(gpus), now),
                )
                seen_ids: list[str] = []
                for w in workers:
                    wid = str(w["worker_id"])
                    seen_ids.append(wid)
                    self._conn.execute(
                        "INSERT INTO workers(worker_id, host, gpu_idx, slot_idx, checkout_dir, state, current_task_id, tasks_done, last_seen) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(worker_id) DO UPDATE SET "
                        "checkout_dir=excluded.checkout_dir, state=excluded.state, "
                        "current_task_id=excluded.current_task_id, tasks_done=excluded.tasks_done, last_seen=excluded.last_seen",
                        (
                            wid,
                            host,
                            int(w["gpu_idx"]),
                            int(w.get("slot_idx", 0)),
                            str(w.get("checkout_dir", "")),
                            str(w.get("state", "idle")),
                            w.get("current_task_id"),
                            int(w.get("tasks_done", 0)),
                            now,
                        ),
                    )
                if seen_ids:
                    placeholders = ",".join("?" for _ in seen_ids)
                    self._conn.execute(
                        f"DELETE FROM workers WHERE host=? AND worker_id NOT IN ({placeholders})",
                        (host, *seen_ids),
                    )
                else:
                    self._conn.execute("DELETE FROM workers WHERE host=?", (host,))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        # Return active leases on this host so node_agent knows which GPUs to yield.
        leased_gpus = sorted(self._leased_gpus_for_host(host))
        pending_tasks = self._count_pending_tasks()
        return {"ok": True, "ts": now, "leased_gpus": leased_gpus, "pending_tasks": pending_tasks}

    def _leased_gpus_for_host(self, host: str) -> set[int]:
        busy: set[int] = set()
        # Legacy NFS locks
        for lname, _meta in self._read_legacy_lane_locks().items():
            lhost, ldevs, _ = ALL_LANES[lname]
            if lhost == host:
                busy.update(int(x) for x in ldevs.split(","))
        # Daemon SQLite leases
        rows = self._conn.execute(
            "SELECT devs FROM gpu_leases WHERE status='active' AND host=?", (host,)
        ).fetchall()
        for r in rows:
            busy.update(int(x) for x in str(r["devs"]).split(",") if x.strip().isdigit())
        return busy

    def _count_pending_tasks(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM eval_tasks WHERE status='pending'").fetchone()
        return int(row["c"]) if row else 0

    def get_status(self) -> dict[str, Any]:
        now = time.time()
        with self._write_lock:
            node_rows = self._conn.execute("SELECT host, gpus_json, updated_at FROM nodes ORDER BY host").fetchall()
            worker_rows = self._conn.execute(
                "SELECT * FROM workers WHERE last_seen >= ? ORDER BY host, gpu_idx, slot_idx",
                (now - WORKER_STALE_SEC,),
            ).fetchall()
            lease_rows = self._conn.execute(
                "SELECT * FROM gpu_leases WHERE status='active' ORDER BY created_at"
            ).fetchall()
            active_jobs = self._conn.execute(
                "SELECT job_id, name, profile, status, total_scenes, cached_scenes, completed_scenes, failed_scenes, wall_s, created_at "
                "FROM bench_jobs ORDER BY created_at DESC LIMIT 10"
            ).fetchall()
            cache_row = self._conn.execute(
                "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS total_hits FROM eval_cache"
            ).fetchone()
            pending_cnt = self._count_pending_tasks()

        nodes: dict[str, Any] = {}
        for r in node_rows:
            age = round(now - float(r["updated_at"]), 1)
            nodes[r["host"]] = {
                "gpus": json.loads(r["gpus_json"]),
                "age_s": age,
                "stale": age > NODE_STALE_SEC,
            }

        legacy_locks = self._read_legacy_lane_locks()
        legacy_queue = self._count_legacy_queue()
        return {
            "ok": True,
            "ts": now,
            "nodes": nodes,
            "workers": [dict(w) for w in worker_rows],
            "leases": [dict(l) for l in lease_rows],
            "legacy_lane_locks": legacy_locks,
            "legacy_queue": legacy_queue,
            "pending_eval_tasks": pending_cnt,
            "recent_bench_jobs": [dict(j) for j in active_jobs],
            "cache": {
                "entries": int(cache_row["entries"]) if cache_row else 0,
                "total_hits": int(cache_row["total_hits"]) if cache_row else 0,
            },
            "vm": self._get_vm_summary(),
        }

    # ------------------------------------------------------------------
    # Fine-grained 1..4 GPU Lease Manager
    # ------------------------------------------------------------------

    def claim_gpu_lease(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload["name"])
        n_gpus = int(payload.get("n_gpus", 1))
        preferred_host = payload.get("host")
        requested_devs = payload.get("devs")
        lane = payload.get("lane")
        checkout_dir = payload.get("checkout_dir", "")
        out_dir = payload.get("out_dir", "")
        include_latency = bool(payload.get("include_latency_slot", False))
        slots_per_gpu = max(1, int(payload.get("slots_per_gpu", 1)))
        lease_kind = str(payload.get("lease_kind", "train"))
        vram_mib_req = max(0, int(payload.get("vram_mib_req", 0)))
        placement = str(payload.get("placement", "pack" if slots_per_gpu > 1 else "spread"))
        if placement not in ("pack", "spread"):
            return {"ok": False, "error": f"Invalid placement={placement!r} (expected 'pack' or 'spread')"}
        exclusive_opt = payload.get("exclusive")
        is_exclusive = (
            True
            if (n_gpus > 1 or slots_per_gpu <= 1 or lease_kind != "train")
            else (bool(exclusive_opt) if exclusive_opt is not None else False)
        )
        if is_exclusive:
            slots_per_gpu = 1

        now = time.time()
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # 1. Legacy NFS locks always block the entire GPU exclusively.
                legacy_busy: set[str] = set()
                for lname in self._read_legacy_lane_locks():
                    lh, ld, _ = ALL_LANES[lname]
                    for d in ld.split(","):
                        legacy_busy.add(f"{lh}:{d}")

                # 2. Active daemon leases indexed per physical `host:gpu`.
                active_by_gpu: dict[str, list[sqlite3.Row]] = {}
                for r in self._conn.execute("SELECT * FROM gpu_leases WHERE status='active'").fetchall():
                    for d in str(r["devs"]).split(","):
                        if d.strip().isdigit():
                            active_by_gpu.setdefault(f"{r['host']}:{d.strip()}", []).append(r)

                # 3. Live node telemetry (non-stale heartbeats).
                gpu_info: dict[str, dict[str, Any]] = {}
                for r in self._conn.execute("SELECT host, gpus_json, updated_at FROM nodes").fetchall():
                    if now - float(r["updated_at"]) > NODE_STALE_SEC:
                        continue
                    for g in json.loads(r["gpus_json"]):
                        gpu_info[f"{r['host']}:{g['index']}"] = g

                def _can_place(slot_key: str) -> tuple[bool, int]:
                    if slot_key in legacy_busy:
                        return False, -1
                    existing = active_by_gpu.get(slot_key, [])
                    ginfo = gpu_info.get(slot_key)
                    if is_exclusive:
                        if existing or (ginfo and ginfo.get("external_busy")):
                            return False, -1
                        return True, 0

                    # Shared 1-GPU training lease (`slots_per_gpu >= 2`, `lease_kind == 'train'`).
                    if not existing:
                        if ginfo and ginfo.get("external_busy"):
                            return False, -1
                        if vram_mib_req > 0 and ginfo:
                            mem_total = int(ginfo.get("mem_total_mib") or 49140)
                            if int(ginfo.get("mem_used_mib") or 0) + vram_mib_req > int(0.92 * mem_total):
                                return False, -1
                        return True, 0

                    # Never co-locate onto a GPU held by an exclusive or non-training lease.
                    if any(int(r["exclusive"]) != 0 or str(r["lease_kind"]) != "train" for r in existing):
                        return False, -1
                    cap = min(slots_per_gpu, *(int(r["max_slots"]) for r in existing))
                    if len(existing) >= cap:
                        return False, -1
                    if vram_mib_req > 0:
                        mem_total = int((ginfo or {}).get("mem_total_mib") or 49140)
                        reserved_vram = sum(int(r["vram_mib_req"] or 0) for r in existing)
                        if reserved_vram + vram_mib_req > int(0.90 * mem_total):
                            return False, -1
                        if ginfo and int(ginfo.get("mem_used_mib") or 0) + vram_mib_req > int(0.92 * mem_total):
                            return False, -1
                    used_slots = {int(r["slot_idx"]) for r in existing}
                    for cand_idx in range(cap):
                        if cand_idx not in used_slots:
                            return True, cand_idx
                    return False, -1

                chosen_host: str | None = None
                chosen_devs: list[int] = []
                chosen_slot_idx = 0

                if preferred_host and requested_devs:
                    req_list = [int(x) for x in str(requested_devs).split(",") if x.strip().isdigit()]
                    checks = [_can_place(f"{preferred_host}:{d}") for d in req_list]
                    if req_list and all(ok for ok, _ in checks):
                        chosen_host = str(preferred_host)
                        chosen_devs = req_list
                        chosen_slot_idx = checks[0][1] if len(req_list) == 1 else 0
                elif n_gpus == 1:
                    eligible: list[tuple[str, int, int, int]] = []  # (slot_key, prio_idx, active_cnt, assigned_slot)
                    for prio_idx, slot in enumerate(SLOT_PRIORITY):
                        if slot == "gpu-133:0" and not include_latency:
                            continue
                        h, _d_s = slot.split(":", 1)
                        if preferred_host and h != preferred_host:
                            continue
                        ok, s_idx = _can_place(slot)
                        if ok:
                            eligible.append((slot, prio_idx, len(active_by_gpu.get(slot, [])), s_idx))
                    if eligible:
                        if not is_exclusive and placement == "pack":
                            # Tightest-fit pack onto already-shared training GPUs first so
                            # whole 4-GPU DDP lanes and clean eval GPUs stay unfragmented.
                            eligible.sort(key=lambda x: (0 if x[2] > 0 else 1, -x[2], x[1]))
                        else:
                            # Spread across empty GPUs first, then least-loaded shared GPUs.
                            eligible.sort(key=lambda x: (x[2], x[1]))
                        best_slot, _, _, chosen_slot_idx = eligible[0]
                        h, d_s = best_slot.split(":", 1)
                        chosen_host = h
                        chosen_devs = [int(d_s)]
                else:
                    # Multi-GPU gang allocation on a single host (always exclusive)
                    host_order = [preferred_host] if preferred_host else list(HOSTS)
                    for h in host_order:
                        if h not in HOST_GPU_COUNTS:
                            continue
                        free_on_h = [
                            i
                            for i in range(HOST_GPU_COUNTS[h])
                            if (include_latency or f"{h}:{i}" != "gpu-133:0") and _can_place(f"{h}:{i}")[0]
                        ]
                        if len(free_on_h) >= n_gpus:
                            chosen_host = h
                            chosen_devs = free_on_h[:n_gpus]
                            chosen_slot_idx = 0
                            break

                if not chosen_host or not chosen_devs:
                    self._conn.execute("ROLLBACK")
                    busy_cnt = len(legacy_busy | set(active_by_gpu.keys()))
                    return {"ok": False, "error": f"No {n_gpus} free GPU(s) available (busy={busy_cnt})"}

                lease_id = f"lease-{uuid.uuid4().hex[:10]}"
                devs_str = ",".join(str(d) for d in chosen_devs)
                self._conn.execute(
                    "INSERT INTO gpu_leases("
                    "lease_id, name, host, devs, lane, n_gpus, slot_idx, max_slots, exclusive, vram_mib_req, lease_kind, "
                    "pid, checkout_dir, out_dir, status, created_at"
                    ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 'active', ?)",
                    (
                        lease_id,
                        name,
                        chosen_host,
                        devs_str,
                        lane,
                        len(chosen_devs),
                        chosen_slot_idx,
                        slots_per_gpu,
                        1 if is_exclusive else 0,
                        vram_mib_req,
                        lease_kind,
                        checkout_dir,
                        out_dir,
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
                return {
                    "ok": True,
                    "lease_id": lease_id,
                    "host": chosen_host,
                    "devs": devs_str,
                    "n_gpus": len(chosen_devs),
                    "slot_idx": chosen_slot_idx,
                    "max_slots": slots_per_gpu,
                    "exclusive": is_exclusive,
                    "lease_kind": lease_kind,
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def update_gpu_lease_pid(self, *, lease_id: str, pid: int) -> dict[str, Any]:
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE gpu_leases SET pid=? WHERE lease_id=? AND status='active'",
                    (int(pid), str(lease_id)),
                )
                self._conn.execute("COMMIT")
                return {"ok": True, "updated": cur.rowcount}
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def release_gpu_lease(self, *, lease_id: str | None = None, name: str | None = None) -> dict[str, Any]:
        now = time.time()
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if lease_id:
                    cur = self._conn.execute(
                        "UPDATE gpu_leases SET status='released', released_at=? WHERE lease_id=? AND status='active'",
                        (now, lease_id),
                    )
                elif name:
                    cur = self._conn.execute(
                        "UPDATE gpu_leases SET status='released', released_at=? WHERE name=? AND status='active'",
                        (now, name),
                    )
                else:
                    self._conn.execute("ROLLBACK")
                    return {"ok": False, "error": "Provide lease_id or name"}
                self._conn.execute("COMMIT")
                return {"ok": True, "released": cur.rowcount}
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Content-Addressed Bench Submission + Work-Stealing Queue
    # ------------------------------------------------------------------

    def _resolve_profile(self, checkout_dir: str, profile: str) -> dict[str, Any]:
        """Resolve `PROFILES[profile]` inside `checkout_dir` once and cache in RAM."""
        key = (checkout_dir, profile)
        if key in self._profile_cache:
            return self._profile_cache[key]
        helper = (
            "import json, sys; "
            "from nedo.bench_v2.unified import PROFILES, DEFAULT_REF_CACHE, DEFAULT_EXTENDED_REF_CACHE, "
            "DEFAULT_BASELINES_CACHE, DEFAULT_EXTENDED_BASELINES_CACHE; "
            "p = PROFILES[sys.argv[1]]; ext = bool(p.get('extended', False)); "
            "print(json.dumps({"
            "'scene_ids': list(p['scenes']), 'ks': list(p['ks']), 'stage': int(p['stage']), "
            "'is_extended': ext, "
            "'ref_cache': str(p.get('ref_cache', DEFAULT_EXTENDED_REF_CACHE if ext else DEFAULT_REF_CACHE)), "
            "'baselines_cache': str(p.get('baselines_cache', DEFAULT_EXTENDED_BASELINES_CACHE if ext else DEFAULT_BASELINES_CACHE))"
            "}))"
        )
        py = REMOTE_PYTHON if Path(REMOTE_PYTHON).exists() else sys.executable
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(checkout_dir) / "src")
        env["CUDA_VISIBLE_DEVICES"] = ""
        out = subprocess.check_output([py, "-c", helper, profile], env=env, text=True, timeout=30)
        resolved = json.loads(out.strip().splitlines()[-1])
        self._profile_cache[key] = resolved
        return resolved

    def submit_bench(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit a parallel scene-level benchmark with content-addressed caching."""
        name = str(payload["name"])
        profile = str(payload.get("profile", "standard"))
        checkout_dir = str(payload["checkout_dir"])
        ckpt = payload.get("ckpt")
        out_dir = str(payload.get("out_dir") or f"/data/shared/runs/unified/bench/{name}_{profile}")
        if "scene_ids" not in payload or not payload["scene_ids"]:
            prof_meta = self._resolve_profile(checkout_dir, profile)
            scene_ids = list(prof_meta["scene_ids"])
            ks = [int(k) for k in payload.get("ks", prof_meta["ks"])]
            stage = int(payload.get("stage", prof_meta["stage"]))
            ref_cache = str(payload.get("ref_cache", prof_meta["ref_cache"]))
            baselines_cache = str(payload.get("baselines_cache", prof_meta["baselines_cache"]))
            is_extended = bool(payload.get("is_extended", prof_meta["is_extended"]))
        else:
            scene_ids = list(payload["scene_ids"])
            ks = [int(k) for k in payload["ks"]]
            stage = int(payload["stage"])
            ref_cache = str(payload["ref_cache"])
            baselines_cache = str(payload["baselines_cache"])
            is_extended = bool(payload.get("is_extended", False))
        use_fused = bool(payload.get("use_fused", True))
        rollout_frames = payload.get("rollout_frames")
        anchor_ckpt = payload.get("anchor_ckpt")
        anchor_name = str(payload.get("anchor_name", "original_nedo_2026_12_05"))
        include_classical = bool(payload.get("include_classical", False))
        newton_proto_a_only = bool(payload.get("newton_proto_a_only", False))
        allow_holdout = bool(payload.get("allow_holdout", False))
        no_cache = bool(payload.get("no_cache", False))
        no_ledger = bool(payload.get("no_ledger", False))

        git_sha, solver_tree_sha = compute_solver_tree_sha(checkout_dir)
        ckpt_sha256 = compute_file_sha256(ckpt)
        anchor_sha256 = compute_file_sha256(anchor_ckpt)

        job_id = f"bench-{uuid.uuid4().hex[:10]}"
        now = time.time()
        params = {
            "name": name,
            "profile": profile,
            "checkout_dir": checkout_dir,
            "git_sha": git_sha,
            "solver_tree_sha": solver_tree_sha,
            "ckpt": ckpt,
            "out_dir": out_dir,
            "scene_ids": scene_ids,
            "ks": ks,
            "stage": stage,
            "ref_cache": ref_cache,
            "baselines_cache": baselines_cache,
            "is_extended": is_extended,
            "use_fused": use_fused,
            "rollout_frames": rollout_frames,
            "anchor_ckpt": anchor_ckpt,
            "anchor_name": anchor_name,
            "include_classical": include_classical,
            "newton_proto_a_only": newton_proto_a_only,
            "allow_holdout": allow_holdout,
            "no_ledger": no_ledger,
        }

        cached_count = 0
        queued_count = 0
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO bench_jobs(job_id, name, profile, checkout_dir, git_sha, solver_tree_sha, ckpt, ckpt_sha256, "
                    "out_dir, status, total_scenes, cached_scenes, completed_scenes, failed_scenes, params_json, created_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, 0, 0, 0, ?, ?)",
                    (
                        job_id,
                        name,
                        profile,
                        checkout_dir,
                        git_sha,
                        solver_tree_sha,
                        ckpt,
                        ckpt_sha256,
                        out_dir,
                        len(scene_ids),
                        json.dumps(params),
                        now,
                    ),
                )
                for sid in scene_ids:
                    ckey = make_eval_cache_key(
                        scene_id=sid,
                        ks=ks,
                        stage=stage,
                        ckpt_sha256=ckpt_sha256,
                        solver_tree_sha=solver_tree_sha,
                        use_fused=use_fused,
                        rollout_frames=rollout_frames,
                        anchor_sha256=anchor_sha256,
                        include_classical=include_classical,
                        newton_proto_a_only=newton_proto_a_only,
                        allow_holdout=allow_holdout,
                    )
                    task_id = f"{job_id}:{sid}"
                    hit = None
                    if not no_cache:
                        hit = self._conn.execute(
                            "SELECT shard_json, wall_s FROM eval_cache WHERE cache_key=?", (ckey,)
                        ).fetchone()
                    if hit is not None:
                        cached_count += 1
                        self._conn.execute(
                            "UPDATE eval_cache SET hits = hits + 1 WHERE cache_key=?", (ckey,)
                        )
                        self._conn.execute(
                            "INSERT INTO eval_tasks(task_id, job_id, scene_id, cache_key, checkout_dir, status, "
                            "shard_json, wall_s, created_at, finished_at) VALUES(?, ?, ?, ?, ?, 'cached', ?, ?, ?, ?)",
                            (task_id, job_id, sid, ckey, checkout_dir, hit["shard_json"], 0.0, now, now),
                        )
                    else:
                        queued_count += 1
                        self._conn.execute(
                            "INSERT INTO eval_tasks(task_id, job_id, scene_id, cache_key, checkout_dir, status, created_at) "
                            "VALUES(?, ?, ?, ?, ?, 'pending', ?)",
                            (task_id, job_id, sid, ckey, checkout_dir, now),
                        )
                self._conn.execute(
                    "UPDATE bench_jobs SET cached_scenes=? WHERE job_id=?",
                    (cached_count, job_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        if queued_count == 0:
            self._finalize_job(job_id)

        return self.get_bench_job(job_id)

    def claim_eval_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Atomically claim one pending scene task (LPT order, checkout affinity, spread-first)."""
        worker_id = str(payload["worker_id"])
        preferred_checkout = str(payload.get("checkout_dir", ""))
        slot_idx = int(payload.get("slot_idx", 0))
        now = time.time()

        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Spread across distinct physical GPUs before stacking secondary slots (slot_idx > 0):
                # only hand work to secondary slots when pending tasks exceed currently idle primary slots.
                if slot_idx > 0:
                    pending_cnt = int(
                        self._conn.execute("SELECT COUNT(*) AS c FROM eval_tasks WHERE status='pending'").fetchone()["c"]
                    )
                    idle_primary = int(
                        self._conn.execute(
                            "SELECT COUNT(*) AS c FROM workers WHERE slot_idx=0 AND state='idle' AND last_seen >= ?",
                            (now - WORKER_STALE_SEC,),
                        ).fetchone()["c"]
                    )
                    if pending_cnt <= idle_primary:
                        self._conn.execute("COMMIT")
                        return {"ok": True, "task": None}

                # Longest Processing Time First (LPT) using historical eval_cache wall_s,
                # preferring tasks matching this warm worker's checkout_dir.
                lpt_order = (
                    "COALESCE((SELECT AVG(c.wall_s) FROM eval_cache c WHERE c.scene_id = t.scene_id), 999.0) DESC, "
                    "t.created_at ASC"
                )
                row = None
                if preferred_checkout:
                    row = self._conn.execute(
                        f"SELECT t.*, j.params_json FROM eval_tasks t JOIN bench_jobs j ON t.job_id=j.job_id "
                        f"WHERE t.status='pending' AND t.checkout_dir=? ORDER BY {lpt_order} LIMIT 1",
                        (preferred_checkout,),
                    ).fetchone()
                if row is None:
                    row = self._conn.execute(
                        f"SELECT t.*, j.params_json FROM eval_tasks t JOIN bench_jobs j ON t.job_id=j.job_id "
                        f"WHERE t.status='pending' ORDER BY {lpt_order} LIMIT 1"
                    ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return {"ok": True, "task": None}

                self._conn.execute(
                    "UPDATE eval_tasks SET status='running', worker_id=?, attempts=attempts+1, claimed_at=? WHERE task_id=?",
                    (worker_id, now, row["task_id"]),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        params = json.loads(row["params_json"])
        return {
            "ok": True,
            "task": {
                "task_id": row["task_id"],
                "job_id": row["job_id"],
                "scene_id": row["scene_id"],
                "cache_key": row["cache_key"],
                "checkout_dir": row["checkout_dir"],
                "ks": params["ks"],
                "stage": params["stage"],
                "ref_cache": params["ref_cache"],
                "ckpt": params["ckpt"],
                "name": params["name"],
                "anchor_ckpt": params["anchor_ckpt"],
                "anchor_name": params["anchor_name"],
                "include_classical": params["include_classical"],
                "newton_proto_a_only": params["newton_proto_a_only"],
                "rollout_frames": params["rollout_frames"],
                "use_fused": params["use_fused"],
                "allow_holdout": params["allow_holdout"],
            },
        }

    def complete_eval_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Record a completed (or failed) scene task, update eval_cache, and finalize job if done."""
        task_id = str(payload["task_id"])
        ok = bool(payload.get("ok", True))
        wall_s = float(payload.get("wall_s", 0.0))
        shard = payload.get("shard")
        error = payload.get("error")
        now = time.time()
        should_finalize_job: str | None = None

        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                trow = self._conn.execute(
                    "SELECT t.*, j.ckpt_sha256, j.solver_tree_sha FROM eval_tasks t JOIN bench_jobs j ON t.job_id=j.job_id WHERE t.task_id=?",
                    (task_id,),
                ).fetchone()
                if trow is None:
                    self._conn.execute("ROLLBACK")
                    return {"ok": False, "error": f"Unknown task_id {task_id}"}
                job_id = str(trow["job_id"])

                if ok and shard is not None:
                    shard_str = json.dumps(shard)
                    self._conn.execute(
                        "UPDATE eval_tasks SET status='completed', shard_json=?, wall_s=?, finished_at=?, error=NULL WHERE task_id=?",
                        (shard_str, wall_s, now, task_id),
                    )
                    self._conn.execute(
                        "INSERT INTO eval_cache(cache_key, scene_id, ckpt_sha256, solver_tree_sha, shard_json, wall_s, created_at, hits) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, 0) "
                        "ON CONFLICT(cache_key) DO UPDATE SET shard_json=excluded.shard_json, wall_s=excluded.wall_s, created_at=excluded.created_at",
                        (
                            trow["cache_key"],
                            trow["scene_id"],
                            trow["ckpt_sha256"],
                            trow["solver_tree_sha"],
                            shard_str,
                            wall_s,
                            now,
                        ),
                    )
                else:
                    if int(trow["attempts"]) < int(trow["max_attempts"]):
                        self._conn.execute(
                            "UPDATE eval_tasks SET status='pending', worker_id=NULL, error=?, claimed_at=NULL WHERE task_id=?",
                            (str(error or "worker error"), task_id),
                        )
                    else:
                        self._conn.execute(
                            "UPDATE eval_tasks SET status='failed', error=?, finished_at=? WHERE task_id=?",
                            (str(error or "worker error"), now, task_id),
                        )

                counts = self._conn.execute(
                    "SELECT "
                    "SUM(CASE WHEN status='cached' THEN 1 ELSE 0 END) AS n_cached, "
                    "SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) AS n_done, "
                    "SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS n_fail, "
                    "COUNT(*) AS n_tot "
                    "FROM eval_tasks WHERE job_id=?",
                    (job_id,),
                ).fetchone()
                n_cached = int(counts["n_cached"] or 0)
                n_done = int(counts["n_done"] or 0)
                n_fail = int(counts["n_fail"] or 0)
                n_tot = int(counts["n_tot"] or 0)
                self._conn.execute(
                    "UPDATE bench_jobs SET cached_scenes=?, completed_scenes=?, failed_scenes=? WHERE job_id=?",
                    (n_cached, n_done, n_fail, job_id),
                )
                if n_cached + n_done + n_fail >= n_tot:
                    should_finalize_job = job_id
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        if should_finalize_job:
            self._finalize_job(should_finalize_job)

        return {"ok": True, "task_id": task_id, "finalized": bool(should_finalize_job)}

    def _finalize_job(self, job_id: str) -> None:
        with self._write_lock:
            jrow = self._conn.execute("SELECT * FROM bench_jobs WHERE job_id=?", (job_id,)).fetchone()
            if jrow is None or jrow["status"] in ("completed", "failed"):
                return
            trows = self._conn.execute(
                "SELECT scene_id, status, shard_json, error FROM eval_tasks WHERE job_id=? ORDER BY scene_id",
                (job_id,),
            ).fetchall()

        params = json.loads(jrow["params_json"])
        failed = [r for r in trows if r["status"] != "completed" and r["status"] != "cached"]
        now = time.time()
        wall_s = round(max(0.01, now - float(jrow["created_at"])), 2)

        if failed:
            err_msg = "; ".join(f"{r['scene_id']}: {r['error']}" for r in failed[:5])
            with self._write_lock:
                self._conn.execute(
                    "UPDATE bench_jobs SET status='failed', wall_s=?, error=?, finished_at=? WHERE job_id=?",
                    (wall_s, err_msg, now, job_id),
                )
            return

        shards = [_rename_solver_in_shard(json.loads(r["shard_json"]), params["name"]) for r in trows]

        try:
            if self._finalize_fn is not None:
                res = self._finalize_fn(params, shards, wall_s)
            else:
                res = _finalize_with_official_bench_v2(params, shards, wall_s)
            with self._write_lock:
                self._conn.execute(
                    "UPDATE bench_jobs SET status='completed', wall_s=?, summary_path=?, report_path=?, summary_json=?, finished_at=? "
                    "WHERE job_id=?",
                    (
                        wall_s,
                        res.get("summary_path"),
                        res.get("report_path"),
                        json.dumps(res.get("summary")),
                        now,
                        job_id,
                    ),
                )
        except Exception as exc:
            with self._write_lock:
                self._conn.execute(
                    "UPDATE bench_jobs SET status='failed', wall_s=?, error=?, finished_at=? WHERE job_id=?",
                    (wall_s, f"Finalize failed: {exc}", now, job_id),
                )

    def get_leaderboard(self, *, limit: int = 25, profile: str | None = None) -> dict[str, Any]:
        """Return recent completed benchmark runs with gate status & vs-PCG ratios in <15ms."""
        with self._write_lock:
            if profile:
                rows = self._conn.execute(
                    "SELECT job_id, name, profile, git_sha, ckpt, total_scenes, cached_scenes, wall_s, summary_json, finished_at "
                    "FROM bench_jobs WHERE status='completed' AND profile=? ORDER BY finished_at DESC LIMIT ?",
                    (profile, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT job_id, name, profile, git_sha, ckpt, total_scenes, cached_scenes, wall_s, summary_json, finished_at "
                    "FROM bench_jobs WHERE status='completed' ORDER BY finished_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        entries: list[dict[str, Any]] = []
        for r in rows:
            summary = json.loads(r["summary_json"]) if r["summary_json"] else {}
            reps = summary.get("reports", {})
            rep = reps.get(r["name"]) or (next(iter(reps.values())) if reps else {})
            entries.append(
                {
                    "job_id": r["job_id"],
                    "name": r["name"],
                    "profile": r["profile"],
                    "git_sha": r["git_sha"],
                    "ckpt": r["ckpt"],
                    "total_scenes": r["total_scenes"],
                    "cached_scenes": r["cached_scenes"],
                    "wall_s": r["wall_s"],
                    "primary_k": summary.get("primary_k"),
                    "stage1_pass": rep.get("stage1_pass"),
                    "tier0_pass": rep.get("tier0_pass"),
                    "ipc_zero_pen_pass": rep.get("ipc_zero_pen_pass"),
                    "non_freeze_pass": rep.get("non_freeze_pass"),
                    "ratios_vs_pcg": rep.get("ratios_vs_pcg"),
                    "finished_at": r["finished_at"],
                }
            )
        return {"ok": True, "entries": entries}

    def get_bench_job(self, job_id: str) -> dict[str, Any]:
        with self._write_lock:
            jrow = self._conn.execute("SELECT * FROM bench_jobs WHERE job_id=?", (job_id,)).fetchone()
            if jrow is None:
                return {"ok": False, "error": f"Unknown job_id {job_id}"}
            trows = self._conn.execute(
                "SELECT task_id, scene_id, status, worker_id, attempts, wall_s, error FROM eval_tasks WHERE job_id=? ORDER BY scene_id",
                (job_id,),
            ).fetchall()
        d = dict(jrow)
        d.pop("params_json", None)
        summary_raw = d.pop("summary_json", None)
        if summary_raw:
            d["summary"] = json.loads(summary_raw)
        d["tasks"] = [dict(r) for r in trows]
        d["ok"] = True
        return d

    def reap_stale_tasks(self) -> int:
        """Re-queue running tasks whose worker disappeared or timed out."""
        now = time.time()
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                stale_workers = {
                    r["worker_id"]
                    for r in self._conn.execute(
                        "SELECT worker_id FROM workers WHERE last_seen < ?",
                        (now - WORKER_STALE_SEC,),
                    ).fetchall()
                }
                running = self._conn.execute(
                    "SELECT task_id, worker_id, claimed_at, attempts, max_attempts FROM eval_tasks WHERE status='running'"
                ).fetchall()
                requeued = 0
                for r in running:
                    wid = r["worker_id"]
                    claimed_at = float(r["claimed_at"] or 0.0)
                    worker_exists = self._conn.execute(
                        "SELECT 1 FROM workers WHERE worker_id=?", (wid,)
                    ).fetchone()
                    timed_out = (now - claimed_at) > TASK_LEASE_TIMEOUT_SEC
                    if timed_out or wid in stale_workers or worker_exists is None:
                        if int(r["attempts"]) < int(r["max_attempts"]):
                            self._conn.execute(
                                "UPDATE eval_tasks SET status='pending', worker_id=NULL, claimed_at=NULL, error='worker_stale_requeued' "
                                "WHERE task_id=?",
                                (r["task_id"],),
                            )
                        else:
                            self._conn.execute(
                                "UPDATE eval_tasks SET status='failed', finished_at=?, error='worker_stale_max_attempts' WHERE task_id=?",
                                (now, r["task_id"]),
                            )
                        requeued += 1
                self._conn.execute("COMMIT")
                return requeued
            except Exception:
                self._conn.execute("ROLLBACK")
                raise


def _finalize_with_official_bench_v2(
    params: dict[str, Any],
    shards: list[dict[str, Any]],
    wall_s: float,
) -> dict[str, Any]:
    """Run locked `nedo.bench_v2.unified` scoring, scorecard, markdown, and ledger in-checkout.

    Executes via a short local subprocess on `gpu-130` with `PYTHONPATH=<checkout>/src`
    so the exact checkout's locked `bench_v2` formulas are used bit-for-bit without
    ever polluting the daemon process's `sys.modules`.
    """
    out_dir = Path(params["out_dir"])
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    for idx, sh in enumerate(shards):
        (shards_dir / f"shard_{idx}.json").write_text(json.dumps(sh, indent=2) + "\n", encoding="utf-8")

    helper_code = r"""
import json, sys
from pathlib import Path
from nedo.bench_v2.unified import (
    DEFAULT_LEDGER,
    EXTENDED_WAVE1_SCENE_IDS,
    TIER2_MANIP_WAVE2_SCENE_IDS,
    TIER3_HOLDOUT_SCENE_IDS,
    _append_ledger,
    _merge_and_score,
    build_ratchet_scorecard,
    render_scorecard_markdown,
    render_unified_markdown,
)

cfg = json.loads(sys.stdin.read())
params = cfg["params"]
shards = cfg["shards"]
wall_s = float(cfg["wall_s"])
out_dir = Path(params["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

baselines_path = Path(params["baselines_cache"])
baselines_cache = json.loads(baselines_path.read_text(encoding="utf-8")) if baselines_path.is_file() else None
summary = _merge_and_score(
    shards=shards,
    scene_ids=params["scene_ids"],
    ks=params["ks"],
    stage=params["stage"],
    profile=params["profile"],
    ckpt=params["ckpt"],
    name=params["name"],
    baselines_cache=baselines_cache,
    wall_s=wall_s,
)
# Patch real git_sha when archived checkout lacks .git/
if summary.get("git_sha") in (None, "", "unknown") and params.get("git_sha"):
    summary["git_sha"] = params["git_sha"]
summary["solver_tree_sha"] = params.get("solver_tree_sha")

report_md = render_unified_markdown(summary)
ext_ids = (*EXTENDED_WAVE1_SCENE_IDS, *TIER2_MANIP_WAVE2_SCENE_IDS, *TIER3_HOLDOUT_SCENE_IDS)
if params.get("is_extended") or any(sid in ext_ids for sid in params["scene_ids"]):
    for k in params["ks"]:
        sc = build_ratchet_scorecard(
            summary,
            candidate_name=params["name"],
            K=k,
            orig_nedo_name=params.get("anchor_name", "original_nedo_2026_12_05"),
            baselines_summary=baselines_cache,
        )
        sc_md = render_scorecard_markdown(sc)
        (out_dir / f"scorecard_K{k}.json").write_text(json.dumps(sc.to_dict(), indent=2) + "\n", encoding="utf-8")
        (out_dir / f"scorecard_K{k}.md").write_text(sc_md, encoding="utf-8")
        report_md = report_md + "\n" + sc_md

summary_path = out_dir / "bench_summary.json"
report_path = out_dir / "bench_report.md"
summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
report_path.write_text(report_md, encoding="utf-8")
if not params.get("no_ledger", False):
    _append_ledger(summary, DEFAULT_LEDGER)

# Return compact summary (omit huge per-frame arrays) for HTTP payload
primary_k = str(max(params["ks"]))
kb = summary["by_k"][primary_k]
compact = {
    "name": summary["name"],
    "profile": summary["profile"],
    "git_sha": summary["git_sha"],
    "wall_s": summary["wall_s"],
    "ks": summary["ks"],
    "k_scaling": summary.get("k_scaling", {}),
    "primary_k": int(primary_k),
    "reports": kb.get("reports", {}),
    "diagnostics": kb.get("diagnostics", {}),
}
print(json.dumps({"summary_path": str(summary_path), "report_path": str(report_path), "summary": compact}))
"""
    py = REMOTE_PYTHON if Path(REMOTE_PYTHON).exists() else sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(params["checkout_dir"]) / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [py, "-c", helper_code],
        input=json.dumps({"params": params, "shards": shards, "wall_s": wall_s}),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:] or proc.stdout[-1500:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def make_handler(store: ControlPlaneStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("NEDOD_VERBOSE") == "1":
                super().log_message(format, *args)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            try:
                path = urllib.parse.urlparse(self.path).path
                if path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "service": "nedod", "ts": datetime.now(UTC).isoformat()},
                    )
                elif path == "/v1/status":
                    self._send_json(HTTPStatus.OK, store.get_status())
                elif path == "/v1/leaderboard":
                    qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                    lim = int(qs.get("limit", ["25"])[0])
                    prof = qs.get("profile", [None])[0]
                    self._send_json(HTTPStatus.OK, store.get_leaderboard(limit=lim, profile=prof))
                elif path.startswith("/v1/bench/"):
                    job_id = path[len("/v1/bench/") :]
                    res = store.get_bench_job(job_id)
                    code = HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND
                    self._send_json(code, res)
                elif path.startswith("/v1/checkout/"):
                    short_sha = path[len("/v1/checkout/") :].strip("/")
                    co_path = Path("/data/shared/checkouts") / short_sha
                    ok = (
                        len(short_sha) >= 7
                        and all(c in "0123456789abcdef" for c in short_sha.lower())
                        and (co_path / ".nedo_sha").is_file()
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "exists": ok, "path": str(co_path)})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            try:
                path = urllib.parse.urlparse(self.path).path
                body = self._read_json()
                if path == "/v1/workers/heartbeat":
                    self._send_json(HTTPStatus.OK, store.record_heartbeat(body))
                elif path == "/v1/workers/claim":
                    self._send_json(HTTPStatus.OK, store.claim_eval_task(body))
                elif path == "/v1/workers/complete":
                    self._send_json(HTTPStatus.OK, store.complete_eval_task(body))
                elif path == "/v1/bench/submit":
                    self._send_json(HTTPStatus.OK, store.submit_bench(body))
                elif path == "/v1/leases/claim":
                    res = store.claim_gpu_lease(body)
                    code = HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT
                    self._send_json(code, res)
                elif path == "/v1/leases/update_pid":
                    self._send_json(
                        HTTPStatus.OK,
                        store.update_gpu_lease_pid(lease_id=str(body["lease_id"]), pid=int(body["pid"])),
                    )
                elif path == "/v1/leases/release":
                    self._send_json(
                        HTTPStatus.OK,
                        store.release_gpu_lease(lease_id=body.get("lease_id"), name=body.get("name")),
                    )
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    return Handler


def start_server(
    store: ControlPlaneStore,
    host: str = "0.0.0.0",
    port: int = DEFAULT_DAEMON_PORT,
) -> tuple[ThreadingHTTPServer, threading.Event]:
    server = ThreadingHTTPServer((host, port), make_handler(store))
    stop_evt = threading.Event()

    def _watchdog() -> None:
        while not stop_evt.wait(10.0):
            try:
                store.reap_stale_tasks()
            except Exception:
                pass

    t = threading.Thread(target=_watchdog, daemon=True, name="nedod-watchdog")
    t.start()
    return server, stop_evt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO Cluster Control-Plane Daemon (nedod)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=DEFAULT_DAEMON_PORT)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    ap.add_argument("--vm-url", default=DEFAULT_VM_URL)
    args = ap.parse_args(argv)

    store = ControlPlaneStore(db_path=args.db, vm_url=args.vm_url)
    server, stop_evt = start_server(store, host=args.host, port=args.port)
    print(f"[nedod] listening on http://{args.host}:{args.port} (db={args.db})", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        server.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
