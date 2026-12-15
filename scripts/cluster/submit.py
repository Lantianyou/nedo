#!/usr/bin/env python3
"""Unified 3-Node Cluster Topology & Lease Manager for NeDO (`gpu-130`, `gpu-131`, `gpu-133`).

Topology (23 healthy 48GB RTX 4090s — 100% addressable):
  4-GPU Lanes (16 GPUs, PCIe x16):
    - lane0:  gpu-130:0,1,2,3  (port 29910)
    - lane1:  gpu-130:4,5,6,7  (port 29911)
    - lane2:  gpu-131:0,3,4,5  (port 29912)
    - lane3:  gpu-133:4,5,6,7  (port 29913)
  Flex / Scout Lanes (7 GPUs):
    - scout0: gpu-131:1,2,6    (port 29914)
    - scout1: gpu-133:1,2,3    (port 29915)
    - solo0:  gpu-133:0        (port 29916)

Subcommands:
  status  Live 3-node GPU utilization, all 7 lanes (23 GPUs), leases, and queue depth.
  sync    Push current commit to NFS mirror and print immutable checkout path.
  queue   Inspect or clear pending NFS queue entries (`list`, `clear`).
  kill    Cleanly terminate a remote run's process group and release its lane lock.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "sync_sha.sh"
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"
LOCK_BASE = "/data/shared/locks/lanes"
QUEUE_BASE = "/data/shared/queue"
LOCK_HOST = "gpu-130"
STALE_LOCK_GRACE_SEC = 90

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

HOSTS: tuple[str, ...] = ("gpu-130", "gpu-131", "gpu-133")
HOST_GPU_COUNTS: dict[str, int] = {"gpu-130": 8, "gpu-131": 7, "gpu-133": 8}
TOTAL_CLUSTER_GPUS: int = sum(HOST_GPU_COUNTS.values())

DEFAULT_EVAL_SLOTS: tuple[str, ...] = (
    "gpu-131:1",
    "gpu-131:2",
    "gpu-131:6",
    "gpu-133:1",
    "gpu-133:2",
    "gpu-133:3",
)
LATENCY_SLOT = "gpu-133:0"
ALL_CLUSTER_SLOTS: tuple[str, ...] = (
    *(f"gpu-131:{i}" for i in (1, 2, 6)),
    *(f"gpu-133:{i}" for i in (1, 2, 3)),
    *(f"gpu-133:{i}" for i in (4, 5, 6, 7)),
    *(f"gpu-131:{i}" for i in (0, 3, 4, 5)),
    *(f"gpu-130:{i}" for i in range(8)),
    LATENCY_SLOT,
)
QUEUE_BUCKETS: tuple[str, ...] = ("any", "any-4gpu", "any-flex", *ALL_LANES.keys())


def _ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", host, cmd],
        capture_output=True,
        text=True,
        check=check,
    )


def _busy_gpu_indices(host: str) -> set[int]:
    proc = _ssh(
        host,
        "nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader && echo '---' && "
        "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader && echo '---' && "
        "for f in /tmp/nedo-autobench-*.lock; do [ -f \"$f\" ] || continue; "
        "flock -n \"$f\" true || echo \"$f\"; done",
        check=True,
    )
    gpu_part, _, app_part = proc.stdout.partition("---")
    app_part, _, leases = app_part.partition("---")
    busy_uuids = {ln.strip() for ln in app_part.splitlines() if ln.strip()}
    busy = {int(Path(ln).stem.split("-")[-1]) for ln in leases.splitlines() if ln.strip()}
    for ln in gpu_part.splitlines():
        if not ln.strip():
            continue
        idx_s, uuid_s, mem_s = [p.strip() for p in ln.split(",")[:3]]
        mem = int(mem_s.split()[0])
        if uuid_s in busy_uuids or mem >= 500:
            busy.add(int(idx_s))
    return busy


def _lane_lock_dir(lane: str) -> str:
    return f"{LOCK_BASE}/{lane}.lock"


def _read_lane_lock(lane: str) -> dict[str, Any] | None:
    lock_dir = _lane_lock_dir(lane)
    proc = _ssh(
        LOCK_HOST,
        f"if [ -d {shlex.quote(lock_dir)} ]; then "
        f"  if [ -f {shlex.quote(lock_dir + '/lease.json')} ]; then cat {shlex.quote(lock_dir + '/lease.json')}; "
        f"  else echo '{{}}'; fi; "
        f"fi",
        check=False,
    )
    raw = proc.stdout.strip()
    if proc.returncode != 0 or not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _is_remote_pid_alive(host: str, pid: int) -> bool:
    if pid <= 0:
        return False
    proc = _ssh(host, f"kill -0 {int(pid)} 2>/dev/null && echo ALIVE || echo DEAD", check=False)
    return proc.returncode == 0 and "ALIVE" in proc.stdout


def _release_lane_lock(lane: str) -> None:
    lock_dir = _lane_lock_dir(lane)
    _ssh(LOCK_HOST, f"rm -rf {shlex.quote(lock_dir)}", check=False)


def _queue_search_buckets_for_lane(lane: str) -> list[str]:
    if lane in DDP_LANES:
        return [lane, "any-4gpu", "any"]
    return [lane, "any-flex", "any"]


def _try_claim_lane(lane: str, run_name: str, checkout: str) -> bool:
    """Atomically claim `lane` via POSIX `mkdir` on shared NFS.

    Auto-recovers stale locks only if older than STALE_LOCK_GRACE_SEC, the
    recorded PID is dead on its target host, and all lane GPUs are idle.
    """
    host, devs, _port = ALL_LANES[lane]
    dev_set = {int(x) for x in devs.split(",")}
    lock_dir = _lane_lock_dir(lane)

    if not dev_set.isdisjoint(_busy_gpu_indices(host)):
        return False

    def _atomic_mkdir() -> bool:
        proc = _ssh(
            LOCK_HOST,
            f"mkdir -p {shlex.quote(LOCK_BASE)} && mkdir {shlex.quote(lock_dir)} 2>/dev/null",
            check=False,
        )
        return proc.returncode == 0

    claimed = _atomic_mkdir()
    if not claimed:
        lease = _read_lane_lock(lane)
        if lease is None:
            claimed = _atomic_mkdir()
        else:
            claimed_at = float(lease.get("claimed_at", 0) or 0)
            age = time.time() - claimed_at
            lease_host = str(lease.get("host", host) or host)
            lease_pid = int(lease.get("pid", 0) or 0)
            # Another submitter can still be writing lease.json after mkdir.
            if claimed_at > 0 and age > STALE_LOCK_GRACE_SEC and not _is_remote_pid_alive(lease_host, lease_pid):
                if dev_set.isdisjoint(_busy_gpu_indices(host)):
                    _release_lane_lock(lane)
                    claimed = _atomic_mkdir()

    if not claimed:
        return False

    # Re-verify GPUs after acquiring lock to close the race window
    if not dev_set.isdisjoint(_busy_gpu_indices(host)):
        _release_lane_lock(lane)
        return False

    lease_payload = json.dumps(
        {
            "lane": lane,
            "name": run_name,
            "host": host,
            "devs": devs,
            "pid": 0,
            "sha_dir": checkout,
            "claimed_at": time.time(),
        },
        indent=2,
    )
    _ssh(
        LOCK_HOST,
        f"cat > {shlex.quote(lock_dir + '/lease.json')} <<'LEOF'\n{lease_payload}\nLEOF",
        check=True,
    )
    return True


def _count_queue_jobs() -> dict[str, int]:
    proc = _ssh(
        LOCK_HOST,
        f"if [ -d {shlex.quote(QUEUE_BASE)} ]; then "
        f"  for d in {shlex.quote(QUEUE_BASE)}/*; do "
        f"    [ -d \"$d\" ] || continue; b=$(basename \"$d\"); "
        f"    [ \"$b\" = \".claimed\" ] && continue; "
        f"    c=$(find \"$d\" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l); "
        f"    if [ \"$c\" -gt 0 ]; then echo \"$b $c\"; fi; "
        f"  done; "
        f"fi",
        check=False,
    )
    out: dict[str, int] = {}
    if proc.returncode == 0:
        for ln in proc.stdout.splitlines():
            parts = ln.strip().split()
            if len(parts) == 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
    return out


def kick_queue() -> None:
    """Compatibility hook called by batch_run after releasing slots."""
    return None


def cmd_status(args: argparse.Namespace) -> int:
    del args
    busy_map: dict[str, set[int]] = {}
    total_busy = 0
    for host in HOSTS:
        proc = _ssh(
            host,
            "nvidia-smi --query-gpu=index,pcie.link.width.current,utilization.gpu,memory.used,power.draw --format=csv,noheader",
            check=False,
        )
        if proc.returncode != 0:
            print(f"=== {host} (UNREACHABLE) ===")
            busy_map[host] = set(range(HOST_GPU_COUNTS[host]))
            total_busy += HOST_GPU_COUNTS[host]
            continue
        busy_map[host] = _busy_gpu_indices(host)
        total_busy += len(busy_map[host])
        print(f"=== {host} (busy={sorted(busy_map[host])}) ===")
        for ln in proc.stdout.strip().splitlines():
            print("  " + ln)

    def _print_lane_group(title: str, lanes: dict[str, tuple[str, str, int]]) -> None:
        print(f"\n=== {title} ===")
        for lname, (host, devs, port) in lanes.items():
            dev_set = {int(x) for x in devs.split(",")}
            gpu_free = dev_set.isdisjoint(busy_map.get(host, set()))
            lease = _read_lane_lock(lname)
            if not gpu_free:
                lease_tag = f" (name={lease.get('name', '?')}, pid={lease.get('pid', '?')})" if lease else ""
                state = f"BUSY{lease_tag}"
            elif lease is not None:
                state = f"LOCKED(name={lease.get('name', '?')}, pid={lease.get('pid', '?')})"
            else:
                state = "FREE"
            print(f"  {lname:6s}: {host}:{devs:7s} ({len(dev_set)} GPU, port {port}) -> {state}")

    _print_lane_group("DDP Lanes (4-GPU x16)", DDP_LANES)
    _print_lane_group("Flex / Scout Lanes (7-GPU Overflow)", FLEX_LANES)

    q_counts = _count_queue_jobs()
    q_total = sum(q_counts.values())
    q_desc = ", ".join(f"{k}={v}" for k, v in sorted(q_counts.items())) if q_counts else "empty"
    print(
        f"\n=== Cluster Saturation: {total_busy}/{TOTAL_CLUSTER_GPUS} GPUs active "
        f"({100.0 * total_busy / TOTAL_CLUSTER_GPUS:.1f}%) | Queue: {q_total} ({q_desc}) ==="
    )
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    out = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    print(out)
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    if args.queue_cmd == "list":
        proc = _ssh(
            LOCK_HOST,
            f"if [ -d {shlex.quote(QUEUE_BASE)} ]; then "
            f"  find {shlex.quote(QUEUE_BASE)} -mindepth 2 -maxdepth 2 -name '*.json' ! -path '*/.claimed/*' | sort; "
            f"fi",
            check=False,
        )
        files = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not files:
            print("[queue] empty")
            return 0
        for p in files:
            print(f"  {p}")
        return 0

    if args.queue_cmd == "clear":
        target = args.target
        if target:
            _ssh(LOCK_HOST, f"rm -f {shlex.quote(QUEUE_BASE + '/' + target)}/*.json 2>/dev/null || true", check=False)
            print(f"[queue] cleared bucket={target}")
        else:
            _ssh(
                LOCK_HOST,
                f"find {shlex.quote(QUEUE_BASE)} -mindepth 2 -maxdepth 2 -name '*.json' ! -path '*/.claimed/*' -delete 2>/dev/null || true",
                check=False,
            )
            print("[queue] cleared all pending jobs")
        return 0

    return 1


def cmd_kill(args: argparse.Namespace) -> int:
    meta: dict[str, Any] | None = None
    lane = args.lane
    if lane:
        meta = _read_lane_lock(lane)
    elif args.name:
        meta_path = f"/data/shared/runs/unified/{args.name}/meta.json"
        proc = _ssh(LOCK_HOST, f"cat {shlex.quote(meta_path)} 2>/dev/null || true", check=False)
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout.strip())
                if isinstance(parsed, dict):
                    meta = parsed
                    lane = str(meta.get("lane", "")) or None
            except json.JSONDecodeError:
                meta = None
    if meta is None:
        if lane:
            _release_lane_lock(lane)
            print(f"[kill] no active lease on {lane}; ensured lock directory is cleared")
            return 0
        print("ERROR: run metadata / lane lease not found", file=sys.stderr)
        return 1

    host = str(meta.get("host", ""))
    pid = int(meta.get("pid", 0) or 0)
    run_name = str(meta.get("name", args.name or "?"))
    if host and pid > 0:
        _ssh(
            host,
            f"kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null || true; "
            f"sleep 2; "
            f"kill -KILL -- -{pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null || true",
            check=False,
        )
    if lane:
        _release_lane_lock(lane)
    print(f"[kill] terminated run={run_name} on {host} (pgid={pid}) and released lock={lane or '-'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO 3-Node Cluster Topology & Lease Manager (23 GPUs)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show live 3-node GPU status, all 7 lanes, and leases")
    p_st.set_defaults(func=cmd_status)

    p_sy = sub.add_parser("sync", help="Sync commit SHA to immutable NFS checkout")
    p_sy.add_argument("--ref", default="HEAD")
    p_sy.set_defaults(func=cmd_sync)

    p_qu = sub.add_parser("queue", help="Inspect or clear pending NFS queue entries")
    q_sub = p_qu.add_subparsers(dest="queue_cmd", required=True)
    q_sub.add_parser("list", help="List pending queued jobs")
    p_qc = q_sub.add_parser("clear", help="Clear pending queued jobs")
    p_qc.add_argument("--target", choices=QUEUE_BUCKETS, default=None)
    p_qu.set_defaults(func=cmd_queue)

    p_ki = sub.add_parser("kill", help="Terminate a remote process group and release its lane lock")
    g_ki = p_ki.add_mutually_exclusive_group(required=True)
    g_ki.add_argument("--lane", choices=tuple(ALL_LANES.keys()))
    g_ki.add_argument("--name")
    p_ki.set_defaults(func=cmd_kill)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
