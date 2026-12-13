#!/usr/bin/env python3
"""Unified 3-Node Cluster Orchestrator for NeDO (`gpu-130`, `gpu-131`, `gpu-133`).

Topology (23 healthy 48GB RTX 4090s — 100% addressable):
  4-GPU DDP Lanes (16 GPUs, PCIe x16):
    - lane0:  gpu-130:0,1,2,3  (port 29910)
    - lane1:  gpu-130:4,5,6,7  (port 29911)
    - lane2:  gpu-131:0,3,4,5  (port 29912)
    - lane3:  gpu-133:4,5,6,7  (port 29913)
  Flex / Scout Lanes (7 GPUs — eliminates idle eval-pool waste):
    - scout0: gpu-131:1,2,6    (port 29914, 3-GPU DDP scout/ablation lane)
    - scout1: gpu-133:1,2,3    (port 29915, 3-GPU DDP scout/ablation lane)
    - solo0:  gpu-133:0        (port 29916, 1-GPU latency / micro-ablation slot)

Subcommands:
  status  Live 3-node GPU utilization, all 7 lanes (23 GPUs), leases, and queue depth.
  sync    Push current commit to NFS mirror and print immutable checkout path.
  train   Sync SHA, atomically claim a free lane via NFS lock, and launch training
          in an isolated process group with zero-gap queue chaining on completion.
  queue   Manage persistent zero-gap NFS job queue (`add`, `list`, `clear`).
  bench   Sync SHA, pre-create NFS shard dirs (zero mkdir race), pick free unlocked
          GPUs dynamically, and run unified parallel benchmark.
  kill    Cleanly terminate a training run's process group and release its lane lock.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from nedod_protocol import (  # noqa: E402
    DEFAULT_CONTROL_URL,
    daemon_healthy,
    http_get_json,
    http_post_json,
)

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


def _candidate_lanes(lane_arg: str) -> list[str]:
    if lane_arg == "auto":
        return list(DDP_LANES.keys())
    if lane_arg == "auto-flex":
        return list(FLEX_LANES.keys())
    if lane_arg == "auto-all":
        return list(ALL_LANES.keys())
    return [lane_arg]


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


def _update_lane_lease_pid(
    lane: str, run_name: str, host: str, devs: str, pid: int, checkout: str, out_dir: str
) -> None:
    lock_dir = _lane_lock_dir(lane)
    lease_payload = json.dumps(
        {
            "lane": lane,
            "name": run_name,
            "host": host,
            "devs": devs,
            "pid": pid,
            "sha_dir": checkout,
            "out_dir": out_dir,
            "claimed_at": time.time(),
        },
        indent=2,
    )
    _ssh(
        LOCK_HOST,
        f"if [ -d {shlex.quote(lock_dir)} ]; then "
        f"cat > {shlex.quote(lock_dir + '/lease.json')} <<'LEOF'\n{lease_payload}\nLEOF\n"
        f"fi && "
        f"cat > {shlex.quote(out_dir + '/meta.json')} <<'MEOF'\n{lease_payload}\nMEOF",
        check=True,
    )


def _render_run_sh(
    *,
    lane: str,
    host: str,
    devs: str,
    port: int,
    checkout: str,
    out_dir: str,
    train_args: list[str],
    auto_bench: str | None = None,
    drain_queue: bool = True,
) -> str:
    lock_dir = _lane_lock_dir(lane)
    n_gpus = len(devs.split(","))
    extra = list(train_args)
    while extra and extra[0] == "--":
        extra = extra[1:]
    if auto_bench and "--auto-bench" not in extra:
        extra.extend(["--auto-bench", auto_bench])
    extra_str = " ".join(shlex.quote(a) for a in extra)

    if n_gpus > 1:
        launch_line = (
            f'"${{TRAIN_PYTHON[@]}}" -u -m torch.distributed.run --standalone '
            f"--nproc_per_node={n_gpus} --master_port={port} \\\n"
            f"  -m nedo.train.multiphysics.generalist \\\n"
            f"  --out {shlex.quote(out_dir)} \\\n"
            f"  {extra_str}"
        )
    else:
        launch_line = (
            f'"${{TRAIN_PYTHON[@]}}" -u -m nedo.train.multiphysics.generalist \\\n'
            f"  --out {shlex.quote(out_dir)} \\\n"
            f"  {extra_str}"
        )

    buckets_str = " ".join(shlex.quote(b) for b in _queue_search_buckets_for_lane(lane))
    drain_block = ""
    if drain_queue:
        drain_block = f"""  if [ "${{NEDO_SKIP_QUEUE_DRAIN:-0}}" != "1" ]; then
    NEXT_JSON=""
    CLAIMED_DIR="{QUEUE_BASE}/.claimed"
    mkdir -p "$CLAIMED_DIR"
    for BKT in {buckets_str}; do
      BKT_DIR="{QUEUE_BASE}/$BKT"
      [ -d "$BKT_DIR" ] || continue
      for CAND in "$BKT_DIR"/*.json; do
        [ -f "$CAND" ] || continue
        BASE="$(basename "$CAND")"
        if mv "$CAND" "$CLAIMED_DIR/$BASE" 2>/dev/null; then
          NEXT_JSON="$CLAIMED_DIR/$BASE"
          break 2
        fi
      done
    done
    if [ -n "$NEXT_JSON" ]; then
      echo "[queue] lane={lane} zero-gap chaining next job from $NEXT_JSON"
      if {REMOTE_PYTHON} - "$NEXT_JSON" {shlex.quote(lane)} {shlex.quote(host)} {shlex.quote(devs)} {port} {shlex.quote(lock_dir)} <<'QPY'
import json, os, runpy, subprocess, sys, time
next_json, lane, host, devs, port_s, lock_dir = sys.argv[1:7]
job = json.loads(open(next_json, encoding="utf-8").read())
name = str(job["name"])
checkout = str(job["checkout"])
extra = list(job.get("train_args", []))
out_dir = f"/data/shared/runs/unified/{{name}}"
os.makedirs(out_dir, exist_ok=True)
render = runpy.run_path(os.path.join(checkout, "scripts/cluster/submit.py"))["_render_run_sh"]
run_sh = render(lane=lane, host=host, devs=devs, port=int(port_s), checkout=checkout,
                out_dir=out_dir, train_args=extra, auto_bench=job.get("auto_bench"))
run_path = os.path.join(out_dir, "run.sh")
with open(run_path, "w", encoding="utf-8") as f:
    f.write(run_sh)
os.chmod(run_path, 0o755)
log_f = open(os.path.join(out_dir, "train.log"), "wb")
proc = subprocess.Popen(["bash", run_path], stdout=log_f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
pid = proc.pid
with open(os.path.join(out_dir, "train.pid"), "w", encoding="utf-8") as f:
    f.write(f"{{pid}}\\n")
lease = json.dumps({{"lane": lane, "name": name, "host": host, "devs": devs, "pid": pid, "sha_dir": checkout, "out_dir": out_dir, "claimed_at": time.time()}}, indent=2)
with open(os.path.join(lock_dir, "lease.json"), "w", encoding="utf-8") as f:
    f.write(lease + "\\n")
with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
    f.write(lease + "\\n")
print(f"[queue] launched {{name}} on {{lane}} (pgid={{pid}})")
QPY
      then
        return 0
      fi
    fi
  fi
"""

    finish = f"  touch {shlex.quote(out_dir + '/auto_bench/done')} || true\n" if auto_bench else ""
    local_cache_base = "/data/nedod" if host == "gpu-130" else "/data/local/nedod"
    return f"""#!/usr/bin/env bash
set -euo pipefail
cleanup() {{
{finish}{drain_block}  rm -rf {shlex.quote(lock_dir)}
}}
trap cleanup EXIT
cd {shlex.quote(checkout)}
export PYTHONPATH={shlex.quote(checkout + '/src')}
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
LOCAL_CACHE={shlex.quote(local_cache_base)}
mkdir -p "$LOCAL_CACHE/inductor_cache" "$LOCAL_CACHE/triton_cache" "$LOCAL_CACHE/warp_cache" 2>/dev/null || LOCAL_CACHE=/tmp/nedod_cache
mkdir -p "$LOCAL_CACHE/inductor_cache" "$LOCAL_CACHE/triton_cache" "$LOCAL_CACHE/warp_cache"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_CACHE/inductor_cache"
export TRITON_CACHE_DIR="$LOCAL_CACHE/triton_cache"
export WARP_CACHE_PATH="$LOCAL_CACHE/warp_cache"
export WARP_CACHE_DIR="$LOCAL_CACHE/warp_cache"
export CUDA_VISIBLE_DEVICES={devs}
TRAIN_PYTHON=({REMOTE_PYTHON})
if ! {REMOTE_PYTHON} -c "import tyro" 2>/dev/null; then
    # Older shared environments lack Tyro. Overlay the locked CLI version
    # for this job only, preserving the existing Torch and CUDA installation.
    UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
    if "$UV" run --offline --no-project --python {REMOTE_PYTHON} --with tyro==1.0.17 python -c "import tyro" 2>/dev/null; then
        TRAIN_PYTHON=("$UV" run --offline --no-project --python {REMOTE_PYTHON} --with tyro==1.0.17 python)
    else
        TRAIN_PYTHON=("$UV" run --no-project --python {REMOTE_PYTHON} --with tyro==1.0.17 python)
    fi
fi
{launch_line}
"""


def _evaluation_lane(exclude: str = "") -> str:
    # Submitter can reach both hosts. Training hosts need no SSH credentials.
    options = []
    for lane in ("scout0", "scout1"):
        if lane == exclude:
            continue
        host, devs, _ = FLEX_LANES[lane]
        try:
            free = set(map(int, devs.split(","))) - _busy_gpu_indices(host)
        except subprocess.SubprocessError:
            continue
        options.append((0 if _read_lane_lock(lane) is not None else len(free), lane))
    if not options:
        raise RuntimeError("No reachable evaluation host")
    return max(options)[1]


def cmd_screen(args: argparse.Namespace) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    lane = _evaluation_lane()
    host, devs, _ = FLEX_LANES[lane]
    out = f"/data/shared/runs/unified/screens/{args.name}"
    cmd = shlex.join([REMOTE_PYTHON, "-u", "scripts/cluster/autobench.py", "--mode", "screen", "--out", out,
                      "--devices", devs, "--lane-lock", _lane_lock_dir(lane), "--ckpt", args.ckpt,
                      "--scene", args.scene, "--k", str(args.k)])
    print(f"[screen] {host}:{devs} -> {out}/screen.json", flush=True)
    proc = _ssh(host, f"cd {shlex.quote(checkout)} && {cmd}", check=False)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    return proc.returncode


def _attach_auto_bench(out_dir: str, checkout: str, mode: str, *, exclude: str = "", retry: bool = False):
    lane = _evaluation_lane(exclude)
    host, devs, _ = FLEX_LANES[lane]
    events = out_dir + "/auto_bench"
    request = json.dumps({"checkout": checkout, "mode": mode, "host": host})
    setup = "" if retry else (
        f"mkdir -p {shlex.quote(str(Path(out_dir).parent))}; mkdir {shlex.quote(out_dir)}; "
        f"mkdir {shlex.quote(events)}; "
    )
    setup += (f"echo {shlex.quote(request)} > {shlex.quote(events + '/request.tmp')}; "
              f"mv {shlex.quote(events + '/request.tmp')} {shlex.quote(events + '/request.json')}; ")
    cmd = shlex.join([REMOTE_PYTHON, "-u", "scripts/cluster/autobench.py", "--mode", mode, "--out", out_dir,
                      "--devices", devs, "--lane-lock", _lane_lock_dir(lane)])
    _ssh(host, f"set -e; cd {shlex.quote(checkout)}; test -f scripts/cluster/autobench.py; "
               f"{setup}setsid {cmd} >> {shlex.quote(out_dir + '/auto_bench.log')} 2>&1 < /dev/null &")
    print(f"[auto-bench] {mode} on {host}:{devs} -> {out_dir}/auto_bench.log")


def cmd_retry_bench(args: argparse.Namespace) -> int:
    out_dir = f"/data/shared/runs/unified/{args.name}"
    req = json.loads(_ssh(LOCK_HOST, f"cat {shlex.quote(out_dir + '/auto_bench/request.json')}").stdout)
    _attach_auto_bench(out_dir, req["checkout"], req["mode"], retry=True)
    return 0


def _launch_on_claimed_lane(
    *,
    lane: str,
    run_name: str,
    checkout: str,
    train_args: list[str],
    auto_bench: str | None = None,
    watcher_attached: bool = False,
) -> int:
    host, devs, port = ALL_LANES[lane]
    out_dir = f"/data/shared/runs/unified/{run_name}"
    run_sh = _render_run_sh(
        lane=lane,
        host=host,
        devs=devs,
        port=port,
        checkout=checkout,
        out_dir=out_dir,
        train_args=train_args,
        auto_bench=auto_bench,
    )
    setup_cmd = (
        f"set -e; "
        f"mkdir -p {shlex.quote(out_dir)}; "
        f"cat > {shlex.quote(out_dir + '/run.sh')} <<'RUNEOF'\n{run_sh}RUNEOF\n"
        f"chmod +x {shlex.quote(out_dir + '/run.sh')}; "
        f"setsid bash {shlex.quote(out_dir + '/run.sh')} > {shlex.quote(out_dir + '/train.log')} 2>&1 < /dev/null & "
        f"PID=$!; echo $PID > {shlex.quote(out_dir + '/train.pid')}; echo $PID"
    )
    try:
        if auto_bench and not watcher_attached:
            _attach_auto_bench(out_dir, checkout, auto_bench, exclude=lane)
        pid = int(_ssh(host, setup_cmd, check=True).stdout.strip())
        _update_lane_lease_pid(lane, run_name, host, devs, pid, checkout, out_dir)
    except Exception:
        _release_lane_lock(lane)
        raise
    n_gpus = len(devs.split(","))
    print(
        f"[train] launched {run_name} on {lane} ({host}:{devs}, {n_gpus} GPU) "
        f"| pgid={pid} | sha_dir={checkout} | out={out_dir}", file=sys.stderr
    )

    return 0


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


def _locked_slots() -> set[str]:
    """Return all host:gpu slots currently covered by an active lane lock."""
    locked: set[str] = set()
    for lname, (host, devs, _port) in ALL_LANES.items():
        if _read_lane_lock(lname) is not None:
            for d in devs.split(","):
                locked.add(f"{host}:{d}")
    return locked


def _select_free_bench_slots(*, all_free: bool = False, include_latency_slot: bool = False, max_slots: int = 13) -> list[str]:
    """Probe live GPU status and lane locks to select free unlocked GPUs for parallel bench."""
    busy_slots: set[str] = _locked_slots()
    for host in HOSTS:
        try:
            for idx in _busy_gpu_indices(host):
                busy_slots.add(f"{host}:{idx}")
        except Exception:
            for idx in range(HOST_GPU_COUNTS[host]):
                busy_slots.add(f"{host}:{idx}")

    pool_order = list(ALL_CLUSTER_SLOTS) if all_free else list(DEFAULT_EVAL_SLOTS)
    if not include_latency_slot:
        pool_order = [s for s in pool_order if s != LATENCY_SLOT]
    free = [s for s in pool_order if s not in busy_slots]
    if not all_free and len(free) < len(DEFAULT_EVAL_SLOTS):
        # Automatically spill over to free unlocked GPUs if scout lanes occupy eval GPUs
        for s in ALL_CLUSTER_SLOTS:
            if s == LATENCY_SLOT and not include_latency_slot:
                continue
            if s not in busy_slots and s not in free:
                free.append(s)
                if len(free) >= len(DEFAULT_EVAL_SLOTS):
                    break
    return free[:max_slots]


def _print_daemon_status(st: dict[str, Any]) -> None:
    nodes = st.get("nodes", {})
    legacy_locks = st.get("legacy_lane_locks", {})
    leases = st.get("leases", [])
    workers = st.get("workers", [])
    total_busy = 0
    busy_map: dict[str, set[int]] = {}
    for host in HOSTS:
        ndata = nodes.get(host)
        if not ndata or ndata.get("stale"):
            print(f"=== {host} (STALE/OFFLINE) ===")
            busy_map[host] = set(range(HOST_GPU_COUNTS[host]))
            total_busy += HOST_GPU_COUNTS[host]
            continue
        gpus = ndata.get("gpus", [])
        ext_busy = {int(g["index"]) for g in gpus if g.get("external_busy")}
        busy_map[host] = ext_busy
        total_busy += len(ext_busy)
        print(f"=== {host} (ext_busy={sorted(ext_busy)}, age={ndata.get('age_s', 0)}s) ===")
        for g in gpus:
            w_tag = f" [warm={len(g.get('worker_pids', []))}]" if g.get("worker_pids") else ""
            print(
                f"  {g['index']}, x{g['pcie_width']:2d}, {g['util_pct']:4.0f} %, "
                f"{g['mem_used_mib']:5d} MiB, {g['power_w']:5.1f} W{w_tag}"
            )

    def _print_lane_group(title: str, lanes: dict[str, tuple[str, str, int]]) -> None:
        print(f"\n=== {title} ===")
        for lname, (host, devs, port) in lanes.items():
            dev_set = {int(x) for x in devs.split(",")}
            gpu_free = dev_set.isdisjoint(busy_map.get(host, set()))
            lease = legacy_locks.get(lname)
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

    if leases:
        print("\n=== Fine-Grained Daemon GPU Leases ===")
        for ls in leases:
            max_s = int(ls.get("max_slots") or 1)
            slot_tag = f" [slot {ls.get('slot_idx', 0)}/{max_s}]" if max_s > 1 else ""
            print(
                f"  {ls['lease_id']}: {ls['host']}:{ls['devs']} ({ls['n_gpus']} GPU{slot_tag}) "
                f"name={ls['name']} pid={ls.get('pid') or '-'}"
            )

    q_counts = st.get("legacy_queue", {})
    q_total = sum(q_counts.values())
    q_desc = ", ".join(f"{k}={v}" for k, v in sorted(q_counts.items())) if q_counts else "empty"
    n_run_w = sum(1 for w in workers if w.get("state") == "running")
    n_warm_w = sum(1 for w in workers if w.get("checkout_dir"))
    cache = st.get("cache", {})
    vm = st.get("vm", {})
    vm_str = (
        f" | VM 1h: {vm.get('fleet_util_1h_pct', '?')}% util / {vm.get('fleet_power_1h_w', '?')}W"
        if vm
        else ""
    )
    print(
        f"\n=== Cluster Saturation: {total_busy}/{TOTAL_CLUSTER_GPUS} GPUs active "
        f"({100.0 * total_busy / TOTAL_CLUSTER_GPUS:.1f}%) | Queue: {q_total} ({q_desc}) ==="
    )
    print(
        f"=== nedod Control Plane: {len(workers)} slots ({n_warm_w} warm, {n_run_w} running) | "
        f"Pending eval: {st.get('pending_eval_tasks', 0)} | "
        f"Eval cache: {cache.get('entries', 0)} scenes ({cache.get('total_hits', 0)} hits){vm_str} ==="
    )


def cmd_status(args: argparse.Namespace) -> int:
    if not getattr(args, "ssh", False) and os.environ.get("NEDOD_DISABLE") != "1" and daemon_healthy(DEFAULT_CONTROL_URL):
        try:
            st = http_get_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/status", timeout=2.0)
            nodes = st.get("nodes", {})
            if st.get("ok") and any(not v.get("stale") for v in nodes.values()):
                _print_daemon_status(st)
                return 0
        except Exception:
            pass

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
    print(f"\n=== Cluster Saturation: {total_busy}/{TOTAL_CLUSTER_GPUS} GPUs active ({100.0 * total_busy / TOTAL_CLUSTER_GPUS:.1f}%) | Queue: {q_total} ({q_desc}) ===")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    out = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    print(out)
    return 0


def _check_training(args: argparse.Namespace) -> None:
    if __name__ == "__main__":
        from preflight import check, valid_name
    else:
        from scripts.cluster.preflight import check, valid_name

    valid_name(args.name)
    while args.train_args[:1] == ["--"]:
        args.train_args = args.train_args[1:]
    if "--network-config" in args.train_args:
        raise ValueError("Use --network-config only with just preflight")
    args.preflight = check(args.train_args, args.auto_bench, allow_eager=os.environ.get("NEDO_ALLOW_EAGER") == "1")


def _reserve_training(args, checkout: str) -> None:
    pool = getattr(args, "lane", None) or args.target
    size = len(ALL_LANES[pool][1].split(",")) if pool in ALL_LANES else (4 if pool in ("auto", "any-4gpu") else pool)
    req = dict(args.preflight, world_size=size, replicate=os.environ.get("NEDO_REPLICATE", ""))
    # Run the transaction at one host on shared storage. Never re-use a
    # reservation after an ambiguous SSH failure.
    program = (
        "from pathlib import Path; import json,sys; from preflight import reserve_training; "
        "req=json.loads(sys.argv[2]); req['sha']=Path('../../.nedo_sha').read_text().strip(); "
        "print(reserve_training(Path('/data/shared/runs/unified'),sys.argv[1],req))"
    )
    cmd = shlex.join([REMOTE_PYTHON, "-c", program, args.name, json.dumps(req)])
    proc = _ssh(LOCK_HOST, f"cd {shlex.quote(checkout)}/scripts/cluster && {cmd}", check=False)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "training reservation failed")
    print(f"[preflight] {args.preflight['engine']} key={proc.stdout.strip()}")


def _slot_cpu_affinity(gpu_idx: int, slot_idx: int, *, cores_per_slot: int = 4) -> str:
    """Return a NUMA-local physical CPU core slice for `(gpu_idx, slot_idx)` on 2-socket 64-core Xeon nodes."""
    numa_base = 0 if int(gpu_idx) < 4 else 32
    gpu_local = int(gpu_idx) % 4
    # Stride slots across the 32 physical cores of the GPU's local NUMA socket without cross-NUMA traffic.
    offset = ((gpu_local * 8) + (int(slot_idx) * cores_per_slot)) % 32
    lo = numa_base + offset
    hi = min(numa_base + 31, lo + cores_per_slot - 1)
    return f"{lo}-{hi}"


def _render_single_gpu_run_sh(
    *,
    lease_id: str,
    host: str,
    devs: str,
    checkout: str,
    out_dir: str,
    extra: list[str],
    slot_idx: int = 0,
    max_slots: int = 1,
    use_mps: bool = False,
) -> str:
    extra_str = " ".join(shlex.quote(a) for a in extra)
    local_cache_base = "/data/nedod" if host == "gpu-130" else "/data/local/nedod"
    lan_release_url = "http://172.31.0.130:8765/v1/leases/release"
    gpu_int = int(devs.split(",")[0]) if devs.split(",")[0].isdigit() else 0
    pin_range = _slot_cpu_affinity(gpu_int, slot_idx) if max_slots > 1 else ""

    mps_setup = ""
    mps_cleanup = ""
    cuda_dev_line = f"export CUDA_VISIBLE_DEVICES={devs}"
    if use_mps:
        mps_base = f"/tmp/nedo-mps-gpu{gpu_int}"
        mps_setup = f"""MPS_BASE={shlex.quote(mps_base)}
MPS_PIPE="$MPS_BASE/pipe"
MPS_LOG="$MPS_BASE/log"
MPS_CLIENTS="$MPS_BASE/clients"
MPS_LOCK="$MPS_BASE.lock"
mkdir -p "$MPS_PIPE" "$MPS_LOG" "$MPS_CLIENTS"
(
  flock -x 9
  touch "$MPS_CLIENTS/{lease_id}"
  if [ ! -S "$MPS_PIPE/control" ] || ! CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG" \\
       nvidia-cuda-mps-control <<< "get_server_list" >/dev/null 2>&1; then
    CUDA_VISIBLE_DEVICES={gpu_int} CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG" \\
      nvidia-cuda-mps-control -d
    sleep 0.5
  fi
) 9>"$MPS_LOCK"
export CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE"
export CUDA_MPS_LOG_DIRECTORY="$MPS_LOG"
"""
        mps_cleanup = f"""  (
    flock -x 9
    rm -f "$MPS_CLIENTS/{lease_id}"
    if [ -z "$(ls -A "$MPS_CLIENTS" 2>/dev/null || true)" ]; then
      CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG" \\
        nvidia-cuda-mps-control <<< "quit" >/dev/null 2>&1 || true
    fi
  ) 9>"$MPS_LOCK" || true
"""
        # Per-GPU MPS server exposes only its bound GPU as logical device 0 to clients.
        cuda_dev_line = "export CUDA_VISIBLE_DEVICES=0"

    taskset_prefix = (
        f"if command -v taskset >/dev/null 2>&1; then CMD_PREFIX=(taskset -c {pin_range}); else CMD_PREFIX=(); fi\n"
        if pin_range
        else "CMD_PREFIX=()\n"
    )
    thread_caps = (
        "export OMP_NUM_THREADS=4\n"
        "export MKL_NUM_THREADS=4\n"
        "export OPENBLAS_NUM_THREADS=4\n"
        "export NUMEXPR_NUM_THREADS=4\n"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
_CLEANED=0
cleanup() {{
  if [ "$_CLEANED" -eq 1 ]; then return; fi
  _CLEANED=1
{mps_cleanup}  curl -s -X POST -H 'Content-Type: application/json' -d '{{"lease_id":"{lease_id}"}}' {shlex.quote(lan_release_url)} >/dev/null 2>&1 || true
}}
trap cleanup EXIT INT TERM
cd {shlex.quote(checkout)}
export PYTHONPATH={shlex.quote(checkout + '/src')}
{thread_caps}export TORCHINDUCTOR_FX_GRAPH_CACHE=1
LOCAL_CACHE={shlex.quote(local_cache_base)}
mkdir -p "$LOCAL_CACHE/inductor_cache" "$LOCAL_CACHE/triton_cache" "$LOCAL_CACHE/warp_cache" 2>/dev/null || LOCAL_CACHE=/tmp/nedod_cache
mkdir -p "$LOCAL_CACHE/inductor_cache" "$LOCAL_CACHE/triton_cache" "$LOCAL_CACHE/warp_cache"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_CACHE/inductor_cache"
export TRITON_CACHE_DIR="$LOCAL_CACHE/triton_cache"
export WARP_CACHE_PATH="$LOCAL_CACHE/warp_cache"
export WARP_CACHE_DIR="$LOCAL_CACHE/warp_cache"
{mps_setup}{cuda_dev_line}
{taskset_prefix}"${{CMD_PREFIX[@]}}" {REMOTE_PYTHON} -u -m nedo.train.multiphysics.generalist --out {shlex.quote(out_dir)} {extra_str}
"""


def _launch_single_gpu_via_daemon(args: argparse.Namespace, checkout: str) -> int:
    """Claim a single free (or colocated shared) GPU slot from `nedod` and launch 1-GPU training."""
    out_dir = f"/data/shared/runs/unified/{args.name}"
    slots_per_gpu = max(1, int(getattr(args, "slots_per_gpu", 1) or 1))
    placement = str(getattr(args, "placement", "pack" if slots_per_gpu > 1 else "spread"))
    use_mps = bool(getattr(args, "mps", False))
    vram_mib = int(getattr(args, "vram_mib", 0) or 0)
    if vram_mib <= 0 and slots_per_gpu > 1:
        vram_mib = 10500
    claim_req: dict[str, Any] = {
        "name": args.name,
        "n_gpus": 1,
        "checkout_dir": checkout,
        "out_dir": out_dir,
        "include_latency_slot": False,
        "slots_per_gpu": slots_per_gpu,
        "placement": placement,
        "vram_mib_req": vram_mib,
        "lease_kind": "train",
    }
    if getattr(args, "host", None):
        claim_req["host"] = str(args.host)
    lease = http_post_json(
        f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/leases/claim",
        claim_req,
        timeout=5.0,
    )
    if not lease.get("ok"):
        print(f"ERROR: {lease.get('error', 'no free 1-GPU slot')}", file=sys.stderr)
        return 1
    lease_id = str(lease["lease_id"])
    host = str(lease["host"])
    devs = str(lease["devs"])
    slot_idx = int(lease.get("slot_idx", 0))
    max_slots = int(lease.get("max_slots", slots_per_gpu))
    try:
        _reserve_training(args, checkout)
    except Exception:
        http_post_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/leases/release", {"lease_id": lease_id}, timeout=5.0)
        raise

    extra = list(args.train_args)
    while extra and extra[0] == "--":
        extra = extra[1:]
    if args.auto_bench and "--auto-bench" not in extra:
        extra.extend(["--auto-bench", args.auto_bench])
    run_sh = _render_single_gpu_run_sh(
        lease_id=lease_id,
        host=host,
        devs=devs,
        checkout=checkout,
        out_dir=out_dir,
        extra=extra,
        slot_idx=slot_idx,
        max_slots=max_slots,
        use_mps=use_mps,
    )
    _ssh(
        host,
        f"mkdir -p {shlex.quote(out_dir)} && cat > {shlex.quote(out_dir + '/run.sh')} <<'EOF'\n{run_sh}\nEOF\n"
        f"chmod +x {shlex.quote(out_dir + '/run.sh')}",
    )
    launch = _ssh(
        host,
        f"setsid bash {shlex.quote(out_dir + '/run.sh')} > {shlex.quote(out_dir + '/train.log')} 2>&1 < /dev/null & "
        f"PID=$!; echo $PID > {shlex.quote(out_dir + '/train.pid')}; echo $PID",
    )
    pid = int(launch.stdout.strip().splitlines()[-1])
    meta_payload = json.dumps(
        {
            "lease_id": lease_id,
            "name": args.name,
            "host": host,
            "devs": devs,
            "slot_idx": slot_idx,
            "max_slots": max_slots,
            "use_mps": use_mps,
            "pid": pid,
            "sha_dir": checkout,
            "out_dir": out_dir,
            "claimed_at": time.time(),
        },
        indent=2,
    )
    _ssh(
        host,
        f"cat > {shlex.quote(out_dir + '/meta.json')} <<'MEOF'\n{meta_payload}\nMEOF",
        check=False,
    )
    try:
        http_post_json(
            f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/leases/update_pid",
            {"lease_id": lease_id, "pid": pid},
            timeout=3.0,
        )
    except Exception:
        pass
    slot_desc = f" slot={slot_idx}/{max_slots}" if max_slots > 1 else ""
    mps_desc = " mps=on" if use_mps else ""
    print(f"[train-1gpu] launched name={args.name} lease={lease_id} on {host}:{devs}{slot_desc}{mps_desc} (pgid={pid})")
    print(f"[train-1gpu] checkout={checkout} | log={out_dir}/train.log")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    _check_training(args)
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    if args.lane == "auto-1gpu":
        if daemon_healthy(DEFAULT_CONTROL_URL):
            return _launch_single_gpu_via_daemon(args, checkout)
        print("ERROR: --lane auto-1gpu requires nedod control plane (run 'just daemon-deploy')", file=sys.stderr)
        return 1
    candidates = _candidate_lanes(args.lane)
    chosen: str | None = None
    for lname in candidates:
        if _try_claim_lane(lname, args.name, checkout):
            chosen = lname
            break
    if chosen is None:
        if args.lane in ("auto", "auto-flex", "auto-all"):
            print(f"ERROR: no free unlocked lane available for --lane {args.lane}", file=sys.stderr)
        else:
            print(f"ERROR: {args.lane} is busy or locked by another run", file=sys.stderr)
        return 1

    try:
        _reserve_training(args, checkout)
    except Exception:
        _release_lane_lock(chosen)
        raise
    return _launch_on_claimed_lane(
        lane=chosen,
        run_name=args.name,
        checkout=checkout,
        train_args=list(args.train_args),
        auto_bench=args.auto_bench,
    )


def kick_queue() -> None:
    """A lane can become free without a training EXIT (e.g. a sweep finished)."""
    if os.environ.get("NEDOD_DISABLE") != "1" and daemon_healthy(DEFAULT_CONTROL_URL):
        try:
            st = http_get_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/status", timeout=1.5)
            if st.get("ok") and not st.get("legacy_queue"):
                return
        except Exception:
            pass
    counts = _count_queue_jobs()
    for lane in (*DDP_LANES, "scout0", "scout1"):
        buckets = [b for b in _queue_search_buckets_for_lane(lane) if counts.get(b, 0)]
        if not buckets or not _try_claim_lane(lane, "queue-handoff", ""):
            continue
        # Same atomic move as the training EXIT handler. One winner even when
        # multiple sweep completions try to wake the same job.
        queued = " ".join(f"{QUEUE_BASE}/{b}/*.json" for b in buckets)
        fetch = f"""set -e
mkdir -p {QUEUE_BASE}/.claimed
for src in {queued}; do
  [ -f "$src" ] || continue
  dest="{QUEUE_BASE}/.claimed/${{src##*/}}"
  if mv "$src" "$dest" 2>/dev/null; then cat "$dest"; break; fi
done"""
        try:
            body = _ssh(LOCK_HOST,fetch).stdout.strip()
            if not body:
                _release_lane_lock(lane)
                continue
            job = json.loads(body)
            if job.get("target") in counts:
                counts[job["target"]] -= 1
        except Exception:
            _release_lane_lock(lane)
            raise
        _launch_on_claimed_lane(lane=lane,run_name=job["name"],checkout=job["checkout"],
                                train_args=job["train_args"],auto_bench=job.get("auto_bench"),watcher_attached=True)


def cmd_queue(args: argparse.Namespace) -> int:
    if args.queue_cmd == "add":
        _check_training(args)
        checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
        extra = list(args.train_args)

        _reserve_training(args, checkout)
        # Optional immediate dispatch if a matching lane is already free
        if not args.enqueue_only:
            if args.target == "any-4gpu":
                cands = list(DDP_LANES.keys())
            elif args.target == "any-flex":
                cands = list(FLEX_LANES.keys())
            elif args.target == "any":
                cands = list(ALL_LANES.keys())
            else:
                cands = [args.target]
            for lname in cands:
                if _try_claim_lane(lname, args.name, checkout):
                    return _launch_on_claimed_lane(
                        lane=lname,
                        run_name=args.name,
                        checkout=checkout,
                        train_args=extra,
                        auto_bench=args.auto_bench,
                    )

        ts_ms = int(time.time() * 1000)
        bkt_dir = f"{QUEUE_BASE}/{args.target}"
        entry_path = f"{bkt_dir}/{ts_ms}_{args.name}.json"
        if args.auto_bench:
            _attach_auto_bench(f"/data/shared/runs/unified/{args.name}", checkout, args.auto_bench, exclude=args.target)
            # Older jobs already draining a lane forward only train_args.
            extra.extend(["--auto-bench", args.auto_bench])
        payload = json.dumps(
            {
                "name": args.name,
                "target": args.target,
                "checkout": checkout,
                "train_args": extra,
                "auto_bench": args.auto_bench,
                "enqueued_at": time.time(),
            },
            indent=2,
        )
        _ssh(
            LOCK_HOST,
            f"set -e; mkdir -p {shlex.quote(bkt_dir)}; cat > {shlex.quote(entry_path + '.tmp')} <<'QEOF'\n{payload}\nQEOF\n"
            f"mv {shlex.quote(entry_path + '.tmp')} {shlex.quote(entry_path)}",
            check=True,
        )
        if not args.enqueue_only:
            kick_queue()
        print(f"[queue] enqueued {args.name} -> {entry_path} (sha_dir={checkout})")
        return 0

    if args.queue_cmd == "dispatch":
        kick_queue()
        return 0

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
    lease_id = str(meta.get("lease_id", "") or "")
    if lease_id and os.environ.get("NEDOD_DISABLE") != "1" and daemon_healthy(DEFAULT_CONTROL_URL):
        try:
            http_post_json(
                f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/leases/release",
                {"lease_id": lease_id},
                timeout=3.0,
            )
        except Exception:
            pass
    print(f"[kill] terminated run={run_name} on {host} (pgid={pid}) and released lock={lane or lease_id or '-'}")
    return 0


def _submit_and_wait_daemon_bench(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    t0 = time.perf_counter()
    job = http_post_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/bench/submit", payload, timeout=30.0)
    job_id = str(job["job_id"])
    tot = int(job["total_scenes"])
    cached = int(job["cached_scenes"])
    print(
        f"[nedod-bench] job={job_id} profile={payload['profile']} stage={payload.get('stage', 'default')} "
        f"scenes={tot} cache_hits={cached}/{tot} queued={tot - cached} git_sha={job.get('git_sha')}",
        flush=True,
    )

    last_state: tuple[int, int, int] | None = None
    while job.get("status") not in ("completed", "failed"):
        done = int(job.get("completed_scenes", 0))
        cached_now = int(job.get("cached_scenes", 0))
        running = sum(1 for t in job.get("tasks", []) if t.get("status") == "running")
        cur_state = (cached_now, done, running)
        if cur_state != last_state:
            print(
                f"[nedod-bench] {job_id}: cached={cached_now} done={done}/{tot - cached_now} "
                f"running={running} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
            last_state = cur_state
        time.sleep(1.0)
        job = http_get_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/bench/{job_id}", timeout=10.0)

    if job.get("status") != "completed":
        print(f"[nedod-bench] FAILED: {job.get('error')}", file=sys.stderr)
        return 1, job

    wall = job.get("wall_s", round(time.perf_counter() - t0, 2))
    print(
        f"[nedod-bench] COMPLETED in {wall}s (cached={job.get('cached_scenes')}/{tot}) "
        f"| report={job.get('report_path')}",
        flush=True,
    )
    summary = job.get("summary") or {}
    reps = summary.get("reports", {})
    for sname, rep in reps.items():
        gate = "PASS" if rep.get("stage1_pass") else "FAIL"
        print(
            f"  [{sname}] K={summary.get('primary_k')} Gate={gate} "
            f"T0={'P' if rep.get('tier0_pass') else 'F'} "
            f"IPC0={'P' if rep.get('ipc_zero_pen_pass') else 'F'} "
            f"NonFrz={'P' if rep.get('non_freeze_pass') else 'F'} "
            f"vs_pcg={rep.get('ratios_vs_pcg')}",
            flush=True,
        )
    return 0, job


def _run_bench_via_daemon(args: argparse.Namespace, checkout: str, out_dir: str) -> int:
    # Delegate profile resolution to `nedod` so the CLI avoids importing `torch` locally (~2.5s saved).
    if getattr(args, "funnel", False):
        # Stage-0 fast screener (~10-20s): K=30, stage=1 (Protocol A + Tier-0 canaries only).
        s0_payload = {
            "name": f"{args.name}_s0",
            "profile": args.profile,
            "stage": 1,
            "ks": [30],
            "checkout_dir": checkout,
            "ckpt": args.ckpt,
            "out_dir": f"{out_dir}_s0",
            "no_cache": bool(getattr(args, "no_cache", False)),
            "no_ledger": True,
        }
        rc0, job0 = _submit_and_wait_daemon_bench(s0_payload)
        if rc0 != 0:
            return rc0
        reps0 = (job0.get("summary") or {}).get("reports", {})
        rep0 = reps0.get(s0_payload["name"]) or (next(iter(reps0.values())) if reps0 else {})
        if not rep0.get("stage1_pass", False):
            print(
                f"[nedod-funnel] PRUNED at Stage-0 screen (tier0={rep0.get('tier0_pass')}, "
                f"ipc0={rep0.get('ipc_zero_pen_pass')}, nonfrz={rep0.get('non_freeze_pass')}); "
                "skipping full Stage-2 rollout!",
                flush=True,
            )
            return 0
        print("[nedod-funnel] Stage-0 PASS -> promoting to full Stage-2 (K=15,30 Protocol A+B)...", flush=True)

    payload = {
        "name": args.name,
        "profile": args.profile,
        "checkout_dir": checkout,
        "ckpt": args.ckpt,
        "out_dir": out_dir,
        "no_cache": bool(getattr(args, "no_cache", False)),
        "no_ledger": bool(getattr(args, "no_ledger", False)),
    }
    rc, _job = _submit_and_wait_daemon_bench(payload)
    return rc


def cmd_leaderboard(args: argparse.Namespace) -> int:
    if not daemon_healthy(DEFAULT_CONTROL_URL):
        print("ERROR: nedod control plane not reachable (run 'just daemon-deploy')", file=sys.stderr)
        return 1
    q = f"?limit={int(args.limit)}" + (f"&profile={args.profile}" if args.profile else "")
    res = http_get_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/leaderboard{q}", timeout=3.0)
    entries = res.get("entries", [])
    print(f"=== nedod Live Leaderboard ({len(entries)} completed runs) ===")
    for e in entries:
        gate = "PASS" if e.get("stage1_pass") else ("FAIL" if e.get("stage1_pass") is False else "?")
        pcg = e.get("ratios_vs_pcg") or {}
        pcg_s = " ".join(f"{k[:4]}={v:.2e}" for k, v in list(pcg.items())[:4]) if isinstance(pcg, dict) else ""
        print(
            f"  {str(e.get('name'))[:30]:30s} | {str(e.get('profile')):8s} | {str(e.get('git_sha'))[:8]:8s} | "
            f"{gate:4s} | cache={e.get('cached_scenes',0):2d}/{e.get('total_scenes',0):2d} | "
            f"{float(e.get('wall_s') or 0):6.1f}s | {pcg_s}"
        )
    return 0


def _resolve_or_sync_checkout(ref: str, *, use_daemon: bool) -> str:
    """Fast-path: if `nedod` confirms immutable checkout already exists on NFS, skip SSH sync."""
    if use_daemon:
        try:
            full_sha = subprocess.check_output(
                ["bash", str(SYNC_SCRIPT), "--resolve-only", ref], text=True
            ).strip()
            short_sha = full_sha[:10]
            chk = http_get_json(f"{DEFAULT_CONTROL_URL.rstrip('/')}/v1/checkout/{short_sha}", timeout=2.0)
            if chk.get("exists") and chk.get("path"):
                return str(chk["path"])
        except Exception:
            pass
    return subprocess.check_output(["bash", str(SYNC_SCRIPT), ref], text=True).strip()


def cmd_bench(args: argparse.Namespace) -> int:
    out_dir = args.out or f"/data/shared/runs/unified/bench/{args.name}_{args.profile}"

    use_daemon = (
        not getattr(args, "no_daemon", False)
        and not args.build_baselines
        and not getattr(args, "pool", None)
        and os.environ.get("NEDOD_DISABLE") != "1"
        and daemon_healthy(DEFAULT_CONTROL_URL)
    )
    checkout = _resolve_or_sync_checkout(args.ref, use_daemon=use_daemon)
    if use_daemon:
        return _run_bench_via_daemon(args, checkout, out_dir)

    # Pre-create NFS shard directory once before parallel SSH workers launch (prevents NFS mkdir races).
    _ssh(LOCK_HOST, f"mkdir -p {shlex.quote(out_dir + '/shards')}", check=True)

    pool_str = getattr(args, "pool", None)
    if not pool_str:
        all_free = bool(getattr(args, "all_free", False))
        include_lat = bool(getattr(args, "include_latency_slot", False))
        free_slots = _select_free_bench_slots(all_free=all_free, include_latency_slot=include_lat)
        if not free_slots:
            print("ERROR: no free unlocked GPUs available for benchmark", file=sys.stderr)
            return 1
        pool_str = ",".join(free_slots)
        print(f"[bench] pre-created {out_dir}/shards | dynamic pool ({len(free_slots)} GPUs): {pool_str}", flush=True)

    bench_args = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "bench.py"),
        "--cluster",
        "--checkout-dir",
        checkout,
        "--profile",
        args.profile,
        "--name",
        args.name,
        "--out",
        out_dir,
        "--pool",
        pool_str,
    ]
    if args.ckpt:
        bench_args.extend(["--ckpt", args.ckpt])
    if args.build_baselines:
        bench_args.append("--build-baselines")
    return subprocess.call(bench_args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO 3-Node Cluster Orchestrator (23-GPU Saturated)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show live 3-node GPU, all 7 lanes, leases, and queue")
    p_st.add_argument("--ssh", action="store_true", help="Bypass nedod HTTP daemon and probe via SSH")
    p_st.set_defaults(func=cmd_status)

    p_sy = sub.add_parser("sync", help="Sync commit SHA to immutable NFS checkout")
    p_sy.add_argument("--ref", default="HEAD")
    p_sy.set_defaults(func=cmd_sync)

    p_screen = sub.add_parser("screen", help="Single-scene diagnostic on one evaluation GPU, no ledger")
    p_screen.add_argument("--name", required=True)
    p_screen.add_argument("--ckpt", required=True)
    p_screen.add_argument("--scene", default="extreme_stiff_1e8_coupled")
    p_screen.add_argument("--k", type=int, default=30)
    p_screen.add_argument("--ref", default="HEAD")
    p_screen.set_defaults(func=cmd_screen)

    p_retry = sub.add_parser("retry-bench", help="Resume a stopped auto-bench worker on its original SHA")
    p_retry.add_argument("--name", required=True)
    p_retry.set_defaults(func=cmd_retry_bench)

    p_tr = sub.add_parser("train", help="Launch training on a free 4-GPU DDP, flex/scout, or 1-GPU slot")
    p_tr.add_argument("--name", required=True)
    p_tr.add_argument("--lane", choices=("auto", "auto-flex", "auto-all", "auto-1gpu", *ALL_LANES.keys()), default="auto")
    p_tr.add_argument("--ref", default="HEAD")
    p_tr.add_argument("--auto-bench", choices=("fast", "standard", "funnel"), default=None)
    p_tr.add_argument(
        "--slots-per-gpu",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="Concurrent 1-GPU training slots per physical GPU (--lane auto-1gpu only; default 1 = exclusive)",
    )
    p_tr.add_argument(
        "--placement",
        choices=("pack", "spread"),
        default="pack",
        help="Multi-slot GPU placement policy: pack onto shared training GPUs first or spread across empty GPUs",
    )
    p_tr.add_argument(
        "--vram-mib",
        type=int,
        default=0,
        help="VRAM admission reservation per slot in MiB (defaults to 10500 when --slots-per-gpu > 1)",
    )
    p_tr.add_argument("--host", default=None, help="Optional target host for --lane auto-1gpu")
    p_tr.add_argument(
        "--mps",
        action="store_true",
        help="Run colocated 1-GPU training under an isolated per-GPU user-space CUDA MPS daemon",
    )
    p_tr.add_argument("train_args", nargs=argparse.REMAINDER)
    p_tr.set_defaults(func=cmd_train)

    p_qu = sub.add_parser("queue", help="Manage persistent zero-gap NFS job queue")
    q_sub = p_qu.add_subparsers(dest="queue_cmd", required=True)
    p_qa = q_sub.add_parser("add", help="Enqueue a training run (or launch immediately if a lane is free)")
    p_qa.add_argument("--name", required=True)
    p_qa.add_argument("--target", choices=QUEUE_BUCKETS, default="any-4gpu")
    p_qa.add_argument("--ref", default="HEAD")
    p_qa.add_argument("--auto-bench", choices=("fast", "standard", "funnel"), default=None)
    p_qa.add_argument("--enqueue-only", action="store_true", help="Always enqueue instead of dispatching immediately")
    p_qa.add_argument("train_args", nargs=argparse.REMAINDER)
    q_sub.add_parser("dispatch", help="Resume pending training after a non-training slot release")
    q_sub.add_parser("list", help="List pending queued jobs")
    p_qc = q_sub.add_parser("clear", help="Clear pending queued jobs")
    p_qc.add_argument("--target", choices=QUEUE_BUCKETS, default=None)
    p_qu.set_defaults(func=cmd_queue)

    p_ki = sub.add_parser("kill", help="Terminate a training process group and release its lane lock")
    g_ki = p_ki.add_mutually_exclusive_group(required=True)
    g_ki.add_argument("--lane", choices=tuple(ALL_LANES.keys()))
    g_ki.add_argument("--name")
    p_ki.set_defaults(func=cmd_kill)

    p_be = sub.add_parser("bench", help="Run unified parallel benchmark on free unlocked cluster GPUs")
    p_be.add_argument("--name", required=True)
    p_be.add_argument("--ckpt", default=None)
    p_be.add_argument(
        "--profile",
        choices=("fast", "standard", "full", "extended", "tier1_extra", "manip", "scale", "all"),
        default="standard",
    )
    p_be.add_argument("--build-baselines", action="store_true")
    p_be.add_argument("--out", default=None)
    p_be.add_argument("--ref", default="HEAD")
    p_be.add_argument("--pool", default=None, help="Explicit comma-separated host:gpu pool (default: dynamic free GPUs)")
    p_be.add_argument("--all-free", action="store_true", help="Fan out across up to 13 free GPUs cluster-wide")
    p_be.add_argument("--include-latency-slot", action="store_true", help="Allow bench to also use gpu-133:0")
    p_be.add_argument("--no-daemon", action="store_true", help="Bypass nedod warm pool and use legacy SSH fan-out")
    p_be.add_argument("--no-cache", action="store_true", help="Skip content-addressed eval cache lookup")
    p_be.add_argument("--no-ledger", action="store_true", help="Skip appending to cluster experiments.jsonl")
    p_be.add_argument("--funnel", action="store_true", help="Run 10-20s Stage-0 screen (K=30 stage=1) before promoting to full Stage-2")
    p_be.set_defaults(func=cmd_bench)

    p_lb = sub.add_parser("leaderboard", help="Query live nedod SQLite benchmark leaderboard (0 SSH)")
    p_lb.add_argument("--limit", type=int, default=20)
    p_lb.add_argument("--profile", default=None)
    p_lb.set_defaults(func=cmd_leaderboard)

    args = ap.parse_args(argv)
    try:
        rc = int(args.func(args))
    finally:
        if args.cmd in ("bench", "screen"):
            kick_queue()
    if (not rc and getattr(args,"auto_bench",None) and not getattr(args, "enqueue_only", False)
            and (Path.home()/".local/share/nedo/runtime/follow.py").exists()):
        # Submission is already durable. A bridge outage must never re-submit training.
        try:
            subprocess.run([sys.executable, str(Path(__file__).with_name('follow.py')), 'start', args.name],check=True)
        except Exception as exc:
            print(f"[workflow] job accepted, retry only 'just follow-training {args.name}': {exc}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
