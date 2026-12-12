#!/usr/bin/env python3
"""Unified 3-Node Cluster Orchestrator for NeDO (`gpu-130`, `gpu-131`, `gpu-133`).

Topology (23 healthy 48GB RTX 4090s):
  DDP Lanes (4x PCIe x16 each):
    - lane0: gpu-130:0,1,2,3  (port 29910)
    - lane1: gpu-130:4,5,6,7  (port 29911)
    - lane2: gpu-131:0,3,4,5  (port 29912)
    - lane3: gpu-133:4,5,6,7  (port 29913, flex/overflow)
  Eval Pool (6 GPUs):
    - gpu-131:1,2,6  +  gpu-133:1,2,3
  Exclusive Latency Slot:
    - gpu-133:0

Subcommands:
  status  Live 3-node GPU, lane availability, and active NFS lane leases.
  sync    Push current commit to NFS mirror and print immutable checkout path.
  train   Sync SHA, atomically claim a free 4-GPU DDP lane via NFS lock, and
          launch generalist training in an isolated process group (with optional
          event-driven checkpoint auto-bench hook).
  bench   Sync SHA and run unified parallel benchmark across the eval pool.
  kill    Cleanly terminate a training run's process group and release its lane lock.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "sync_sha.sh"
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"
LOCK_BASE = "/data/shared/locks/lanes"
LOCK_HOST = "gpu-130"
STALE_LOCK_GRACE_SEC = 90

DDP_LANES: dict[str, tuple[str, str, int]] = {
    "lane0": ("gpu-130", "0,1,2,3", 29910),
    "lane1": ("gpu-130", "4,5,6,7", 29911),
    "lane2": ("gpu-131", "0,3,4,5", 29912),
    "lane3": ("gpu-133", "4,5,6,7", 29913),
}

HOSTS: tuple[str, ...] = ("gpu-130", "gpu-131", "gpu-133")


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
        "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader",
        check=True,
    )
    gpu_part, _, app_part = proc.stdout.partition("---")
    busy_uuids = {ln.strip() for ln in app_part.splitlines() if ln.strip()}
    busy: set[int] = set()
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


def _read_lane_lock(lane: str) -> dict[str, object] | None:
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


def _try_claim_lane(lane: str, run_name: str, checkout: str) -> bool:
    """Atomically claim `lane` via POSIX `mkdir` on shared NFS.

    Auto-recovers stale locks only if older than STALE_LOCK_GRACE_SEC, the
    recorded PID is dead on its target host, and all lane GPUs are idle.
    """
    host, devs, _port = DDP_LANES[lane]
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
            if age > STALE_LOCK_GRACE_SEC and not _is_remote_pid_alive(lease_host, lease_pid):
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


def _update_lane_lease_pid(lane: str, run_name: str, host: str, devs: str, pid: int, checkout: str, out_dir: str) -> None:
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


def cmd_status(_args: argparse.Namespace) -> int:
    busy_map: dict[str, set[int]] = {}
    for host in HOSTS:
        proc = _ssh(
            host,
            "nvidia-smi --query-gpu=index,pcie.link.width.current,utilization.gpu,memory.used,power.draw --format=csv,noheader",
            check=False,
        )
        if proc.returncode != 0:
            print(f"=== {host} (UNREACHABLE) ===")
            busy_map[host] = set(range(8))
            continue
        busy_map[host] = _busy_gpu_indices(host)
        print(f"=== {host} (busy={sorted(busy_map[host])}) ===")
        for ln in proc.stdout.strip().splitlines():
            print("  " + ln)
    print("\n=== DDP Lanes ===")
    for lname, (host, devs, port) in DDP_LANES.items():
        dev_set = {int(x) for x in devs.split(",")}
        gpu_free = dev_set.isdisjoint(busy_map.get(host, set()))
        lease = _read_lane_lock(lname)
        if not gpu_free:
            state = "BUSY"
        elif lease is not None:
            state = f"LOCKED(name={lease.get('name', '?')}, pid={lease.get('pid', '?')})"
        else:
            state = "FREE"
        print(f"  {lname}: {host}:{devs} (port {port}) -> {state}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    out = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    print(out)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    candidates = list(DDP_LANES.keys()) if args.lane == "auto" else [args.lane]
    chosen: str | None = None
    for lname in candidates:
        if _try_claim_lane(lname, args.name, checkout):
            chosen = lname
            break
    if chosen is None:
        if args.lane == "auto":
            print("ERROR: no free unlocked 4-GPU DDP lane available", file=sys.stderr)
        else:
            print(f"ERROR: {args.lane} is busy or locked by another run", file=sys.stderr)
        return 1

    host, devs, port = DDP_LANES[chosen]
    lock_dir = _lane_lock_dir(chosen)
    out_dir = f"/data/shared/runs/unified/{args.name}"
    extra = list(args.train_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    extra_str = " ".join(shlex.quote(a) for a in extra)

    run_sh = f"""#!/usr/bin/env bash
set -euo pipefail
cleanup() {{
  rm -rf {shlex.quote(lock_dir)}
}}
trap cleanup EXIT
cd {shlex.quote(checkout)}
export PYTHONPATH={shlex.quote(checkout + '/src')}
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES={devs}
{REMOTE_PYTHON} -u -m torch.distributed.run --standalone --nproc_per_node=4 --master_port={port} \\
  -m nedo.train.multiphysics.generalist \\
  --out {shlex.quote(out_dir)} \\
  {extra_str}
"""
    setup_cmd = (
        f"set -e; "
        f"mkdir -p {shlex.quote(out_dir)}; "
        f"cat > {shlex.quote(out_dir + '/run.sh')} <<'RUNEOF'\n{run_sh}RUNEOF\n"
        f"chmod +x {shlex.quote(out_dir + '/run.sh')}; "
        f"setsid bash {shlex.quote(out_dir + '/run.sh')} > {shlex.quote(out_dir + '/train.log')} 2>&1 < /dev/null & "
        f"PID=$!; echo $PID > {shlex.quote(out_dir + '/train.pid')}; echo $PID"
    )
    try:
        pid = int(_ssh(host, setup_cmd, check=True).stdout.strip())
        _update_lane_lease_pid(chosen, args.name, host, devs, pid, checkout, out_dir)
    except Exception:
        _release_lane_lock(chosen)
        raise
    print(f"[train] launched {args.name} on {chosen} ({host}:{devs}) | pgid={pid} | sha_dir={checkout} | out={out_dir}")

    if args.auto_bench:
        # Spawn a zero-LLM-cost watcher for every save-every checkpoint (1k, 2k, 3k)
        watch_sh = f"""#!/usr/bin/env bash
set -euo pipefail
for STEP in 001000 002000 003000; do
  CKPT="{out_dir}/weights_ema_${{STEP}}.pt"
  /data/shared/bin/wait_ckpt_and_run.sh "$CKPT" 30 -- echo "[watch] found $CKPT"
  GPU=$(/data/shared/bin/pick_free_gpu.sh 1,2,3 || true)
  if [ -n "$GPU" ]; then
    PYTHONPATH="{checkout}/src" CUDA_VISIBLE_DEVICES="$GPU" {REMOTE_PYTHON} -u -m nedo.bench_v2.unified \\
      --profile {args.auto_bench} --ckpt "$CKPT" --name "{args.name}_${{STEP}}" \\
      --out "{out_dir}/bench_${{STEP}}" >> "{out_dir}/auto_bench.log" 2>&1 || true
  fi
done
"""
        _ssh(
            "gpu-133",
            f"set -e; "
            f"cat > {shlex.quote(out_dir + '/watch.sh')} <<'WEOF'\n{watch_sh}WEOF\n"
            f"chmod +x {shlex.quote(out_dir + '/watch.sh')}; "
            f"setsid bash {shlex.quote(out_dir + '/watch.sh')} > {shlex.quote(out_dir + '/watch.log')} 2>&1 < /dev/null &",
            check=True,
        )
        print(f"[train] attached zero-poll auto-bench ({args.auto_bench}) watcher on gpu-133 -> {out_dir}/auto_bench.log")
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    meta: dict[str, object] | None = None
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


def cmd_bench(args: argparse.Namespace) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    out_dir = args.out or f"/data/shared/runs/unified/bench/{args.name}_{args.profile}"
    # Pre-create the shared NFS shards directory to prevent parallel shard mkdir races.
    _ssh(LOCK_HOST, f"mkdir -p {shlex.quote(f'{out_dir}/shards')}", check=True)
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
    ]
    if args.ckpt:
        bench_args.extend(["--ckpt", args.ckpt])
    if args.build_baselines:
        bench_args.append("--build-baselines")
    if args.out:
        bench_args.extend(["--out", args.out])
    return subprocess.call(bench_args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO 3-Node Cluster Orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show live 3-node GPU & lane availability")
    p_st.set_defaults(func=cmd_status)

    p_sy = sub.add_parser("sync", help="Sync commit SHA to immutable NFS checkout")
    p_sy.add_argument("--ref", default="HEAD")
    p_sy.set_defaults(func=cmd_sync)

    p_tr = sub.add_parser("train", help="Launch 4-GPU DDP training on a free x16 lane")
    p_tr.add_argument("--name", required=True)
    p_tr.add_argument("--lane", choices=("auto", *DDP_LANES.keys()), default="auto")
    p_tr.add_argument("--ref", default="HEAD")
    p_tr.add_argument("--auto-bench", choices=("fast", "standard"), default=None)
    p_tr.add_argument("train_args", nargs=argparse.REMAINDER)
    p_tr.set_defaults(func=cmd_train)

    p_ki = sub.add_parser("kill", help="Terminate a training process group and release its lane lock")
    g_ki = p_ki.add_mutually_exclusive_group(required=True)
    g_ki.add_argument("--lane", choices=tuple(DDP_LANES.keys()))
    g_ki.add_argument("--name")
    p_ki.set_defaults(func=cmd_kill)

    p_be = sub.add_parser("bench", help="Run unified parallel benchmark on cluster eval pool")
    p_be.add_argument("--name", required=True)
    p_be.add_argument("--ckpt", default=None)
    p_be.add_argument("--profile", choices=("fast", "standard", "full"), default="standard")
    p_be.add_argument("--build-baselines", action="store_true")
    p_be.add_argument("--out", default=None)
    p_be.add_argument("--ref", default="HEAD")
    p_be.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
