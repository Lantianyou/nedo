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
  status  Live 3-node GPU & lane availability snapshot.
  sync    Push current commit to NFS mirror and print immutable checkout path.
  train   Sync SHA, claim a free 4-GPU DDP lane, and launch generalist training
          (with optional event-driven checkpoint auto-bench hook).
  bench   Sync SHA and run unified parallel benchmark across the eval pool.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "sync_sha.sh"
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"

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
        free = dev_set.isdisjoint(busy_map.get(host, set()))
        print(f"  {lname}: {host}:{devs} (port {port}) -> {'FREE' if free else 'BUSY'}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    out = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    print(out)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
    # Pick requested lane or first free lane
    chosen = args.lane
    if chosen == "auto":
        for lname, (host, devs, _port) in DDP_LANES.items():
            dev_set = {int(x) for x in devs.split(",")}
            if dev_set.isdisjoint(_busy_gpu_indices(host)):
                chosen = lname
                break
        if chosen == "auto":
            print("ERROR: no free 4-GPU DDP lane available", file=sys.stderr)
            return 1
    host, devs, port = DDP_LANES[chosen]
    dev_set = {int(x) for x in devs.split(",")}
    busy = _busy_gpu_indices(host)
    if not dev_set.isdisjoint(busy):
        print(f"ERROR: {chosen} ({host}:{devs}) is busy (busy GPUs: {sorted(busy)})", file=sys.stderr)
        return 1

    out_dir = f"/data/shared/runs/unified/{args.name}"
    extra = list(args.train_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    extra_str = " ".join(shlex.quote(a) for a in extra)

    run_sh = f"""#!/usr/bin/env bash
set -euo pipefail
cd {shlex.quote(checkout)}
export PYTHONPATH={shlex.quote(checkout + '/src')}
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES={devs}
exec {REMOTE_PYTHON} -u -m torch.distributed.run --standalone --nproc_per_node=4 --master_port={port} \\
  -m nedo.train.multiphysics.generalist \\
  --out {shlex.quote(out_dir)} \\
  {extra_str}
"""
    setup_cmd = (
        f"mkdir -p {shlex.quote(out_dir)} && "
        f"cat > {shlex.quote(out_dir + '/run.sh')} <<'RUNEOF'\n{run_sh}RUNEOF\n"
        f"chmod +x {shlex.quote(out_dir + '/run.sh')} && "
        f"nohup bash {shlex.quote(out_dir + '/run.sh')} > {shlex.quote(out_dir + '/train.log')} 2>&1 < /dev/null & "
        f"echo $! > {shlex.quote(out_dir + '/train.pid')} && cat {shlex.quote(out_dir + '/train.pid')}"
    )
    pid = _ssh(host, setup_cmd, check=True).stdout.strip()
    print(f"[train] launched {args.name} on {chosen} ({host}:{devs}) | pid={pid} | sha_dir={checkout} | out={out_dir}")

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
            f"cat > {shlex.quote(out_dir + '/watch.sh')} <<'WEOF'\n{watch_sh}WEOF\n"
            f"chmod +x {shlex.quote(out_dir + '/watch.sh')} && "
            f"nohup bash {shlex.quote(out_dir + '/watch.sh')} > {shlex.quote(out_dir + '/watch.log')} 2>&1 < /dev/null &",
            check=True,
        )
        print(f"[train] attached zero-poll auto-bench ({args.auto_bench}) watcher on gpu-133 -> {out_dir}/auto_bench.log")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), args.ref], text=True).strip()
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
