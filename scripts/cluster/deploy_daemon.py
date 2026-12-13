#!/usr/bin/env python3
"""Deploy or restart `nedod` control plane (`gpu-130`) and node agents (`gpu-130/131/133`)."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from nedod_protocol import DEFAULT_CONTROL_URL, DEFAULT_DAEMON_PORT, LAN_CONTROL_URL, http_get_json  # noqa: E402

REPO_ROOT = _THIS_DIR.parents[1]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "sync_sha.sh"
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"
HOSTS: tuple[str, ...] = ("gpu-130", "gpu-131", "gpu-133")


def _ssh(host: str, cmd: str) -> None:
    subprocess.run(["ssh", "-o", "ConnectTimeout=15", host, "bash -s"], input=cmd, text=True, check=True)


def deploy(*, ref: str = "HEAD", workers_per_gpu: int = 2, port: int = DEFAULT_DAEMON_PORT) -> int:
    checkout = subprocess.check_output(["bash", str(SYNC_SCRIPT), ref], text=True).strip()
    print(f"[deploy] synced immutable checkout: {checkout}", flush=True)

    # 1. Start / restart control_plane.py on gpu-130
    ctrl_cmd = f"""
set -euo pipefail
mkdir -p /data/nedod
if [ -f /data/nedod/control_plane.pid ]; then
  OLD_PID="$(cat /data/nedod/control_plane.pid || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill -TERM "$OLD_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$OLD_PID" 2>/dev/null || true
  fi
fi
pkill -f "[s]cripts/cluster/control_plane.py" 2>/dev/null || true
sleep 0.5
setsid {REMOTE_PYTHON} -u {shlex.quote(checkout + '/scripts/cluster/control_plane.py')} \
  --host 0.0.0.0 --port {port} --db /data/nedod/state.db \
  </dev/null >/data/nedod/control_plane.log 2>&1 &
echo $! > /data/nedod/control_plane.pid
"""
    _ssh("gpu-130", ctrl_cmd)
    print(f"[deploy] started control_plane on gpu-130:{port}", flush=True)

    # Wait for /health over Tailscale HTTP
    base_url = DEFAULT_CONTROL_URL.rsplit(":", 1)[0] + f":{port}" if "://" in DEFAULT_CONTROL_URL else f"http://gpu-130-ctrl.tail81dc2.ts.net:{port}"
    healthy = False
    for _ in range(20):
        try:
            if http_get_json(f"{base_url}/health", timeout=2.0).get("ok"):
                healthy = True
                break
        except Exception:
            time.sleep(0.5)
    if not healthy:
        raise RuntimeError(f"control_plane failed health check at {base_url}/health")
    print(f"[deploy] control_plane healthy at {base_url}", flush=True)

    # 2. Start / restart node_agent.py on all 3 GPU nodes
    lan_url = f"http://172.31.0.130:{port}" if port != DEFAULT_DAEMON_PORT else LAN_CONTROL_URL
    for host in HOSTS:
        log_dir = "/data/nedod" if host == "gpu-130" else "/data/local/nedod"
        agent_cmd = f"""
set -euo pipefail
mkdir -p {shlex.quote(log_dir)}
if [ -f {shlex.quote(log_dir + '/node_agent.pid')} ]; then
  OLD_PID="$(cat {shlex.quote(log_dir + '/node_agent.pid')} || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill -TERM "$OLD_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$OLD_PID" 2>/dev/null || true
  fi
fi
pkill -f "[s]cripts/cluster/node_agent.py" 2>/dev/null || true
pkill -f "[s]cripts/cluster/warm_worker.py" 2>/dev/null || true
sleep 0.5
setsid {REMOTE_PYTHON} -u {shlex.quote(checkout + '/scripts/cluster/node_agent.py')} \
  --host {shlex.quote(host)} --control-url {shlex.quote(lan_url)} --workers-per-gpu {workers_per_gpu} \
  </dev/null >{shlex.quote(log_dir + '/node_agent.log')} 2>&1 &
echo $! > {shlex.quote(log_dir + '/node_agent.pid')}
"""
        _ssh(host, agent_cmd)
        print(f"[deploy] started node_agent on {host} ({workers_per_gpu} warm slots/GPU)", flush=True)

    # 3. Wait until all 3 nodes report heartbeats
    for _ in range(20):
        st = http_get_json(f"{base_url}/v1/status", timeout=3.0)
        nodes = st.get("nodes", {})
        live = [h for h in HOSTS if h in nodes and not nodes[h].get("stale")]
        if len(live) == len(HOSTS):
            n_workers = len(st.get("workers", []))
            print(f"[deploy] ALL 3 NODES LIVE ({', '.join(live)}) | warm_slots={n_workers}", flush=True)
            return 0
        time.sleep(0.75)

    print("[deploy] WARNING: not all 3 nodes reported within timeout; check node_agent.log", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deploy nedod control plane and 3-node warm GPU agents")
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=DEFAULT_DAEMON_PORT)
    args = ap.parse_args(argv)
    return deploy(ref=args.ref, workers_per_gpu=args.workers_per_gpu, port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
