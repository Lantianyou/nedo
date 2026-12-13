#!/usr/bin/env python3
"""Per-Host GPU Node Agent & Multi-Worker Warm Pool Manager for `nedod`.

Runs on `gpu-130`, `gpu-131`, and `gpu-133`:
  1. Probes local `nvidia-smi` every 3s (GPU util, power, VRAM, PCIe width, and
     compute-app PIDs) and pushes heartbeats over LAN HTTP to `control_plane`.
  2. Distinguishes own warm-worker PIDs from external training/profiling/showcase
     processes; NEVER steals or interferes with any externally occupied or leased GPU.
  3. Packs `workers_per_gpu` (default 2) persistent `warm_worker.py` subprocesses
     onto each free GPU so 10-scene `extended` / 13-scene `standard` benchmarks
     run across all available GPUs concurrently with zero cold-import tax.
  4. Immediately yields & terminates idle warm workers if an external process or
     training lease claims that GPU, or after `idle_ttl_s` of inactivity.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from nedod_protocol import LAN_CONTROL_URL, http_post_json  # noqa: E402

REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"
WARM_WORKER_SCRIPT = _THIS_DIR / "warm_worker.py"
LOCAL_CACHE_ROOT = Path("/data/local/nedod")
EXTERNAL_VRAM_THRESHOLD_MIB = 300


def _local_cache_base() -> Path:
    for cand in (LOCAL_CACHE_ROOT, Path("/data/nedod"), Path("/tmp/nedod_cache")):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return Path("/tmp/nedod_cache")


def _probe_local_gpus(own_pids: set[int]) -> list[dict[str, Any]]:
    """Query `nvidia-smi` for per-GPU metrics and external compute app occupancy."""
    try:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pcie.link.width.current,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except Exception:
        return []

    uuid_to_idx: dict[str, int] = {}
    gpus: dict[int, dict[str, Any]] = {}
    for line in gpu_out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0])
        uuid_to_idx[parts[1]] = idx
        gpus[idx] = {
            "index": idx,
            "pcie_width": int(float(parts[2])) if parts[2].replace(".", "").isdigit() else 0,
            "util_pct": float(parts[3]) if parts[3] not in ("", "[N/A]") else 0.0,
            "mem_used_mib": int(float(parts[4])) if parts[4] not in ("", "[N/A]") else 0,
            "mem_total_mib": int(float(parts[5])) if parts[5] not in ("", "[N/A]") else 0,
            "power_w": round(float(parts[6]), 1) if parts[6] not in ("", "[N/A]") else 0.0,
            "external_pids": [],
            "external_busy": False,
            "worker_pids": [],
        }

    try:
        app_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in app_out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            gidx = uuid_to_idx.get(parts[0])
            if gidx is None:
                continue
            pid = int(parts[1])
            mem = int(float(parts[2])) if parts[2].replace(".", "").isdigit() else 0
            if pid in own_pids:
                gpus[gidx]["worker_pids"].append(pid)
            else:
                gpus[gidx]["external_pids"].append({"pid": pid, "mem_mib": mem})
                if mem >= EXTERNAL_VRAM_THRESHOLD_MIB or mem == 0:
                    gpus[gidx]["external_busy"] = True
    except Exception:
        pass

    return [gpus[i] for i in sorted(gpus)]


class WarmSlot:
    """Manages one persistent `warm_worker.py` subprocess on `(gpu_idx, slot_idx)`."""

    def __init__(self, host: str, gpu_idx: int, slot_idx: int, cache_base: Path) -> None:
        self.host = host
        self.gpu_idx = gpu_idx
        self.slot_idx = slot_idx
        self.worker_id = f"{host}:gpu{gpu_idx}:s{slot_idx}"
        self.cache_base = cache_base
        self._lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.checkout_dir: str = ""
        self.state: str = "idle"
        self.current_task_id: str | None = None
        self.tasks_done: int = 0
        self.last_used: float = 0.0

    @property
    def pid(self) -> int | None:
        p = self.proc
        if p is not None and p.poll() is None:
            return p.pid
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "gpu_idx": self.gpu_idx,
            "slot_idx": self.slot_idx,
            "checkout_dir": self.checkout_dir,
            "state": self.state,
            "current_task_id": self.current_task_id,
            "tasks_done": self.tasks_done,
        }

    def stop_if_idle(self) -> None:
        with self._lock:
            if self.state == "running":
                return
            self._kill_locked()

    def force_stop(self) -> None:
        with self._lock:
            self._kill_locked()

    def _kill_locked(self) -> None:
        p = self.proc
        self.proc = None
        self.checkout_dir = ""
        self.state = "idle"
        self.current_task_id = None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin is not None:
                p.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                p.stdin.flush()
                p.wait(timeout=3.0)
        except Exception:
            pass
        if p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def _ensure_warm_locked(self, checkout_dir: str) -> None:
        if self.proc is not None and self.proc.poll() is None and self.checkout_dir == checkout_dir:
            return
        self._kill_locked()
        py = REMOTE_PYTHON if Path(REMOTE_PYTHON).exists() else sys.executable
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_idx)
        env["PYTHONPATH"] = str(Path(checkout_dir) / "src")
        env["OMP_NUM_THREADS"] = "2"
        env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        env["TORCHINDUCTOR_CACHE_DIR"] = str(self.cache_base / "inductor_cache")
        env["TRITON_CACHE_DIR"] = str(self.cache_base / "triton_cache")
        env["WARP_CACHE_PATH"] = str(self.cache_base / "warp_cache")
        env["WARP_CACHE_DIR"] = str(self.cache_base / "warp_cache")
        for d in (env["TORCHINDUCTOR_CACHE_DIR"], env["TRITON_CACHE_DIR"], env["WARP_CACHE_PATH"]):
            Path(d).mkdir(parents=True, exist_ok=True)

        worker_script = str(WARM_WORKER_SCRIPT)
        # Prefer warm_worker.py from the checkout if present, else our own path.
        co_worker = Path(checkout_dir) / "scripts" / "cluster" / "warm_worker.py"
        if co_worker.is_file():
            worker_script = str(co_worker)

        self.state = "warming"
        proc = subprocess.Popen(
            [py, "-u", worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            cwd=checkout_dir,
        )
        # Register proc immediately so heartbeat `_own_pids()` never misclassifies
        # this booting warm worker as an external compute process!
        self.proc = proc
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            rc = proc.poll()
            self._kill_locked()
            raise RuntimeError(f"warm_worker exited during boot (rc={rc})")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            self._kill_locked()
            raise RuntimeError(ready.get("error", "warm_worker failed to initialize"))
        self.checkout_dir = checkout_dir
        self.last_used = time.time()

    def execute_task(self, task: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.current_task_id = str(task["task_id"])
            try:
                self._ensure_warm_locked(str(task["checkout_dir"]))
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                self.state = "running"
                self.proc.stdin.write(json.dumps(task) + "\n")
                self.proc.stdin.flush()
                resp_line = self.proc.stdout.readline()
                if not resp_line:
                    rc = self.proc.poll()
                    self._kill_locked()
                    return {"ok": False, "task_id": task["task_id"], "error": f"warm_worker crashed (rc={rc})"}
                res = json.loads(resp_line)
                if res.get("ok"):
                    self.tasks_done += 1
                self.last_used = time.time()
                return res
            except Exception as exc:
                self._kill_locked()
                return {"ok": False, "task_id": task["task_id"], "error": str(exc)}
            finally:
                self.state = "idle"
                self.current_task_id = None


class NodeAgent:
    def __init__(
        self,
        *,
        host: str,
        control_url: str,
        workers_per_gpu: int = 2,
        include_latency_slot: bool = False,
        idle_ttl_s: float = 900.0,
    ) -> None:
        self.host = host
        self.control_url = control_url.rstrip("/")
        self.workers_per_gpu = workers_per_gpu
        self.include_latency_slot = include_latency_slot
        self.idle_ttl_s = idle_ttl_s
        self.cache_base = _local_cache_base()
        self.stop_evt = threading.Event()
        self._state_lock = threading.Lock()
        self.leased_gpus: set[int] = set()
        self.external_busy_gpus: set[int] = set()
        self.pending_tasks: int = 0
        self.slots: list[WarmSlot] = []

        # Discover local GPUs once to construct slots
        initial_gpus = _probe_local_gpus(set())
        for g in initial_gpus:
            gidx = int(g["index"])
            if self.host == "gpu-133" and gidx == 0 and not self.include_latency_slot:
                continue
            for sidx in range(self.workers_per_gpu):
                self.slots.append(WarmSlot(self.host, gidx, sidx, self.cache_base))

    def _own_pids(self) -> set[int]:
        return {pid for s in self.slots if (pid := s.pid) is not None}

    def _gpu_allowed(self, gpu_idx: int) -> bool:
        with self._state_lock:
            return gpu_idx not in self.leased_gpus and gpu_idx not in self.external_busy_gpus

    def _heartbeat_loop(self) -> None:
        while not self.stop_evt.is_set():
            try:
                gpus = _probe_local_gpus(self._own_pids())
                ext_busy = {int(g["index"]) for g in gpus if g.get("external_busy")}
                workers = [s.snapshot() for s in self.slots]
                resp = http_post_json(
                    f"{self.control_url}/v1/workers/heartbeat",
                    {"host": self.host, "gpus": gpus, "workers": workers},
                    timeout=5.0,
                )
                leased = {int(x) for x in resp.get("leased_gpus", [])}
                with self._state_lock:
                    self.external_busy_gpus = ext_busy
                    self.leased_gpus = leased
                    self.pending_tasks = int(resp.get("pending_tasks", 0))

                # Immediately yield idle warm workers on any GPU claimed externally or leased,
                # and release idle warm workers after idle_ttl_s so idle GPUs hold 0 MiB VRAM.
                now = time.time()
                for s in self.slots:
                    if s.gpu_idx in ext_busy or s.gpu_idx in leased:
                        s.stop_if_idle()
                    elif s.pid is not None and s.state == "idle" and (now - s.last_used) > self.idle_ttl_s:
                        s.stop_if_idle()
            except Exception as exc:
                print(f"[node-agent:{self.host}] heartbeat warn: {exc}", file=sys.stderr, flush=True)
            self.stop_evt.wait(3.0)

    def _slot_loop(self, slot: WarmSlot) -> None:
        # Stagger primary slots (s0) lightly across GPUs, and delay secondary slots (s1+)
        # so single jobs spread 1-scene-per-GPU across the cluster first.
        self.stop_evt.wait(slot.slot_idx * 1.2 + slot.gpu_idx * 0.04)
        while not self.stop_evt.is_set():
            if not self._gpu_allowed(slot.gpu_idx):
                self.stop_evt.wait(1.5)
                continue
            with self._state_lock:
                has_work = self.pending_tasks > 0
            if not has_work:
                self.stop_evt.wait(0.75 if slot.slot_idx == 0 else 1.5)
            try:
                claim = http_post_json(
                    f"{self.control_url}/v1/workers/claim",
                    {"worker_id": slot.worker_id, "checkout_dir": slot.checkout_dir, "slot_idx": slot.slot_idx},
                    timeout=5.0,
                )
            except Exception:
                self.stop_evt.wait(2.0)
                continue

            task = claim.get("task")
            if not task:
                self.stop_evt.wait(0.75)
                continue

            # Double-check GPU wasn't grabbed externally right before launch
            if not self._gpu_allowed(slot.gpu_idx):
                try:
                    http_post_json(
                        f"{self.control_url}/v1/workers/complete",
                        {"task_id": task["task_id"], "ok": False, "error": "gpu_yielded_to_external"},
                        timeout=5.0,
                    )
                except Exception:
                    pass
                continue

            res = slot.execute_task(task)
            try:
                http_post_json(
                    f"{self.control_url}/v1/workers/complete",
                    {
                        "task_id": task["task_id"],
                        "ok": bool(res.get("ok")),
                        "wall_s": res.get("wall_s", 0.0),
                        "shard": res.get("shard"),
                        "error": res.get("error"),
                    },
                    timeout=30.0,
                )
            except Exception as exc:
                print(f"[node-agent:{self.host}] complete post warn: {exc}", file=sys.stderr, flush=True)

    def run(self) -> int:
        print(
            f"[node-agent:{self.host}] starting {len(self.slots)} warm slots "
            f"({self.workers_per_gpu}/GPU) -> {self.control_url} (cache={self.cache_base})",
            flush=True,
        )
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="hb")
        hb_thread.start()
        threads = [
            threading.Thread(target=self._slot_loop, args=(s,), daemon=True, name=s.worker_id)
            for s in self.slots
        ]
        for t in threads:
            t.start()
        try:
            while not self.stop_evt.is_set():
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_evt.set()
            for s in self.slots:
                s.force_stop()
        return 0


def _detect_host_alias() -> str:
    h = socket.gethostname().split(".")[0]
    if h.startswith("gpu-130"):
        return "gpu-130"
    if h.startswith("gpu-131"):
        return "gpu-131"
    if h.startswith("gpu-133"):
        return "gpu-133"
    return h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO GPU Node Agent & Warm Worker Pool")
    ap.add_argument("--host", default=_detect_host_alias())
    ap.add_argument("--control-url", default=LAN_CONTROL_URL)
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--include-latency-slot", action="store_true")
    ap.add_argument("--idle-ttl", type=float, default=900.0)
    args = ap.parse_args(argv)

    agent = NodeAgent(
        host=args.host,
        control_url=args.control_url,
        workers_per_gpu=args.workers_per_gpu,
        include_latency_slot=args.include_latency_slot,
        idle_ttl_s=args.idle_ttl,
    )
    return agent.run()


if __name__ == "__main__":
    raise SystemExit(main())
