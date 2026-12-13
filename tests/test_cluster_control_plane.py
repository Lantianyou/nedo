"""CPU unit tests for the `nedod` cluster control plane, warm work-stealing, and eval cache."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from scripts.cluster.control_plane import ControlPlaneStore, start_server
from scripts.cluster.nedod_protocol import (
    compute_file_sha256,
    compute_solver_tree_sha,
    http_get_json,
    http_post_json,
    make_eval_cache_key,
)


def _fake_shard(scene_id: str, name: str = "cand", gap: float = 1e-3) -> dict[str, Any]:
    return {
        "gpu": "RTX 4090 (mock)",
        "scene_ids": [scene_id],
        "ks": [15, 30],
        "stage": 2,
        "certificates": {scene_id: {"status": "CERTIFIED"}},
        "by_k": {
            "15": {
                "protocol_a": {name: {scene_id: {"rel_energy_gap_median": gap * 2.0}}},
                "protocol_b": {name: {scene_id: {"total_penetrations": 0}}},
            },
            "30": {
                "protocol_a": {name: {scene_id: {"rel_energy_gap_median": gap}}},
                "protocol_b": {name: {scene_id: {"total_penetrations": 0}}},
            },
        },
    }


def _make_checkout(tmp_path: Path, name: str = "co_a", body: str = "X = 1\n") -> Path:
    co = tmp_path / name
    (co / "src" / "nedo" / "physics").mkdir(parents=True)
    (co / ".nedo_sha").write_text("abcdef1234567890\n", encoding="utf-8")
    (co / "src" / "nedo" / "physics" / "mod.py").write_text(body, encoding="utf-8")
    return co


def test_solver_tree_hash_and_cache_key_invalidation(tmp_path: Path) -> None:
    co1 = _make_checkout(tmp_path, "co1", "X = 1\n")
    co2 = _make_checkout(tmp_path, "co2", "X = 2\n")
    ckpt = tmp_path / "w.pt"
    ckpt.write_bytes(b"weights-v1")

    sha1, tree1 = compute_solver_tree_sha(co1)
    sha2, tree2 = compute_solver_tree_sha(co2)
    assert sha1 == "abcdef123456"
    assert sha2 == "abcdef123456"
    assert tree1 != tree2, "Any physics code edit must invalidate solver_tree_sha"

    k1 = make_eval_cache_key(
        scene_id="s1", ks=[15, 30], stage=2, ckpt_sha256=compute_file_sha256(ckpt), solver_tree_sha=tree1
    )
    k2 = make_eval_cache_key(
        scene_id="s1", ks=[30, 15], stage=2, ckpt_sha256=compute_file_sha256(ckpt), solver_tree_sha=tree1
    )
    k3 = make_eval_cache_key(
        scene_id="s1", ks=[15, 30], stage=2, ckpt_sha256=compute_file_sha256(ckpt), solver_tree_sha=tree2
    )
    assert k1 == k2, "K ordering must be canonicalized"
    assert k1 != k3, "Solver tree edit must change eval cache key"


def test_work_stealing_checkout_affinity_and_cache_hit(tmp_path: Path) -> None:
    co = _make_checkout(tmp_path, "co_main")
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"dummy-ckpt-bytes")

    finalized_calls: list[tuple[str, int]] = []

    def fake_finalize(params: dict[str, Any], shards: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
        finalized_calls.append((params["name"], len(shards)))
        # Ensure cached shard solver was re-labeled to params["name"]
        for sh in shards:
            assert params["name"] in sh["by_k"]["30"]["protocol_a"]
        return {
            "summary_path": str(tmp_path / f"{params['name']}_summary.json"),
            "report_path": str(tmp_path / f"{params['name']}_report.md"),
            "summary": {"name": params["name"], "primary_k": 30, "reports": {}},
        }

    store = ControlPlaneStore(
        db_path=tmp_path / "state.db",
        lock_base=tmp_path / "locks",
        queue_base=tmp_path / "queue",
        vm_url=None,
        finalize_fn=fake_finalize,
    )
    try:
        base_req = {
            "name": "run_a",
            "profile": "extended",
            "checkout_dir": str(co),
            "ckpt": str(ckpt),
            "out_dir": str(tmp_path / "out_a"),
            "scene_ids": ["scene_1", "scene_2", "scene_3"],
            "ks": [15, 30],
            "stage": 2,
            "ref_cache": str(tmp_path / "refs"),
            "baselines_cache": str(tmp_path / "base.json"),
        }
        job1 = store.submit_bench(base_req)
        assert job1["status"] == "running"
        assert job1["total_scenes"] == 3
        assert job1["cached_scenes"] == 0

        # Concurrent work stealing: 3 claims must get 3 distinct scenes, 4th gets None
        claimed: list[dict[str, Any]] = []
        for i in range(4):
            c = store.claim_eval_task({"worker_id": f"w{i}", "checkout_dir": str(co)})
            if c["task"] is not None:
                claimed.append(c["task"])
        assert len(claimed) == 3
        assert {t["scene_id"] for t in claimed} == {"scene_1", "scene_2", "scene_3"}

        for t in claimed:
            res = store.complete_eval_task(
                {"task_id": t["task_id"], "ok": True, "wall_s": 1.2, "shard": _fake_shard(t["scene_id"], "run_a")}
            )
            assert res["ok"]

        done1 = store.get_bench_job(job1["job_id"])
        assert done1["status"] == "completed"
        assert finalized_calls == [("run_a", 3)]

        # Re-submitting same ckpt+checkout under a NEW name must hit 3/3 cache instantaneously!
        job2 = store.submit_bench({**base_req, "name": "run_b_renamed", "out_dir": str(tmp_path / "out_b")})
        assert job2["status"] == "completed"
        assert job2["cached_scenes"] == 3
        assert finalized_calls == [("run_a", 3), ("run_b_renamed", 3)]
    finally:
        store.close()


def test_gpu_lease_respects_external_busy_and_legacy_locks(tmp_path: Path) -> None:
    lock_base = tmp_path / "locks"
    # Simulate legacy NFS lock on lane0 (gpu-130:0,1,2,3)
    (lock_base / "lane0.lock").mkdir(parents=True)
    (lock_base / "lane0.lock" / "lease.json").write_text(json.dumps({"lane": "lane0", "name": "legacy_run"}), encoding="utf-8")

    store = ControlPlaneStore(
        db_path=tmp_path / "state.db",
        lock_base=lock_base,
        queue_base=tmp_path / "queue",
        vm_url=None,
    )
    try:
        # Simulate gpu-130:4 occupied by an external process (e.g., Perf 100x / Showcase)
        gpus = [
            {"index": i, "pcie_width": 16, "util_pct": 0.0, "mem_used_mib": 1, "power_w": 25.0, "external_busy": (i == 4)}
            for i in range(8)
        ]
        hb = store.record_heartbeat({"host": "gpu-130", "gpus": gpus, "workers": []})
        assert hb["leased_gpus"] == [0, 1, 2, 3]

        # Claim 1 GPU on gpu-130 -> must skip 0,1,2,3 (legacy lock) AND 4 (external busy), picking 5!
        l1 = store.claim_gpu_lease({"name": "exp_1gpu", "n_gpus": 1, "host": "gpu-130"})
        assert l1["ok"]
        assert l1["host"] == "gpu-130"
        assert l1["devs"] == "5"

        # Release and re-claim -> 5 is free again
        rel = store.release_gpu_lease(lease_id=l1["lease_id"])
        assert rel["released"] == 1
        l2 = store.claim_gpu_lease({"name": "exp_1gpu_again", "n_gpus": 1, "host": "gpu-130"})
        assert l2["ok"] and l2["devs"] == "5"
    finally:
        store.close()


def test_http_control_plane_roundtrip(tmp_path: Path) -> None:
    store = ControlPlaneStore(
        db_path=tmp_path / "state.db",
        lock_base=tmp_path / "locks",
        queue_base=tmp_path / "queue",
        vm_url=None,
    )
    server, stop_evt = start_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert http_get_json(f"{base}/health")["ok"] is True
        hb = http_post_json(
            f"{base}/v1/workers/heartbeat",
            {
                "host": "gpu-130",
                "gpus": [{"index": 0, "pcie_width": 16, "util_pct": 10.0, "mem_used_mib": 100, "power_w": 40.0, "external_busy": False}],
                "workers": [{"worker_id": "gpu-130:gpu0:s0", "gpu_idx": 0, "slot_idx": 0, "checkout_dir": "/co", "state": "idle"}],
            },
        )
        assert hb["ok"] is True
        st = http_get_json(f"{base}/v1/status")
        assert st["ok"] is True
        assert "gpu-130" in st["nodes"]
        assert len(st["workers"]) == 1
        chk = http_get_json(f"{base}/v1/checkout/0000000000")
        assert chk["ok"] is True and chk["exists"] is False
        time.sleep(0.05)
    finally:
        stop_evt.set()
        server.shutdown()
        server.server_close()
        store.close()


def test_spread_first_and_lpt_scheduling(tmp_path: Path) -> None:
    co = _make_checkout(tmp_path, "co_lpt")
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"v1")

    store = ControlPlaneStore(
        db_path=tmp_path / "state.db",
        lock_base=tmp_path / "locks",
        queue_base=tmp_path / "queue",
        vm_url=None,
        finalize_fn=lambda p, s, w: {"summary_path": "", "report_path": "", "summary": {}},
    )
    try:
        # Register 2 idle primary slots (slot_idx=0) and 2 secondary slots (slot_idx=1)
        store.record_heartbeat(
            {
                "host": "gpu-130",
                "gpus": [],
                "workers": [
                    {"worker_id": "gpu-130:gpu0:s0", "gpu_idx": 0, "slot_idx": 0, "checkout_dir": str(co), "state": "idle"},
                    {"worker_id": "gpu-130:gpu1:s0", "gpu_idx": 1, "slot_idx": 0, "checkout_dir": str(co), "state": "idle"},
                    {"worker_id": "gpu-130:gpu0:s1", "gpu_idx": 0, "slot_idx": 1, "checkout_dir": str(co), "state": "idle"},
                ],
            }
        )
        # Seed eval_cache history: slow_scene=120s, fast_scene=10s
        store._conn.execute(
            "INSERT INTO eval_cache(cache_key, scene_id, ckpt_sha256, solver_tree_sha, shard_json, wall_s, created_at, hits) "
            "VALUES('k_fast', 'fast_scene', 'old', 'old', '{}', 10.0, 1.0, 0), "
            "('k_slow', 'slow_scene', 'old', 'old', '{}', 120.0, 1.0, 0)"
        )
        store.submit_bench(
            {
                "name": "lpt_job",
                "profile": "extended",
                "checkout_dir": str(co),
                "ckpt": str(ckpt),
                "out_dir": str(tmp_path / "out"),
                "scene_ids": ["fast_scene", "slow_scene"],
                "ks": [30],
                "stage": 2,
                "ref_cache": str(tmp_path / "refs"),
                "baselines_cache": str(tmp_path / "base.json"),
            }
        )
        # With 2 pending tasks and 2 idle primary slots, secondary slot (slot_idx=1) must yield!
        sec = store.claim_eval_task({"worker_id": "gpu-130:gpu0:s1", "checkout_dir": str(co), "slot_idx": 1})
        assert sec["task"] is None

        # Primary slot (slot_idx=0) must claim slow_scene FIRST (LPT)!
        p1 = store.claim_eval_task({"worker_id": "gpu-130:gpu0:s0", "checkout_dir": str(co), "slot_idx": 0})
        assert p1["task"] is not None
        assert p1["task"]["scene_id"] == "slow_scene"
    finally:
        store.close()


def test_multislot_gpu_lease_pack_spread_vram_and_exclusivity(tmp_path: Path) -> None:
    store = ControlPlaneStore(
        db_path=tmp_path / "state.db",
        lock_base=tmp_path / "locks",
        queue_base=tmp_path / "queue",
        vm_url=None,
    )
    try:
        # Simulate gpu-133 with 48GB GPUs where GPU 0 is latency slot and GPU 2 has an unmanaged external app.
        gpus = [
            {
                "index": i,
                "pcie_width": 16,
                "util_pct": 0.0,
                "mem_used_mib": 1000 if i == 2 else 10,
                "mem_total_mib": 49140,
                "power_w": 25.0,
                "external_busy": (i == 2),
            }
            for i in range(8)
        ]
        store.record_heartbeat({"host": "gpu-133", "gpus": gpus, "workers": []})

        # 1. Pack 3 shared training slots onto one GPU (`gpu-133:4`, first in SLOT_PRIORITY on gpu-133)
        c0 = store.claim_gpu_lease({"name": "pbt_0", "n_gpus": 1, "host": "gpu-133", "slots_per_gpu": 3, "placement": "pack", "vram_mib_req": 10500})
        c1 = store.claim_gpu_lease({"name": "pbt_1", "n_gpus": 1, "host": "gpu-133", "slots_per_gpu": 3, "placement": "pack", "vram_mib_req": 10500})
        c2 = store.claim_gpu_lease({"name": "pbt_2", "n_gpus": 1, "host": "gpu-133", "slots_per_gpu": 3, "placement": "pack", "vram_mib_req": 10500})
        assert c0["ok"] and c1["ok"] and c2["ok"]
        assert c0["devs"] == c1["devs"] == c2["devs"] == "4"
        assert [c0["slot_idx"], c1["slot_idx"], c2["slot_idx"]] == [0, 1, 2]
        assert c0["exclusive"] is False

        # 2. Heartbeat reports GPU 4 in `leased_gpus` so node_agent yields eval warm workers on GPU 4!
        hb = store.record_heartbeat({"host": "gpu-133", "gpus": gpus, "workers": []})
        assert 4 in hb["leased_gpus"]

        # 3. 4th shared claim must spill to next GPU (`gpu-133:5`), never exceeding max_slots=3
        c3 = store.claim_gpu_lease({"name": "pbt_3", "n_gpus": 1, "host": "gpu-133", "slots_per_gpu": 3, "placement": "pack", "vram_mib_req": 10500})
        assert c3["ok"] and c3["devs"] == "5" and c3["slot_idx"] == 0

        # 4. Releasing middle slot (slot_idx=1) on GPU 4 allows next packed claim to reuse slot_idx=1 on GPU 4!
        store.release_gpu_lease(lease_id=c1["lease_id"])
        c4 = store.claim_gpu_lease({"name": "pbt_4", "n_gpus": 1, "host": "gpu-133", "slots_per_gpu": 3, "placement": "pack", "vram_mib_req": 10500})
        assert c4["ok"] and c4["devs"] == "4" and c4["slot_idx"] == 1

        # 5. Exclusive / eval / default slots_per_gpu=1 lease must NEVER co-locate onto shared GPU 4 or 5 or external GPU 2
        ex = store.claim_gpu_lease({"name": "eval_clean", "n_gpus": 1, "host": "gpu-133", "lease_kind": "eval"})
        assert ex["ok"] and ex["devs"] == "6" and ex["exclusive"] is True

        # 6. Shared training lease must NEVER land on exclusive GPU 6 or unmanaged external GPU 2
        store.claim_gpu_lease({"name": "pbt_5", "n_gpus": 1, "host": "gpu-133", "devs": "6", "slots_per_gpu": 3})
        bad_ex = store.claim_gpu_lease({"name": "pbt_bad_ex", "n_gpus": 1, "host": "gpu-133", "devs": "6", "slots_per_gpu": 3})
        bad_ext = store.claim_gpu_lease({"name": "pbt_bad_ext", "n_gpus": 1, "host": "gpu-133", "devs": "2", "slots_per_gpu": 3})
        assert bad_ex["ok"] is False
        assert bad_ext["ok"] is False

        # 7. VRAM admission guard rejects stacking when live memory + requested VRAM exceeds 92% of GPU VRAM
        gpus_high_mem = [dict(g, mem_used_mib=42000 if g["index"] == 5 else g["mem_used_mib"]) for g in gpus]
        store.record_heartbeat({"host": "gpu-133", "gpus": gpus_high_mem, "workers": []})
        oom_guard = store.claim_gpu_lease({"name": "pbt_oom", "n_gpus": 1, "host": "gpu-133", "devs": "5", "slots_per_gpu": 3, "vram_mib_req": 10500})
        assert oom_guard["ok"] is False

        # 8. update_gpu_lease_pid records PGID cleanly
        upd = store.update_gpu_lease_pid(lease_id=c0["lease_id"], pid=123456)
        assert upd["ok"] is True and upd["updated"] == 1
        st = store.get_status()
        rec = next(ls for ls in st["leases"] if ls["lease_id"] == c0["lease_id"])
        assert rec["pid"] == 123456 and rec["slot_idx"] == 0 and rec["max_slots"] == 3
    finally:
        store.close()


def test_multislot_spread_placement_and_legacy_schema_migration(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    # Create an old-schema `gpu_leases` table lacking the new multi-slot columns.
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE gpu_leases ("
        "lease_id TEXT PRIMARY KEY, name TEXT NOT NULL, host TEXT NOT NULL, devs TEXT NOT NULL, "
        "lane TEXT, n_gpus INTEGER NOT NULL, pid INTEGER, checkout_dir TEXT, out_dir TEXT, "
        "status TEXT NOT NULL, created_at REAL NOT NULL, released_at REAL)"
    )
    conn.commit()
    conn.close()

    store = ControlPlaneStore(
        db_path=db_path,
        lock_base=tmp_path / "locks",
        queue_base=tmp_path / "queue",
        vm_url=None,
    )
    try:
        # Spread placement puts first two claims on distinct GPUs before stacking.
        a = store.claim_gpu_lease({"name": "sp0", "n_gpus": 1, "host": "gpu-130", "slots_per_gpu": 2, "placement": "spread"})
        b = store.claim_gpu_lease({"name": "sp1", "n_gpus": 1, "host": "gpu-130", "slots_per_gpu": 2, "placement": "spread"})
        assert a["ok"] and b["ok"]
        assert a["devs"] == "0" and b["devs"] == "1"
    finally:
        store.close()
