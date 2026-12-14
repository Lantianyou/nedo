"""Faults at the research / executor boundary without SSH or GPUs."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/cluster"))
import board
import compare_sweeps
import follow
import preflight
import submit
import sweep
import sweep_worker


class FakeVercelBoard:
    """In-memory mock of the `vb --json` CLI subset used by `scripts/cluster/board.py`."""

    def __init__(self) -> None:
        self._next_id = 1
        self.tasks: dict[str, dict] = {}
        self.by_idem: dict[str, str] = {}
        self.replies: dict[str, list[dict]] = {}

    def _new_id(self) -> str:
        tid = str(self._next_id)
        self._next_id += 1
        return tid

    def _parse_flags(self, args: list[str]) -> tuple[list[str], dict[str, list[str]]]:
        pos: list[str] = []
        flags: dict[str, list[str]] = {}
        i = 0
        while i < len(args):
            tok = args[i]
            if tok.startswith("--"):
                if tok in {"--json"}:
                    i += 1
                    continue
                if i + 1 < len(args) and not args[i + 1].startswith("--"):
                    flags.setdefault(tok, []).append(args[i + 1])
                    i += 2
                else:
                    flags.setdefault(tok, []).append("true")
                    i += 1
            else:
                pos.append(tok)
                i += 1
        return pos, flags

    def __call__(self, argv: list[str], *, capture_json: bool = True):
        pos, flags = self._parse_flags(argv)
        if pos[0] == "read":
            tid = pos[1]
            return {"message": self.tasks[tid], "replies": self.replies.get(tid, [])}
        if pos[0] == "reply":
            tid, text = pos[1], pos[2]
            idem = flags.get("--idempotency-key", [None])[0]
            if idem and idem in self.by_idem:
                rid = self.by_idem[idem]
                return {"message": {"id": rid, "text": text}, "outcome": "posted"}
            rid = self._new_id()
            msg = {"id": rid, "re": tid, "text": text}
            self.replies.setdefault(tid, []).append(msg)
            if idem:
                self.by_idem[idem] = rid
            return {"message": msg, "outcome": "posted"}
        assert pos[0] == "tasks", f"Unexpected vb call: {argv}"
        sub = pos[1] if len(pos) > 1 and pos[1] in {
            "create", "claim", "complete", "fail", "cancel", "block", "unblock", "reopen"
        } else "list"
        if sub == "list":
            ch = pos[1] if len(pos) > 1 else None
            wanted_labels = dict(item.split("=", 1) for item in flags.get("--label", []))
            items = []
            for msg in self.tasks.values():
                if ch and msg["channel"] != ch:
                    continue
                if any(msg["labels"].get(k) != v for k, v in wanted_labels.items()):
                    continue
                items.append({"message": msg, "replies": len(self.replies.get(msg["id"], [])), "last": None})
            return {"tasks": items, "cursor": str(self._next_id)}
        if sub == "create":
            ch, text = pos[2], pos[3]
            idem = flags.get("--idempotency-key", [None])[0]
            if idem and idem in self.by_idem:
                return {"task": self.tasks[self.by_idem[idem]], "outcome": "created"}
            labels = dict(item.split("=", 1) for item in flags.get("--label", []))
            needs = flags.get("--needs", [])
            state = "waiting" if any(self.tasks[d]["task"]["state"] != "completed" for d in needs) else "ready"
            tid = self._new_id()
            msg = {
                "id": tid,
                "channel": ch,
                "text": text,
                "labels": {**labels, "board.task": state},
                "task": {"state": state, "needs": needs, "result": None, "reason": None},
            }
            self.tasks[tid] = msg
            if idem:
                self.by_idem[idem] = tid
            return {"task": msg, "outcome": "created"}
        tid = pos[2]
        msg = self.tasks[tid]
        if sub == "block":
            msg["task"]["state"] = "blocked"
            msg["labels"]["board.task"] = "blocked"
            return {"task": msg, "outcome": "blocked"}
        if sub == "unblock":
            msg["task"]["state"] = "ready"
            msg["labels"]["board.task"] = "ready"
            return {"task": msg, "outcome": "unblocked"}
        if sub == "reopen":
            msg["task"]["state"] = "ready"
            msg["labels"]["board.task"] = "ready"
            return {"task": msg, "outcome": "reopened"}
        if sub == "claim":
            assert msg["task"]["state"] == "ready"
            msg["task"]["state"] = "claimed"
            msg["labels"]["board.task"] = "claimed"
            return {"task": msg, "claim": {"epoch": 1, "until": "2099-01-01T00:00:00Z"}}
        if sub == "complete":
            assert msg["task"]["state"] == "claimed"
            msg["task"]["state"] = "completed"
            msg["task"]["result"] = pos[3] if len(pos) > 3 else None
            msg["labels"]["board.task"] = "completed"
            return {"task": msg, "outcome": "completed"}
        if sub == "fail":
            assert msg["task"]["state"] == "claimed"
            msg["task"]["state"] = "failed"
            msg["task"]["reason"] = pos[3]
            msg["labels"]["board.task"] = "failed"
            return {"task": msg, "outcome": "failed"}
        if sub == "cancel":
            msg["task"]["state"] = "canceled"
            msg["task"]["reason"] = pos[3]
            msg["labels"]["board.task"] = "canceled"
            return {"task": msg, "outcome": "canceled"}
        raise AssertionError(f"Unhandled subcommand {sub}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "HOME", tmp_path)
    monkeypatch.setattr(board, "CONFIG_PATH", tmp_path / "board.json")
    fake_board = FakeVercelBoard()
    monkeypatch.setattr(board, "run_vb", fake_board)

    def no_remote(*args, **kwargs):
        raise AssertionError("Unexpected SSH in test")

    monkeypatch.setattr(submit, "_ssh", no_remote)
    monkeypatch.setattr(sweep, "remote", no_remote)
    return fake_board


def test_vercel_board_routing_and_lifecycle(isolate, tmp_path, monkeypatch):
    monkeypatch.delenv("BOARD_URL", raising=False)
    monkeypatch.delenv("NEDO_BOARD_SCOPE", raising=False)
    (tmp_path / "board.json").write_text(json.dumps({"scope": "team-x", "channel": "nedo"}))
    assert board._board_routing_args(["tasks", "nedo"]) == ["--scope", "team-x"]
    assert board._board_routing_args(["tasks", "--scope", "other"]) == []
    assert board._board_routing_args(["help"]) == []

    parent = isolate(["tasks", "create", "nedo", "Test alpha_n"])["task"]["id"]
    job = "a" * 64
    tid = board.register(job, "shell-w8", parent_task=parent, prefix="sweep")
    # Idempotent re-register returns same task without duplicating replies
    assert board.register(job, "shell-w8", parent_task=parent, prefix="sweep") == tid
    assert isolate.tasks[tid]["task"]["state"] == "blocked"
    assert len(isolate.replies[parent]) == 1

    settled = board.finish(job, "complete", "/tmp/summary.json", task_id=tid, parent_task=parent, name="shell-w8")
    assert settled["task_id"] == tid
    assert settled["review_id"] is not None
    assert isolate.tasks[tid]["task"]["state"] == "completed"
    review = isolate.tasks[settled["review_id"]]
    assert review["task"]["needs"] == [tid] and review["task"]["state"] == "ready"
    # Second finish is idempotent
    settled2 = board.finish(job, "complete", "/tmp/summary.json", task_id=tid, parent_task=parent, name="shell-w8")
    assert settled2 == settled
    assert len(isolate.tasks) == 3
    assert len(isolate.replies[parent]) == 2


def test_vercel_board_live_serve_roundtrip(tmp_path, monkeypatch):
    """Exercise the real `@vercel/board` (`vb`) CLI against an ephemeral `vb serve` instance."""
    vb_path = shutil.which("vb") or str(Path.home() / ".local/share/mise/shims/vb")
    if not Path(vb_path).exists():
        pytest.skip("vb CLI not installed")

    monkeypatch.undo()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    exe, env = board._vb_executable()
    proc = subprocess.Popen(
        [exe, "serve", "--port", str(port), "--dir", str(tmp_path / "bdata"), "--no-inspect", "--no-open"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/api/board"
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("vb serve failed to start")

        monkeypatch.setenv("BOARD_URL", url)
        monkeypatch.setenv("NEDO_BOARD_CHANNEL", "nedo")
        job = "b" * 64
        tid = board.register(job, "live-smoke", prefix="sweep")
        assert board.register(job, "live-smoke", prefix="sweep") == tid
        done = board.finish(job, "complete", "/tmp/live-summary.json", task_id=tid, name="live-smoke")
        assert done["task_id"] == tid and done["review_id"] is not None
        listing = board.run_vb(["tasks", "nedo", "--state", "all"])
        states = {row["message"]["id"]: row["message"]["task"]["state"] for row in listing["tasks"]}
        assert states[tid] == "completed"
        assert states[done["review_id"]] == "ready"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_cpu_preflight_and_inactive_families(tmp_path):
    ok = preflight.check(["--", "--steps", "100"])
    assert ok["engine"] == "NPCOv2Fused"
    assert ok["arch"] == "npco_v2"
    assert ok["params"] > 0

    eager_json = tmp_path / "eager.json"
    eager_json.write_text(
        json.dumps({"config": {"width": 64, "latent_dim": 16, "use_fused_kernels": False}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Fused"):
        preflight.check(["--network-config", str(eager_json)])
    assert preflight.check(["--network-config", str(eager_json)], allow_eager=True)["engine"] == "NPCOv2Eager"

    with pytest.raises(ValueError, match="Invalid training CLI"):
        preflight.check(["--depth", "2"])
    with pytest.raises(ValueError, match="Invalid training CLI"):
        preflight.check(["--sa-amg-cotrain"])
    with pytest.raises(ValueError, match="active training family"):
        preflight.check([
            "--cloth-count", "0",
            "--tet-count", "0",
            "--coupled-per-combo", "0",
            "--hoi-count", "0",
            "--no-contact-manip",
        ])
    with pytest.raises(ValueError, match="--dataset-root"):
        preflight.check(["--garment-count", "2"])
    with pytest.raises(ValueError, match="Negative"):
        preflight.check(["--w-d", "-0.1"])

    preset = tmp_path / "preset.yaml"
    preset.write_text("width: 64\nlatent_dim: 16\nw_d: 0.35\namg_contact_mult: 50.0\n", encoding="utf-8")
    assert preflight.check(["--config", str(preset)])["engine"] == "NPCOv2Fused"

    net_json = tmp_path / "net.json"
    net_json.write_text(
        json.dumps({"config": {"width": 32, "latent_dim": 8, "use_learned_vcycle": True}}),
        encoding="utf-8",
    )
    assert preflight.check(["--network-config", str(net_json)])["engine"] == "NPCOv2Fused"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"config": {"width": 64, "legacy_bogus_knob": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown NPCOv2Config keys"):
        preflight.check(["--network-config", str(bad_json)])


def test_training_identity(tmp_path):
    path = tmp_path / "seed.pt"
    path.write_bytes(b"weights")

    def reserve(name, seed):
        return preflight.reserve_training(
            tmp_path, name, dict(sha="abc", options=dict(seed=seed, init_weights=str(path)))
        )

    one = reserve("training", 1)
    with pytest.raises(ValueError, match="Duplicate"):
        reserve("other", 1)
    with pytest.raises(ValueError, match="already"):
        reserve("training", 2)
    assert one != reserve("second", 2)
    with pytest.raises(ValueError):
        reserve("../bad", 3)


def configuration(**overrides):
    obj = dict(
        param="w_d=0.5,0.35,0.2",
        scenes="membrane",
        K="8",
        backend="fused",
        name="test",
        ckpt="checkpoint",
        seed=42,
        replicate="",
        max_gpus=1,
        pool="auto",
        timeout=30,
        direct=False,
        review=False,
        stop_on_pass=False,
    )
    spec = sweep.plan(SimpleNamespace(**{**obj, **overrides}))
    spec.update(
        inputs={"git_sha": "abc", "weights": "w", "refs": {spec["scenes"][0]: {}}}, checkout="/snapshot", submitted=0
    )
    spec["job"] = preflight.digest(sweep.task_list(spec))
    return spec


def test_reject_unmeasurable_plans():
    for kw in (
        dict(param="alpha_n=1,0.1"),
        dict(direct=True, review=True),
        dict(K="0"),
        dict(param="w_d=0.35,0.35"),
        dict(param="w_d=nan"),
        dict(param="w_d=-0.1"),
        dict(param="tier1_n_cg=-1"),
        dict(param="amg_refresh_interval=0"),
        dict(param="proposal_vcycle_clip=0"),
        dict(param="subspace_mode=invalid"),
        dict(scenes="../../dev"),
    ):
        with pytest.raises(ValueError):
            configuration(**kw)
    for valid_param in (
        "amg_contact_mult=25,50,100",
        "tier1_n_cg=0,3,6",
        "subspace_mode=anchored_4d,num_2d",
        "baseline",
    ):
        assert configuration(param=valid_param)["job"]
    assert configuration()["job"] == configuration(name="different", max_gpus=4)["job"]
    for kw in (dict(seed=45), dict(replicate="again"), dict(K="15"), dict(backend="eager")):
        assert configuration()["job"] != configuration(**kw)["job"]


def test_gpu_selection_respects_lanes_and_latency(monkeypatch):
    monkeypatch.setattr(submit, "_busy_gpu_indices", lambda host: {2} if host == "gpu-130" else set())
    slots = sweep.free_slots(configuration(max_gpus=8), 8)
    assert not any(lane in ("solo0", "lane0") for lane, dev in slots)
    assert slots[:4] == [("lane1", d) for d in "4567"]
    assert all(lane.startswith("scout") for lane, _ in sweep.slots(configuration(), 1))


def success(task):
    return dict(
        key=preflight.digest(task),
        task=task,
        cached=False,
        wall_s=1.0,
        rows=[dict(scene="spec_membrane_lock", k=8, backend=task["backend"], passed=True, exploded=False)],
    )


def test_resume_only_missing_and_ack_once(isolate, monkeypatch):
    spec = configuration()
    job = spec["job"]
    out = sweep.location(job)
    out.mkdir(parents=True)
    tid = board.register(job, "test", None)
    spec["board_task"] = tid
    sweep.write(out / "plan.json", spec)
    monkeypatch.setattr(sweep, "free_slots", lambda *_: [("scout0", "1")])
    monkeypatch.setattr(submit, "kick_queue", lambda: None)
    requests = []

    def remote(host, checkout, action, req, timeout):
        requests.append(req["task"]["value"])
        if len(requests) == 2:
            raise RuntimeError("disconnect")
        return success(req["task"])

    monkeypatch.setattr(sweep, "remote", remote)
    with pytest.raises(RuntimeError, match="disconnect"):
        sweep.stage(job, "execute")
    assert sweep.stage(job, "status")["completed"] == 1
    assert sweep.stage(job, "execute")["completed"] == 3
    sweep.stage(job, "finish")
    sweep.stage(job, "execute")
    sweep.stage(job, "finish")
    assert requests == [0.5, 0.35, 0.35, 0.2]
    assert len(isolate.tasks) == 2
    assert isolate.tasks[tid]["task"]["state"] == "completed"
    reviews = [m for m in isolate.tasks.values() if m["labels"].get("kind") == "review"]
    assert len(reviews) == 1 and reviews[0]["task"]["needs"] == [tid]


def test_stop_busy_slot_and_do_not_mask_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "free_slots", lambda *_: [("lane0", "0"), ("lane0", "1")])

    def remote(host, checkout, action, req, timeout):
        return {"busy": True} if req["dev"] == "0" else success(req["task"])

    monkeypatch.setattr(sweep, "remote", remote)
    spec = configuration(stop_on_pass=True)
    result = sweep.dispatch(spec, tmp_path)
    assert result["status"] == "early_stop" and result["completed"] == 1
    task = sweep.task_list(spec)[0]
    with pytest.raises(ValueError):
        sweep.validate(task, {**success(task), "rows": []})


def test_cancel_before_launch(tmp_path):
    (tmp_path / "cancel").touch()
    result = sweep.dispatch(configuration(), tmp_path)
    assert result["status"] == "cancelled" and result["completed"] == 0


def test_cached_result_and_exclusive_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_worker, "STORE", tmp_path)
    task = sweep.task_list(configuration())[0]
    req = dict(lane="solo0", dev="0", task=task)
    with pytest.raises(ValueError):
        sweep_worker.execute(req)
    out = tmp_path / preflight.digest(task)
    out.mkdir()
    (out / "result.json").write_text(json.dumps(success(task)))
    assert sweep_worker.execute({**req, "lane": "lane0"})["cached"]


def test_dispatch_pending_job_only_once(monkeypatch):
    monkeypatch.setattr(submit, "_count_queue_jobs", lambda: {"any-4gpu": 1})
    monkeypatch.setattr(submit, "_try_claim_lane", lambda lane, *_: lane == "lane1")
    monkeypatch.setattr(
        submit,
        "_ssh",
        lambda *a, **kw: SimpleNamespace(
            stdout=json.dumps(dict(name="pending", checkout="/x", train_args=["--steps", "4"], auto_bench="funnel"))
        ),
    )
    launches = []
    monkeypatch.setattr(submit, "_launch_on_claimed_lane", lambda **kw: launches.append(kw))
    submit.kick_queue()
    assert len(launches) == 1 and launches[0]["watcher_attached"] and launches[0]["lane"] == "lane1"


@pytest.mark.parametrize("command", [["train"], ["queue", "add"]])
def test_incompatible_training_never_syncs_or_claims(command, monkeypatch):
    monkeypatch.delenv("NEDO_ALLOW_EAGER", raising=False)
    monkeypatch.setattr(submit.subprocess, "check_output", lambda *a, **kw: pytest.fail("synced before check"))
    with pytest.raises(ValueError, match="Invalid training CLI"):
        submit.main([*command, "--name", "bad", "--", "--", "--depth", "2"])
    with pytest.raises(ValueError, match="Negative"):
        submit.main([*command, "--name", "bad", "--", "--", "--w-d", "-0.1"])


def test_launch_requires_reservation(monkeypatch):
    commands = []
    monkeypatch.setattr(submit.subprocess, "check_output", lambda *a, **kw: "/snapshot")
    monkeypatch.setattr(submit, "_try_claim_lane", lambda *a: True)
    monkeypatch.setattr(submit, "_release_lane_lock", lambda lane: commands.append(lane))

    def reject(host, command, **kw):
        assert "reserve_training" in command
        assert "world_size" in command
        return SimpleNamespace(returncode=1, stderr="duplicate")

    monkeypatch.setattr(submit, "_ssh", reject)
    monkeypatch.setattr(submit, "_launch_on_claimed_lane", lambda **kw: pytest.fail("unreserved launch"))
    with pytest.raises(RuntimeError, match="duplicate"):
        submit.main(["train", "--name", "duplicate", "--", "--steps", "1"])
    assert commands == ["lane0"]


def test_empty_last_bucket_does_not_hide_backlog(tmp_path, monkeypatch):
    (tmp_path / "any-4gpu").mkdir()
    (tmp_path / "any-4gpu" / "run.json").write_text("{}")
    (tmp_path / "lane3").mkdir()
    monkeypatch.setattr(submit, "QUEUE_BASE", str(tmp_path))
    monkeypatch.setattr(
        submit,
        "_ssh",
        lambda host, cmd, check: subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=check),
    )
    assert submit._count_queue_jobs() == {"any-4gpu": 1}


def test_checkpoint_reads_from_publisher_and_wakes_queue(isolate, monkeypatch):
    events = []
    monkeypatch.setattr(follow, "kick_queue", lambda: events.append("dispatch"))
    monkeypatch.setattr(follow, "_ssh", lambda *_: SimpleNamespace(stdout='{"host":"gpu-133"}'))

    def collect(cmd, **kwargs):
        assert cmd[-2] == "gpu-133" and "flock --shared" in cmd[-1]
        events.append("collect")
        return '{"name":"test","status":"complete"}'

    monkeypatch.setattr(subprocess, "check_output", collect)
    job = preflight.digest({"training": "test"})
    tid = board.register(job, "Checkpoint results for test", None, prefix="train")
    assert follow.collect("test")["status"] == "complete"
    assert events == ["dispatch", "collect", "dispatch"]
    assert isolate.tasks[tid]["task"]["state"] == "completed"


def test_partial_wave_does_not_fragment_second_lane(monkeypatch):
    monkeypatch.setattr(submit, "_busy_gpu_indices", lambda _: set())
    slots = sweep.free_slots(configuration(max_gpus=6), 6)
    assert [lane for lane, _ in slots[:6]] == ["lane0"] * 4 + ["scout0"] * 2


def test_fresh_lock_without_metadata_is_not_stale(monkeypatch):
    monkeypatch.setattr(submit, "_busy_gpu_indices", lambda _: set())
    monkeypatch.setattr(submit, "_read_lane_lock", lambda _: {})

    def collision(host, cmd, **kw):
        assert "mkdir" in cmd
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(submit, "_ssh", collision)
    assert not submit._try_claim_lane("lane0", "probe", "/checkout")


def test_compare_fresh_matched_evidence_only():
    def record(label, *, duration=4, seed=42, cached=False):
        spec = configuration(param="w_d=0.35", seed=seed, replicate=label)
        job = spec["job"]
        out = sweep.location(job)
        out.mkdir(parents=True)
        sweep.write(out / "plan.json", spec)
        point = success(sweep.task_list(spec)[0])
        point.update(slot="gpu-130:1", gpu="4090", dispatched=0.2, finished=duration, cached=cached)
        point["rows"][0].update(calls=4, penetrations=0, gap=0, rotation_deg=0, disp=duration / 4)
        sweep.write(out / "summary.json", dict(status="complete", job=job, results=[point], wall_s=duration))
        return job

    control = record("control")
    result = compare_sweeps.compare([control, record("fresh", duration=2)])["runs"][1]
    assert result["speedup"] == 2 and not result["guard_changes"]
    assert result["max_abs_delta"]["disp"] == 0.5
    with pytest.raises(ValueError, match="Cached"):
        compare_sweeps.compare([control, record("cache", cached=True)])
    with pytest.raises(ValueError, match="Mismatched"):
        compare_sweeps.compare([control, record("other", seed=43)])
