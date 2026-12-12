"""Exercise scheduling and failure paths without touching the cluster or its ledger."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from scripts.cluster import autobench, screen, submit

pytestmark = pytest.mark.cpu


def test_rollout_uses_full_free_travel_and_never_rejects_low_motion():
    problem = SimpleNamespace(
        device="cpu", manifest=SimpleNamespace(num_frames=3, tier=1), pinned=torch.tensor([False, True])
    )
    solver = SimpleNamespace(
        name="test",
        is_learned=True,
        reset_scene=lambda p: None,
        solve_step=lambda p, x, y: SimpleNamespace(positions=y, exploded=False),
    )
    ref = torch.zeros(4, 2, 3)
    ref[:, 0, 0] = torch.arange(4)
    ref[:, 1, 0] = torch.arange(4) * 100
    with pytest.raises(ValueError):
        screen.BoundedRollout(solver, problem, ref[:-1])
    proxy = screen.BoundedRollout(solver, problem, ref)
    proxy.reset_scene(problem)
    proxy.solve_step(problem, ref[0], ref[0])
    proxy.solve_step(problem, ref[0], ref[2])  # exceeds one reference frame but not all three
    with pytest.raises(screen.Overshoot) as exc:
        proxy.solve_step(problem, ref[2], -ref[2])
    assert exc.value.args == (3, 2.0)
    for tier in (0, 1):
        problem.manifest.tier = tier
        proxy = screen.BoundedRollout(solver, problem, ref if tier == 0 else ref * 0)
        proxy.reset_scene(problem)
        proxy.solve_step(problem, ref[0], 100 * ref[1])


@pytest.mark.parametrize(("outcomes", "passed"), [([False, True], True), ([False, False], False), ([True], True)])
def test_failure_requires_unmodified_confirmation(monkeypatch, tmp_path, outcomes, passed):
    calls = []

    def trial(*args, bounded):
        calls.append(bounded)
        return dict(passed=outcomes[len(calls) - 1], ckpt_sha256="a", ref_sha256="b", spec_sha256="c")

    monkeypatch.setattr(screen, "trial", trial)
    result = screen.screen(tmp_path, "x", 30, None, "cpu", tmp_path / "screen.json")
    assert result["passed"] is passed
    assert result["disagreement"] == (outcomes == [False, True])
    assert calls == [True, False][: len(outcomes)]


def notices(out, steps, patience=2):
    events = out / "auto_bench"
    events.mkdir()
    for step in steps:
        ckpt = f"weights_{step:06d}.pt"
        (out / ckpt).write_text(str(step))
        autobench.publish(
            events / f"{step:09d}.ready",
            dict(step=step, ckpt=ckpt, scene="x", k=30, patience=patience, created=time.time()),
        )
    (events / "done").touch()
    return SimpleNamespace(out=out, mode="funnel", idle_timeout=10)


def test_watch_promotion_errors_patience_and_replay(tmp_path, monkeypatch):
    args = notices(tmp_path, [150, 250, 500, 550, 600, 750])
    calls = []

    def fake_run(args, cmd, log):
        calls.append(log)
        if "nedo.bench_v2.unified" in cmd:
            assert "--scenes" not in cmd and cmd[cmd.index("--profile") + 1] == "extended"
            name = cmd[cmd.index("--name") + 1]
            autobench.publish(
                log.parent / "bench_summary.json",
                {
                    "profile": "extended",
                    "ckpt": cmd[cmd.index("--ckpt") + 1],
                    "by_k": {k: {"reports": {name: {"stage1_pass": k == "30"}}} for k in ["15", "30"]},
                },
            )
        else:
            ckpt = Path(cmd[cmd.index("--ckpt") + 1])
            step = int(ckpt.read_text())
            if step == 250:
                raise RuntimeError("no device")
            autobench.publish(
                Path(cmd[-1]),
                dict(
                    passed=step == 550,
                    attempts=2,
                    profile="extended",
                    k=30,
                    scene="x",
                    ckpt_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                ),
            )

    monkeypatch.setattr(autobench, "run_gpu", fake_run)
    autobench.watch(args)
    events = tmp_path / "auto_bench"
    assert (events / "000000250.error.json").exists()
    assert not (tmp_path / "bench_000250/decision.json").exists()
    assert json.loads((events / "stop.json").read_text())["step"] == 750
    full = json.loads((tmp_path / "bench_000550/full.json").read_text())
    assert full["status"] == "complete" and not full["stage1_pass"]
    assert len(calls) == 7
    autobench.watch(args)
    assert len(calls) == 8 and calls[-1].parent.name == "bench_000250"


def test_malformed_screen_never_prunes(tmp_path, monkeypatch):
    args = notices(tmp_path, [1, 2], patience=1)

    def fake_run(args, cmd, log):
        autobench.publish(Path(cmd[-1]), {"passed": False})

    monkeypatch.setattr(autobench, "run_gpu", fake_run)
    autobench.watch(args)
    assert not (tmp_path / "auto_bench/stop.json").exists()
    assert len(list((tmp_path / "auto_bench").glob("*.error.json"))) == 2


def test_direct_profile_bypasses_screen(tmp_path, monkeypatch):
    args = notices(tmp_path, [100])
    args.mode = "fast"
    calls = []

    def fail(args, cmd, log):
        calls.append(cmd)
        raise RuntimeError("busy")

    monkeypatch.setattr(autobench, "run_gpu", fail)
    autobench.watch(args)
    assert len(calls) == 1 and "fast" in calls[0]
    assert json.loads((tmp_path / "bench_000100/full.json").read_text())["status"] == "error"
    assert not (tmp_path / "auto_bench/stop.json").exists()


def test_eval_lease_excludes_training_and_other_workers(monkeypatch, tmp_path):
    monkeypatch.setattr(autobench, "available", lambda dev, lane_lock: True)
    lock = tmp_path / "training"
    with autobench.reserve(["901", "902"], lock) as first, autobench.reserve(["901", "902"], lock) as second:
        assert (first, second) == ("901", "902")
    lock.mkdir()
    with pytest.raises(RuntimeError), autobench.reserve(["901"], lock):
        pytest.fail("training lease ignored")
    monkeypatch.setattr(
        submit,
        "_ssh",
        lambda *a, **kw: SimpleNamespace(stdout="1, uuid, 0 MiB\n---\n---\n/tmp/nedo-autobench-1.lock\n"),
    )
    assert submit._busy_gpu_indices("gpu-133") == {1}


def test_queue_and_direct_render_match(monkeypatch):
    commands = []

    def ssh(host, cmd, **kwargs):
        commands.append((host, cmd))
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(submit, "_ssh", ssh)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "/checkout")
    submit.main(
        [
            "queue",
            "add",
            "--enqueue-only",
            "--name",
            "queued",
            "--target",
            "scout0",
            "--auto-bench",
            "funnel",
            "--",
            "--",
            "--save-every",
            "150",
        ]
    )
    assert any(host == "gpu-133" and "autobench.py" in cmd and "--devices 1,2,3" in cmd for host, cmd in commands)
    job = json.loads(commands[-1][1].split("<<'QEOF'\n")[1].split("\nQEOF")[0])
    assert job["train_args"] == ["--save-every", "150", "--auto-bench", "funnel"]
    for train_args in [job["train_args"], ["--", "--", "--save-every", "150"]]:
        script = submit._render_run_sh(
            lane="scout0",
            host="gpu-131",
            devs="1,2,6",
            port=29914,
            checkout="/checkout",
            out_dir="/run",
            train_args=train_args,
            auto_bench="funnel",
        )
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        assert script.count("--save-every 150 --auto-bench funnel") == 1
        assert "touch /run/auto_bench/done" in script
        assert "001000" not in script
        compile(script.split("<<'QPY'\n")[1].split("\nQPY")[0], "queue", "exec")


def test_outcome_requires_complete_promotions(tmp_path):
    notices(tmp_path, [250])
    dest = tmp_path / "bench_000250"
    dest.mkdir()
    assert autobench.outcome(tmp_path)["status"] == "error"
    record = dict(step=250, action="promote", git_sha="aa", ckpt_sha256="bb")
    autobench.publish(dest / "decision.json", record)
    assert autobench.outcome(tmp_path)["errors"] == [250]
    autobench.publish(dest / "full.json", {**record, "status": "complete", "gates": {"30": False}})
    result = autobench.outcome(tmp_path)
    assert result["status"] == "complete"
    assert not result["decisions"][0]["gates"]["30"]
