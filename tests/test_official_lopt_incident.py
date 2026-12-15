"""Unit and cluster-GPU tests for first-incident capture and offline standalone replay."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from research.official_lopt.incident import (
    CAPTURE_SCHEMA,
    INCIDENT_DIRNAME,
    MANIFEST_FILENAME,
    REPLAY_PROTOCOL,
    SNAPSHOT_FILENAME,
    classify_step_outcomes,
    compute_input_digests,
    evaluate_bad_edges,
    evaluate_replay_comparison,
    finalize_incident_capture,
    load_and_verify_bundle,
    maybe_capture_incident_pre_step,
)
from research.official_lopt.protocol import PINS, ROOT, sha
from research.official_lopt.sampling import SPLIT, Exposure, scheduled_slots
from research.official_lopt.train import _measure_peak
from research.official_lopt.training_log import SCHEMA, Accounting, audit, capture_slots, step_record
from scripts.research.training_incidents import incidents


@dataclass
class _FakeMaterial:
    density: float = 0.2
    tri_ke: float = 10.0
    tri_ka: float = 20.0
    edge_ke: float = 1e-3
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass
class _FakeSequence:
    rest: torch.Tensor
    faces: torch.Tensor
    initial_positions: torch.Tensor
    body: torch.Tensor
    body_faces: torch.Tensor
    pin_mask: torch.Tensor
    pin_frames: torch.Tensor | None
    dt: float
    garment: str

    @property
    def num_steps(self) -> int:
        return int(len(self.body) - 1)


@dataclass
class _FakeHistory:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor


@dataclass
class _FakeBodyContact:
    points: torch.Tensor
    displacement: torch.Tensor
    face_ids: torch.Tensor
    barycentric: torch.Tensor
    outward_normals: torch.Tensor
    clearance: torch.Tensor
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor


@dataclass
class _FakeContactPairs:
    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    edge_a: torch.Tensor
    edge_b: torch.Tensor


@dataclass
class _FakeContactSnapshot:
    reference: torch.Tensor
    contacts: _FakeContactPairs


@dataclass
class _FakeState:
    positions: torch.Tensor
    velocity: torch.Tensor
    previous_velocity: torch.Tensor | None
    history: _FakeHistory
    candidate: torch.Tensor
    inertial: torch.Tensor
    iteration: int
    frame: int
    collision_snapshot: _FakeContactSnapshot
    body_contact: _FakeBodyContact


@dataclass
class _FakeControl:
    body_current: torch.Tensor
    body_next: torch.Tensor
    pin_targets: torch.Tensor | None = None
    attachment_targets: torch.Tensor | None = None


class _FakeModel:
    def __init__(self, rest: torch.Tensor, edges: torch.Tensor, pinned: torch.Tensor):
        self.rest = rest
        self.edges = edges
        self.rest_edge_length = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
        self.pinned = pinned
        self.material = _FakeMaterial()
        self.vertex_mass = torch.full((len(rest),), 0.25, dtype=torch.float32)

    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        start, end = self.edges.T
        return (positions[..., end, :] - positions[..., start, :]).norm(dim=-1) / self.rest_edge_length


class _FakeNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float32))


def _make_episode(
    *,
    garment: str = "dress",
    frame: int = 0,
    iteration: int = 0,
    iterations: int = 10,
    num_steps: int = 2,
    seed: int = 0,
    cached_grad: torch.Tensor | None = None,
    cached_grad_key: tuple[float, float] | None = None,
) -> SimpleNamespace:
    gen = torch.Generator().manual_seed(seed + 11)
    rest = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=torch.int64)
    edges = torch.tensor([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]], dtype=torch.int64)
    pinned = torch.tensor([True, False, False, False], dtype=torch.bool)
    body = torch.randn((num_steps + 1, 3, 3), generator=gen, dtype=torch.float32)
    body_faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    seq = _FakeSequence(
        rest=rest,
        faces=faces,
        initial_positions=rest.clone(),
        body=body,
        body_faces=body_faces,
        pin_mask=pinned,
        pin_frames=None,
        dt=1.0 / 300.0,
        garment=garment,
    )
    model = _FakeModel(rest, edges, pinned)
    pos = rest + 0.01 * torch.randn(rest.shape, generator=gen, dtype=torch.float32)
    vel = torch.zeros_like(pos)
    hist = _FakeHistory(
        last_gradient=torch.zeros(1, 4, 3),
        last_update=torch.zeros(1, 4, 3),
        log_scale=torch.full((1, 1, 3), -9.0),
    )
    bc = _FakeBodyContact(
        points=torch.zeros(4, 3),
        displacement=torch.zeros(4, 3),
        face_ids=torch.zeros(4, dtype=torch.int64),
        barycentric=torch.zeros(4, 3),
        outward_normals=torch.zeros(4, 3),
        clearance=torch.ones(4),
        collision_points=torch.zeros(4, 1, 3),
        collision_displacement=torch.zeros(4, 1, 3),
        collision_normals=torch.zeros(4, 1, 3),
    )
    pairs = _FakeContactPairs(
        vertex_ids=torch.tensor([1], dtype=torch.int32),
        face_ids=torch.tensor([0], dtype=torch.int32),
        edge_a=torch.empty(0, dtype=torch.int32),
        edge_b=torch.empty(0, dtype=torch.int32),
    )
    state = _FakeState(
        positions=pos,
        velocity=vel,
        previous_velocity=vel.clone(),
        history=hist,
        candidate=pos.clone(),
        inertial=pos.clone(),
        iteration=iteration,
        frame=frame,
        collision_snapshot=_FakeContactSnapshot(pos.clone(), pairs),
        body_contact=bc,
    )
    control = _FakeControl(body_current=body[frame], body_next=body[frame + 1])
    solver = SimpleNamespace(model=model, config=SimpleNamespace(iterations=iterations))
    cache = SimpleNamespace(grad=cached_grad, grad_key=cached_grad_key)
    return SimpleNamespace(
        sequence=seq,
        solver=solver,
        state=state,
        control=control,
        cloth_contact=True,
        _cache=cache,
    )


def _make_cfg_and_meta(
    *,
    arch: str = "official",
    steps: int = 2,
    pool_size: int = 3,
    batch_size: int = 3,
    seed: int = 317,
) -> tuple[SimpleNamespace, dict]:
    cfg_dict = {
        "seed": seed,
        "physics": {
            "dt": 1.0 / 300.0,
            "gravity": 9.81,
            "damping_rate": 0.0,
            "body_contact_radius": 0.002,
            "body_contact_stiffness": 1000.0,
            "cloth_contact_radius": 0.002,
            "cloth_contact_stiffness": 1000.0,
            "friction_eps": 0.01,
        },
        "solver": {"iterations": 10, "filter_rings": 2},
        "train": {
            "steps": steps,
            "pool_size": pool_size,
            "batch_size": batch_size,
            "max_edge_ratio": 4.0,
            "max_bad_edge_fraction": 0.05,
        },
    }
    cfg = SimpleNamespace(
        train=SimpleNamespace(max_edge_ratio=4.0, max_bad_edge_fraction=0.05),
        to_dict=lambda: cfg_dict,
    )
    meta = {
        "event": "start",
        "schema": SCHEMA,
        "sampling": SPLIT,
        "source_sha256": PINS["source_sha256"],
        "sampler_sha256": sha(Path("research/official_lopt/sampling.py")),
        "trainer_sha256": sha(Path("research/official_lopt/train.py")),
        "model_source_sha256": None if arch == "official" else sha(Path("research/official_lopt/models.py")),
        "data_sha256": "b" * 64,
        "train_yaml_sha256": PINS["train_yaml_sha256"],
        "config": cfg_dict,
        "seed": seed,
        "ema_decay": 0.998,
        "log_every": steps,
        "save_every": steps,
        "batch_size": batch_size,
        "pool_size": pool_size,
        "start_resets": 0,
        "resume_sha256": None,
        "arch": arch,
        "model_config": {"width": 16, "depth": 1, "initial_scale": 1e-4},
        "curriculum": "official",
        "parameters": 6,
        "device": "cpu",
        "gpu_name": "unit-test-cpu",
        "sequences": 1,
        "step": 0,
        "total_steps": steps,
        "capture_first_incident": True,
    }
    return cfg, meta


def _step_result(positions: torch.Tensor, energy: float) -> SimpleNamespace:
    history = _FakeHistory(
        last_gradient=torch.zeros(1, len(positions), 3),
        last_update=torch.full((1, len(positions), 3), 0.1),
        log_scale=torch.zeros(1, 1, 3),
    )
    return SimpleNamespace(positions=positions, history=history, energy=torch.tensor(energy))


def _apply_pool_outcome(pool, selected, completed, finite, edge_checks, step):
    completed_ids = {s for s, _ in completed}
    for slot in selected:
        if slot not in completed_ids:
            pool.episodes[slot] = _make_episode(seed=100 + slot + step)
            pool.resets += 1
    if completed and finite:
        for slot, res in completed:
            ep = pool.episodes[slot]
            ep.state.candidate = res.positions.detach()
            ep.state.history = res.history
            ep.state.iteration += 1
            if slot in edge_checks:
                if edge_checks[slot]["failed"]:
                    pool.episodes[slot] = _make_episode(seed=200 + slot + step)
                    pool.resets += 1
                else:
                    ep.state.frame += 1
                    ep.state.iteration = 0
                    if ep.state.frame == ep.sequence.num_steps:
                        pool.episodes[slot] = _make_episode(seed=300 + slot + step)
                        pool.resets += 1
    elif not finite:
        for slot, _ in completed:
            pool.episodes[slot] = _make_episode(seed=400 + slot + step)
            pool.resets += 1


def _write_run_files(
    run_dir: Path,
    meta: dict,
    events: list[dict],
    resets: int,
    first_incident_capture: dict | None,
    window_resets: dict[int, int] | None = None,
) -> None:
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    (run_dir / "attempts.jsonl").write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
    book = Accounting(meta)
    rows = []
    for e in events:
        book.add(e)
        if e["step"] == 1 or e["step"] % meta["log_every"] == 0 or e["step"] == meta["total_steps"]:
            r_count = resets if e["step"] == events[-1]["step"] else (window_resets or {}).get(e["step"], 0)
            rows.append(book.close_window(r_count))
    (run_dir / "train.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    weights = run_dir / f"weights_{meta['total_steps']:06d}.pt"
    weights.write_bytes(b"unit-test-weights")
    summary = {
        "arch": meta["arch"],
        "model_config": meta["model_config"],
        "curriculum": meta["curriculum"],
        "parameters": meta["parameters"],
        **book.summary(),
        "sha256": {
            name: sha(run_dir / name)
            for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights.name)
        },
        "first_incident_capture": first_incident_capture,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def test_no_incident_capture_avoids_model_copy_on_normal_and_horizon_steps():
    cfg, meta = _make_cfg_and_meta(steps=5)
    net = _FakeNet()
    net.w.grad = torch.ones_like(net.w)
    net.b.grad = torch.ones_like(net.b)
    # Slot 0 is finishing final frame (horizon), slot 1 is mid-frame, slot 2 is finishing frame 0 cleanly.
    pool = SimpleNamespace(
        episodes=[
            _make_episode(frame=1, iteration=9, iterations=10, num_steps=2, seed=0),
            _make_episode(frame=0, iteration=3, iterations=10, num_steps=2, seed=1),
            _make_episode(frame=0, iteration=9, iterations=10, num_steps=2, seed=2),
        ],
        resets=0,
    )
    selected = scheduled_slots(meta["seed"], 1, 3, 3)
    before = capture_slots(pool, selected)
    exp = Exposure().fingerprint(before)
    completed = [(i, _step_result(pool.episodes[i].sequence.rest.clone(), 1.0 + i)) for i in selected]
    losses = torch.tensor([1.0 + i for i in selected])

    state_dict_calls = 0
    orig_state_dict = net.state_dict

    def spy_state_dict(*args, **kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return orig_state_dict(*args, **kwargs)

    with patch.object(net, "state_dict", side_effect=spy_state_dict):
        pending = maybe_capture_incident_pre_step(
            step=1,
            selected=selected,
            pool=pool,
            network=net,
            completed=completed,
            losses=losses,
            finite=True,
            scale=0.1,
            body_stiffness=100.0,
            cloth_stiffness=100.0,
            exposure_sha256=exp,
            meta=meta,
            cfg=cfg,
        )
    assert pending is None
    assert state_dict_calls == 0


@pytest.mark.parametrize(
    "scenario",
    ["invalid_proposal", "all_invalid", "nonfinite_gradient", "bad_edges_with_horizon", "mixed_invalid_and_bad_edges"],
)
def test_capture_finalize_and_audit_compatibility(tmp_path: Path, scenario: str):
    cfg, meta = _make_cfg_and_meta(steps=1)
    net = _FakeNet()
    net.w.grad = torch.tensor([[0.5, -0.25], [0.1, 0.2]], dtype=torch.float32)
    net.b.grad = torch.tensor([0.05, -0.05], dtype=torch.float32)

    pool = SimpleNamespace(
        episodes=[
            _make_episode(frame=1, iteration=9, iterations=10, num_steps=2, seed=0),
            _make_episode(
                frame=0,
                iteration=9,
                iterations=10,
                num_steps=2,
                seed=1,
                cached_grad=torch.full((4, 3), 0.25),
                cached_grad_key=(100.0, 100.0),
            ),
            _make_episode(frame=0, iteration=4, iterations=10, num_steps=2, seed=2),
        ],
        resets=0,
    )
    selected = scheduled_slots(meta["seed"], 1, 3, 3)
    before = capture_slots(pool, selected)
    exp = Exposure().fingerprint(before)

    normal_pos = pool.episodes[0].sequence.rest.clone()
    stretched_pos = normal_pos * 10.0  # edge ratio = 10 > 4.0 on all edges -> bad_edges

    finite = True
    if scenario == "invalid_proposal":
        completed = [(s, _step_result(normal_pos, 2.0 + s)) for s in selected if s != 2]
        losses = torch.tensor([2.0 + s for s, _ in completed])
        expected_incidents = {"2": "invalid_proposal"}
    elif scenario == "all_invalid":
        completed = []
        losses = None
        net.w.grad.zero_()
        net.b.grad.zero_()
        expected_incidents = {str(s): "invalid_proposal" for s in selected}
    elif scenario == "nonfinite_gradient":
        completed = [(s, _step_result(normal_pos, 3.0 + s)) for s in selected]
        losses = torch.tensor([3.0 + s for s, _ in completed])
        net.w.grad[0, 1] = float("nan")
        finite = False
        expected_incidents = {str(s): "nonfinite_gradient" for s in selected}
    elif scenario == "bad_edges_with_horizon":
        completed = [
            (s, _step_result(stretched_pos if s == 1 else normal_pos, 4.0 + s))
            for s in selected
        ]
        losses = torch.tensor([4.0 + s for s, _ in completed])
        expected_incidents = {"1": "bad_edges"}
    else:  # mixed_invalid_and_bad_edges
        completed = [
            (s, _step_result(stretched_pos if s == 1 else normal_pos, 5.0 + s))
            for s in selected
            if s != 2
        ]
        losses = torch.tensor([5.0 + s for s, _ in completed])
        expected_incidents = {"2": "invalid_proposal", "1": "bad_edges"}

    pending = maybe_capture_incident_pre_step(
        step=1,
        selected=selected,
        pool=pool,
        network=net,
        completed=completed,
        losses=losses,
        finite=finite,
        scale=0.1,
        body_stiffness=100.0,
        cloth_stiffness=100.0,
        exposure_sha256=exp,
        meta=meta,
        cfg=cfg,
    )
    assert pending is not None
    assert pending.incident_resets == expected_incidents

    edge_checks = evaluate_bad_edges(pool.episodes, completed, 4.0, 0.05) if (completed and finite) else {}
    _apply_pool_outcome(pool, selected, completed, finite, edge_checks, step=1)
    event = step_record(1, before, pool, completed, losses, finite)
    event["exposure_sha256"] = exp
    _measure_peak(event, None, completed, before)

    cap_info = finalize_incident_capture(tmp_path, pending, event)
    assert cap_info["step"] == 1
    assert cap_info["incident_resets"] == expected_incidents
    assert (tmp_path / INCIDENT_DIRNAME / SNAPSHOT_FILENAME).is_file()
    assert (tmp_path / INCIDENT_DIRNAME / MANIFEST_FILENAME).is_file()

    # Run directory must still pass training_log.audit() and training_incidents.incidents().
    event_for_log = dict(event)
    _write_run_files(tmp_path, meta, [event_for_log], pool.resets, cap_info)
    audited = audit(tmp_path)
    assert audited["training_status"] == "review_required"
    indexed = incidents(tmp_path)
    assert indexed["abnormal_resets"] == len(expected_incidents)

    # Verify bundle loads cleanly with weights_only=True and verifies parent logs.
    bundle_dir, manifest, snapshot, run_log, prov = load_and_verify_bundle(
        tmp_path, verify_official_source=False
    )
    assert bundle_dir == tmp_path / INCIDENT_DIRNAME
    assert manifest["schema"] == CAPTURE_SCHEMA
    assert snapshot["step"] == 1
    assert run_log["meta_verified"] and run_log["attempts_verified"] and run_log["summary_verified"]
    assert run_log["is_first_incident_in_log"] is True
    assert prov["source_sha256_match"] is True

    # Cached grad active detection on slot 1 (key=(100.0, 100.0)).
    assert 1 in manifest["input_digests"]["cached_grad_active_slots"]
    assert 0 not in manifest["input_digests"]["cached_grad_active_slots"]


def test_replay_comparison_exact_drift_and_honest_non_reproduction(tmp_path: Path):
    cfg, meta = _make_cfg_and_meta(steps=1)
    net = _FakeNet()
    net.w.grad = torch.tensor([[0.5, -0.25], [0.1, 0.2]], dtype=torch.float32)
    net.b.grad = torch.tensor([0.05, -0.05], dtype=torch.float32)
    pool = SimpleNamespace(
        episodes=[
            _make_episode(frame=0, iteration=9, iterations=10, num_steps=2, seed=0),
            _make_episode(frame=0, iteration=4, iterations=10, num_steps=2, seed=1),
            _make_episode(frame=0, iteration=2, iterations=10, num_steps=2, seed=2),
        ],
        resets=0,
    )
    selected = scheduled_slots(meta["seed"], 1, 3, 3)
    before = capture_slots(pool, selected)
    exp = Exposure().fingerprint(before)

    normal_pos = pool.episodes[0].sequence.rest.clone()
    stretched_pos = normal_pos * 10.0
    completed = [(s, _step_result(stretched_pos if s == 0 else normal_pos, 10.0 + s)) for s in selected]
    losses = torch.tensor([10.0 + s for s, _ in completed])

    pending = maybe_capture_incident_pre_step(
        step=1,
        selected=selected,
        pool=pool,
        network=net,
        completed=completed,
        losses=losses,
        finite=True,
        scale=1.0,
        body_stiffness=1000.0,
        cloth_stiffness=1000.0,
        exposure_sha256=exp,
        meta=meta,
        cfg=cfg,
    )
    assert pending is not None
    edge_checks = evaluate_bad_edges(pool.episodes, completed, 4.0, 0.05)
    pre_episodes = [pool.episodes[i] for i in range(3)]
    _apply_pool_outcome(pool, selected, completed, True, edge_checks, step=1)
    event = step_record(1, before, pool, completed, losses, True)
    event["exposure_sha256"] = exp
    _measure_peak(event, None, completed, before)
    cap_info = finalize_incident_capture(tmp_path, pending, event)
    _write_run_files(tmp_path, meta, [event], pool.resets, cap_info)

    _, manifest, snapshot, run_log, prov = load_and_verify_bundle(tmp_path, verify_official_source=False)
    # Restore pre-step iteration=9 on slot 0 for replay classification checks.
    pre_episodes[0].state.iteration = 9
    pre_episodes[1].state.iteration = 4
    pre_episodes[2].state.iteration = 2
    input_checks = {
        "step_matches": True,
        "selected_matches": True,
        "exposure_sha256_matches": True,
        "weights_sha256_matches": True,
        "state_sha256_matches": True,
        "cached_grad_slots_match": True,
        "stiffness_matches": True,
        "all_match": True,
    }
    mass_drift = {"bit_exact": True, "max_abs": 0.0, "restored_exact_mass": True, "per_slot": {}}
    runtime = {"device": "cpu", "gpu_name": "unit-test", "torch": torch.__version__, "cuda": None}

    def run_eval(rep_completed, rep_losses, rep_finite, rep_grads):
        rep_edges = evaluate_bad_edges(pre_episodes, rep_completed, 4.0, 0.05) if (rep_completed and rep_finite) else {}
        all_r, inc_r = classify_step_outcomes(selected, pre_episodes, rep_completed, rep_finite, rep_edges)
        return evaluate_replay_comparison(
            manifest=manifest,
            snapshot=snapshot,
            input_checks=input_checks,
            replayed_completed=rep_completed,
            replayed_losses=rep_losses,
            replayed_finite=rep_finite,
            replayed_param_grads=rep_grads,
            replayed_edge_stats=rep_edges,
            replayed_all_resets=all_r,
            replayed_incident_resets=inc_r,
            rebuilt_vertex_mass_drift=mass_drift,
            run_log_check=run_log,
            provenance_checks=prov,
            execution="live",
            strict_determinism=False,
            runtime_info=runtime,
        )

    exact_grads = {"w": net.w.grad.clone(), "b": net.b.grad.clone()}
    # 1) Exact reproduction
    rep_exact = run_eval(completed, losses, True, exact_grads)
    assert rep_exact["protocol"] == REPLAY_PROTOCOL
    assert rep_exact["status"] == "reproduced_exact"
    assert rep_exact["reproduced"] is True and rep_exact["exact"] is True
    assert rep_exact["mismatch_reasons"] == []
    assert rep_exact["drift"]["bit_exact"] is True
    assert rep_exact["drift"]["proposal_positions"]["max_abs"] == 0.0
    assert rep_exact["drift"]["param_gradients"]["max_abs"] == 0.0

    # 2) Reproduced with numerical drift (still triggers bad_edges on slot 0, tiny perturbation in outputs)
    drifted_completed = [
        (s, _step_result((stretched_pos if s == 0 else normal_pos) + 1e-4, 10.0 + s + 1e-3))
        for s in selected
    ]
    drifted_losses = losses + 1e-3
    drifted_grads = {"w": exact_grads["w"] + 2e-5, "b": exact_grads["b"]}
    rep_drift = run_eval(drifted_completed, drifted_losses, True, drifted_grads)
    assert rep_drift["status"] == "reproduced_with_drift"
    assert rep_drift["reproduced"] is True and rep_drift["exact"] is False
    assert rep_drift["drift"]["proposal_energy"]["max_abs"] == pytest.approx(1e-3, rel=1e-3)
    assert rep_drift["drift"]["proposal_positions"]["max_abs"] == pytest.approx(1e-4, rel=1e-2)
    assert rep_drift["drift"]["param_gradients"]["max_abs"] == pytest.approx(2e-5, rel=1e-2)

    # 3) Honest non-reproduction: replay passes edge check -> no incident at all!
    clean_completed = [(s, _step_result(normal_pos, 10.0 + s)) for s in selected]
    rep_missed = run_eval(clean_completed, losses, True, exact_grads)
    assert rep_missed["status"] == "not_reproduced"
    assert rep_missed["reproduced"] is False
    assert rep_missed["checks"]["incident_detected"] is False
    assert any("no abnormal incident" in m for m in rep_missed["mismatch_reasons"])

    # 4) Honest non-reproduction: replay produces different incident category (nonfinite_gradient instead of bad_edges)
    nan_grads = {"w": exact_grads["w"].clone(), "b": exact_grads["b"].clone()}
    nan_grads["w"][0, 0] = float("nan")
    rep_wrong_cat = run_eval(completed, losses, False, nan_grads)
    assert rep_wrong_cat["status"] == "not_reproduced"
    assert rep_wrong_cat["reproduced"] is False
    assert rep_wrong_cat["checks"]["categories_match"] is False
    assert rep_wrong_cat["checks"]["finite_gradient_match"] is False
    assert rep_wrong_cat["drift"]["param_gradients"]["nonfinite_params_match"] is False


def test_fail_closed_tamper_and_standalone_bundle_checks(tmp_path: Path):
    cfg, meta = _make_cfg_and_meta(steps=2)
    net = _FakeNet()
    net.w.grad = torch.ones_like(net.w)
    net.b.grad = torch.ones_like(net.b)

    pool = SimpleNamespace(episodes=[_make_episode(seed=i) for i in range(3)], resets=0)
    # Step 1: clean
    s1 = scheduled_slots(meta["seed"], 1, 3, 3)
    b1 = capture_slots(pool, s1)
    e1_exp = Exposure().fingerprint(b1)
    c1 = [(i, _step_result(pool.episodes[i].sequence.rest.clone(), 1.0 + i)) for i in s1]
    l1 = torch.tensor([1.0 + i for i in s1])
    _apply_pool_outcome(pool, s1, c1, True, {}, step=1)
    ev1 = step_record(1, b1, pool, c1, l1, True)
    ev1["exposure_sha256"] = e1_exp
    _measure_peak(ev1, None, c1, b1)

    # Step 2: invalid_proposal on slot 0
    s2 = scheduled_slots(meta["seed"], 2, 3, 3)
    b2 = capture_slots(pool, s2)
    e2_exp = Exposure().fingerprint(b2)
    c2 = [(i, _step_result(pool.episodes[i].sequence.rest.clone(), 2.0 + i)) for i in s2 if i != 0]
    l2 = torch.tensor([2.0 + i for i, _ in c2])
    pending = maybe_capture_incident_pre_step(
        step=2,
        selected=s2,
        pool=pool,
        network=net,
        completed=c2,
        losses=l2,
        finite=True,
        scale=0.1,
        body_stiffness=100.0,
        cloth_stiffness=100.0,
        exposure_sha256=e2_exp,
        meta=meta,
        cfg=cfg,
    )
    assert pending is not None
    _apply_pool_outcome(pool, s2, c2, True, {}, step=2)
    ev2 = step_record(2, b2, pool, c2, l2, True)
    ev2["exposure_sha256"] = e2_exp
    _measure_peak(ev2, None, c2, b2)
    cap_info = finalize_incident_capture(tmp_path, pending, ev2)
    _write_run_files(tmp_path, meta, [ev1, ev2], pool.resets, cap_info, window_resets={1: 0})

    # Standalone copy away from parent logs still validates snapshot integrity and marks run_log unchecked.
    standalone = tmp_path / "isolated" / "copied_bundle"
    shutil.copytree(tmp_path / INCIDENT_DIRNAME, standalone)
    _, _, _, standalone_log, _ = load_and_verify_bundle(standalone, verify_official_source=False)
    assert standalone_log["checked"] is False

    # Missing bundle fails closed.
    with pytest.raises(FileNotFoundError, match="no incident capture manifest"):
        load_and_verify_bundle(tmp_path / "nonexistent", verify_official_source=False)

    # Corrupt snapshot bytes -> SHA-256 mismatch.
    snap_path = standalone / SNAPSHOT_FILENAME
    orig_snap = snap_path.read_bytes()
    snap_path.write_bytes(orig_snap + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_bundle(standalone, verify_official_source=False)
    snap_path.write_bytes(orig_snap)

    # Tampered attempts.jsonl claiming an earlier incident at step 1 -> rejected.
    attempts_path = tmp_path / "attempts.jsonl"
    orig_attempts = attempts_path.read_text()
    tampered_ev1 = {**ev1, "anomalies": [[0, "dress", 0, 0, 10]], "reset": {"0": "bad_edges"}}
    attempts_path.write_text(json.dumps(tampered_ev1) + "\n" + json.dumps(ev2) + "\n")
    with pytest.raises(ValueError, match="not the first incident"):
        load_and_verify_bundle(tmp_path, verify_official_source=False)
    attempts_path.write_text(orig_attempts)

    # Tampered summary.json first_incident_capture -> rejected.
    summary_path = tmp_path / "summary.json"
    summary_data = json.loads(summary_path.read_text())
    summary_data["first_incident_capture"]["step"] = 999
    summary_path.write_text(json.dumps(summary_data))
    with pytest.raises(ValueError, match="summary.json first_incident_capture disagrees"):
        load_and_verify_bundle(tmp_path, verify_official_source=False)


def test_incident_cli_exit_codes_and_output_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    from research.official_lopt import incident as mod

    report_ok = {"protocol": REPLAY_PROTOCOL, "status": "reproduced_exact", "reproduced": True}
    report_miss = {"protocol": REPLAY_PROTOCOL, "status": "not_reproduced", "reproduced": False}
    out_file = tmp_path / "replay_report.json"

    monkeypatch.setattr(mod, "replay_incident", lambda *a, **kw: report_ok)
    monkeypatch.setattr(sys, "argv", ["incident", str(tmp_path), "--out", str(out_file)])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0
    assert json.loads(out_file.read_text()) == report_ok
    assert json.loads(capsys.readouterr().out) == report_ok

    # Refusing to overwrite existing --out returns exit code 2.
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 2

    # Non-reproduction returns exit code 1 with full JSON on stdout.
    monkeypatch.setattr(mod, "replay_incident", lambda *a, **kw: report_miss)
    monkeypatch.setattr(sys, "argv", ["incident", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out) == report_miss

    # Invalid capture raises -> exit code 2.
    def _boom(*a, **kw):
        raise ValueError("corrupt bundle")

    monkeypatch.setattr(mod, "replay_incident", _boom)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 2


def test_input_digests_detect_state_change():
    net = _FakeNet()
    state_dict = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ep = _make_episode(seed=5)
    from research.official_lopt.incident import _serialize_episode

    rec_a = _serialize_episode(0, ep)
    ep.state.candidate = ep.state.candidate + 1e-5
    rec_b = _serialize_episode(0, ep)

    d_a = compute_input_digests(
        network_state=state_dict,
        episode_records=[rec_a],
        exposure_sha256="a" * 64,
        body_stiffness=100.0,
        cloth_stiffness=100.0,
    )
    d_b = compute_input_digests(
        network_state=state_dict,
        episode_records=[rec_b],
        exposure_sha256="a" * 64,
        body_stiffness=100.0,
        cloth_stiffness=100.0,
    )
    assert d_a["state_sha256"] != d_b["state_sha256"]


@pytest.mark.cuda
def test_real_train_capture_and_offline_incident_replay_on_cluster(tmp_path: Path):
    """End-to-end cluster GPU test: capture a real first incident and replay it offline in a fresh process."""
    if not ROOT.is_dir():
        pytest.skip("official assets are provisioned on the cluster")

    # 1) Clean short run with --capture-first-incident should produce no incident bundle when healthy.
    clean_dir = tmp_path / "clean_run"
    clean_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "research.official_lopt.train",
            "--arch",
            "official",
            "--width",
            "32",
            "--depth",
            "1",
            "--steps",
            "3",
            "--lr",
            "1e-4",
            "--min-lr",
            "1e-4",
            "--log-every",
            "3",
            "--save-every",
            "3",
            "--capture-first-incident",
            "--out",
            str(clean_dir),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert clean_proc.returncode == 0, clean_proc.stdout + clean_proc.stderr
    clean_summary = json.loads((clean_dir / "summary.json").read_text())
    assert clean_summary["first_incident_capture"] is None
    assert not (clean_dir / INCIDENT_DIRNAME).exists()
    assert audit(clean_dir)["training_status"] == "no_recorded_rejections"

    # 2) Deliberately unstable LR to trigger a real incident within a few steps and capture it.
    incident_run = tmp_path / "incident_run"
    train_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "research.official_lopt.train",
            "--arch",
            "equiv_minimal",
            "--width",
            "32",
            "--depth",
            "1",
            "--steps",
            "25",
            "--lr",
            "0.5",
            "--min-lr",
            "0.5",
            "--log-every",
            "25",
            "--save-every",
            "25",
            "--capture-first-incident",
            "--out",
            str(incident_run),
        ],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert train_proc.returncode == 0, train_proc.stdout + train_proc.stderr
    audited = audit(incident_run)
    assert audited["training_status"] == "review_required"
    indexed = incidents(incident_run)
    assert indexed["abnormal_resets"] >= 1
    first_step = indexed["events"][0]["step"]

    summary = json.loads((incident_run / "summary.json").read_text())
    cap = summary["first_incident_capture"]
    assert cap is not None and cap["step"] == first_step
    assert (incident_run / INCIDENT_DIRNAME / SNAPSHOT_FILENAME).is_file()
    assert (incident_run / INCIDENT_DIRNAME / MANIFEST_FILENAME).is_file()

    # 3) Offline standalone replay in a fresh subprocess (both live and dynamic modes).
    for mode in ("live", "dynamic"):
        replay_out = tmp_path / f"replay_{mode}.json"
        replay_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "research.official_lopt.incident",
                str(incident_run),
                "--execution",
                mode,
                "--out",
                str(replay_out),
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert replay_proc.returncode in (0, 1), replay_proc.stdout + replay_proc.stderr
        report = json.loads(replay_out.read_text())
        assert json.loads(replay_proc.stdout) == report
        assert report["protocol"] == REPLAY_PROTOCOL
        assert report["step"] == first_step
        assert report["execution"] == mode
        assert report["checks"]["step_matches"] is True
        assert report["checks"]["inputs_match"] is True
        assert report["checks"]["run_log"]["attempts_verified"] is True
        assert report["checks"]["run_log"]["is_first_incident_in_log"] is True
        assert replay_proc.returncode == (0 if report["reproduced"] else 1)
        assert report["status"] in ("reproduced_exact", "reproduced_with_drift", "not_reproduced")
        if mode == "live":
            assert report["reproduced"] is True, f"expected live replay to reproduce: {report}"
