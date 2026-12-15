"""CPU unit tests and cluster GPU integration tests for controlled fixed-sample training."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from research.official_lopt.controlled import (
    build_model_config,
    run_controlled_loop,
)
from research.official_lopt.controlled_stream import (
    PROTOCOL,
    SAMPLING_MODE,
    STREAM_SCHEMA,
    TRAINING_MODE,
    TRAINING_SCHEMA,
    audit_run,
    audit_runs,
    episode_digest,
    frame_digest,
    problem_digest,
    sequence_exposure_digest,
    step_digests_hash,
    step_exposure_digest,
    validate_stream_manifest,
    verify_stream_payload,
)
from research.official_lopt.models import build_model
from research.official_lopt.protocol import ROOT, sha


class _MiniGraph:
    """Minimal MeshGraph-compatible neighbor_mean for CPU controlled-loop tests."""

    def __init__(self, neighbors: torch.Tensor, row_ptr: torch.Tensor) -> None:
        self.neighbors = neighbors
        self.row_ptr = row_ptr

    def neighbor_mean(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        n = len(self.row_ptr) - 1
        for i in range(n):
            lo = int(self.row_ptr[i].item())
            hi = int(self.row_ptr[i + 1].item())
            if hi > lo:
                out[i] = x[self.neighbors[lo:hi]].mean(dim=0)
        return out


class _MiniModel:
    def __init__(
        self, rest: torch.Tensor, edges: torch.Tensor, pinned: torch.Tensor, material: dict[str, float]
    ) -> None:
        self.rest = rest
        self.edges = edges
        self.pinned = pinned
        self.material = material
        self.rest_len = (rest[edges[:, 0]] - rest[edges[:, 1]]).norm(dim=-1).clamp_min(1e-6)

    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        cur = (positions[..., self.edges[:, 0], :] - positions[..., self.edges[:, 1], :]).norm(dim=-1)
        return cur / self.rest_len


def _make_synthetic_stream(
    tmp_path: Path,
    *,
    steps: int = 6,
    pool_size: int = 4,
    batch_size: int = 2,
) -> tuple[Path, dict, dict]:
    """Create a valid synthetic frozen stream on CPU with deduplicated garments/episodes/frames."""
    stream_dir = tmp_path / "stream"
    stream_dir.mkdir()
    g = torch.Generator().manual_seed(123)

    rest = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.2],
            [1.5, 0.5, 0.1],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 4], [1, 3, 4], [0, 4, 2], [2, 4, 3], [1, 5, 3]], dtype=torch.int64)
    body_faces = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    pin_mask = torch.tensor([True, False, False, False, False, False], dtype=torch.bool)
    garments = {"synth_cloth": {"rest": rest, "faces": faces, "body_faces": body_faces, "pin_mask": pin_mask}}

    episodes = {}
    frames = {}
    for ep_id in range(pool_size):
        init_pos = rest + 0.05 * torch.randn(rest.shape, generator=g)
        init_pos[0] = rest[0]
        body_frames = torch.randn((3, 3, 3), generator=g)
        pin_frames = init_pos[:1].unsqueeze(0).expand(3, 1, 3).clone()
        material = {"density": 0.3 + 0.1 * ep_id, "tri_ke": 10.0, "tri_ka": 20.0, "edge_ke": 1e-4, "friction": 0.5}
        ep_sha = episode_digest(
            garment="synth_cloth",
            rest=rest,
            faces=faces,
            initial_positions=init_pos,
            body_frames=body_frames,
            body_faces=body_faces,
            pin_mask=pin_mask,
            pin_frames=pin_frames,
            dt=1.0 / 300.0,
            material=material,
            cloth_contact=True,
            iterations=10,
        )
        episodes[ep_id] = {
            "garment": "synth_cloth",
            "initial_positions": init_pos,
            "body_frames": body_frames,
            "pin_frames": pin_frames,
            "dt": 1.0 / 300.0,
            "material": material,
            "cloth_contact": True,
            "iterations": 10,
            "episode_sha256": ep_sha,
        }
        vel = 0.01 * torch.randn(rest.shape, generator=g)
        inertial = init_pos + (1.0 / 300.0) * vel
        inertial[0] = rest[0]
        physics = dict(
            mass=torch.ones(len(rest)),
            body={"face_ids": torch.arange(len(rest))},
            cloth=dict(reference=init_pos.clone(), contacts={"edge_a": torch.tensor([0])}),
        )
        fr_sha = frame_digest(
            physics=physics,
            episode_sha256=ep_sha,
            frame=0,
            positions=init_pos,
            velocity=vel,
            previous_velocity=None,
            inertial=inertial,
        )
        frames[f"{ep_id}:0"] = {
            "episode_id": ep_id,
            "frame": 0,
            "positions": init_pos,
            "velocity": vel,
            "previous_velocity": None,
            "inertial": inertial,
            "frame_sha256": fr_sha,
            "physics": physics,
        }

    step_items = []
    steps_index = []
    exposures = []
    for step in range(1, steps + 1):
        selected = [(step - 1 + j) % pool_size for j in range(batch_size)]
        scale = 0.01 * step
        body_k = 100.0 * scale
        cloth_k = 50.0 * scale
        items = []
        ep_shas, prob_shas, fr_nums, it_nums = [], [], [], []
        for slot in selected:
            ep_sha = episodes[slot]["episode_sha256"]
            fr_sha = frames[f"{slot}:0"]["frame_sha256"]
            cand = frames[f"{slot}:0"]["inertial"] + 0.02 * step * torch.randn(rest.shape, generator=g)
            cand[0] = rest[0]
            last_g = torch.randn((1, len(rest), 3), generator=g) if step > 1 else torch.zeros((1, len(rest), 3))
            last_u = 1e-3 * torch.randn((1, len(rest), 3), generator=g) if step > 1 else torch.zeros((1, len(rest), 3))
            log_s = torch.full((1, 1, 3), -9.21034, dtype=torch.float32)
            prob_sha = problem_digest(
                episode_sha256=ep_sha,
                frame_sha256=fr_sha,
                frame=0,
                iteration=step - 1,
                candidate=cand,
                last_gradient=last_g,
                last_update=last_u,
                log_scale=log_s,
            )
            items.append(
                {
                    "slot": slot,
                    "episode_id": slot,
                    "garment": "synth_cloth",
                    "frame": 0,
                    "iteration": step - 1,
                    "budget": 10,
                    "candidate": cand,
                    "last_gradient": last_g,
                    "last_update": last_u,
                    "log_scale": log_s,
                    "problem_sha256": prob_sha,
                }
            )
            ep_shas.append(ep_sha)
            prob_shas.append(prob_sha)
            fr_nums.append(0)
            it_nums.append(step - 1)
        seq_exp = sequence_exposure_digest(selected, ep_shas, fr_nums, it_nums)
        step_exp = step_exposure_digest(
            selected, prob_shas, contact_scale=scale, body_stiffness=body_k, cloth_stiffness=cloth_k
        )
        exposures.append(step_exp)
        step_items.append(
            {
                "step": step,
                "selected": selected,
                "contact_scale": scale,
                "body_stiffness": body_k,
                "cloth_stiffness": cloth_k,
                "items": items,
                "sequence_exposure_sha256": seq_exp,
                "exposure_sha256": step_exp,
            }
        )
        steps_index.append(
            {
                "step": step,
                "selected": selected,
                "contact_scale": scale,
                "body_stiffness": body_k,
                "cloth_stiffness": cloth_k,
                "garments": ["synth_cloth"] * batch_size,
                "episode_ids": list(selected),
                "frames": fr_nums,
                "iterations": it_nums,
                "budgets": [10] * batch_size,
                "problem_sha256s": prob_shas,
                "sequence_exposure_sha256": seq_exp,
                "exposure_sha256": step_exp,
            }
        )

    provenance = {
        "source_sha256": "1" * 64,
        "train_yaml_sha256": "2" * 64,
        "data_sha256": "3" * 64,
        "recorder_sha256": "4" * 64,
        "stream_code_sha256": "5" * 64,
        "donor_weights_sha256": "6" * 64,
        "donor_arch": "official",
    }
    payload = {
        "schema": STREAM_SCHEMA,
        "source": "donor",
        "seed": 317,
        "curriculum": "official",
        "steps": steps,
        "schedule_steps": steps,
        "pool_size": pool_size,
        "batch_size": batch_size,
        "config": {"seed": 317},
        "provenance": provenance,
        "garments": garments,
        "episodes": episodes,
        "frames": frames,
        "step_items": step_items,
    }
    stream_path = stream_dir / "stream.pt"
    torch.save(payload, stream_path)
    manifest = {
        "schema": STREAM_SCHEMA,
        "closed_loop": False,
        "official_closed_loop_equivalent": False,
        "source": "donor",
        "seed": 317,
        "curriculum": "official",
        "steps": steps,
        "schedule_steps": steps,
        "pool_size": pool_size,
        "batch_size": batch_size,
        "config": {"seed": 317},
        "provenance": provenance,
        "stream_file": "stream.pt",
        "stream_sha256": sha(stream_path),
        "unique_garments": 1,
        "unique_episodes": pool_size,
        "unique_frames": pool_size,
        "nonzero_history_items": (steps - 1) * batch_size,
        "total_items": steps * batch_size,
        "step_digests_sha256": step_digests_hash(exposures),
        "steps_index": steps_index,
    }
    (stream_dir / "stream_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return stream_dir, manifest, payload


class _SynthReplayer:
    def __init__(self, payload: dict, *, corrupt_step: int | None = None) -> None:
        self.payload = payload
        self.corrupt_step = corrupt_step
        self.pool_size = payload["pool_size"]
        self.episode_digest_cache: dict = {}
        edges_set = set()
        for f in payload["garments"]["synth_cloth"]["faces"].tolist():
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edges_set.add((min(a, b), max(a, b)))
        self.edges = torch.tensor(sorted(edges_set), dtype=torch.int64)
        adj: list[list[int]] = [[] for _ in range(len(payload["garments"]["synth_cloth"]["rest"]))]
        for a, b in self.edges.tolist():
            adj[a].append(b)
            adj[b].append(a)
        neighbors, row_ptr = [], [0]
        for nbrs in adj:
            neighbors.extend(nbrs)
            row_ptr.append(len(neighbors))
        self.graph = _MiniGraph(torch.tensor(neighbors, dtype=torch.int64), torch.tensor(row_ptr, dtype=torch.int64))

    def materialize_step(self, step: int):
        row = self.payload["step_items"][step - 1]
        episodes: list = [None] * self.pool_size
        before = {}
        for item in row["items"]:
            slot = item["slot"]
            ep_data = self.payload["episodes"][item["episode_id"]]
            g = self.payload["garments"][ep_data["garment"]]
            fr = self.payload["frames"][f"{item['episode_id']}:{item['frame']}"]
            seq = SimpleNamespace(
                rest=g["rest"].clone(),
                faces=g["faces"].clone(),
                initial_positions=ep_data["initial_positions"].clone(),
                body_frames=ep_data["body_frames"].clone(),
                body_faces=g["body_faces"].clone(),
                pin_mask=g["pin_mask"].clone(),
                pin_frames=ep_data["pin_frames"].clone(),
                dt=ep_data["dt"],
                garment=ep_data["garment"],
            )
            cand = item["candidate"].clone()
            if self.corrupt_step == step and slot == row["selected"][0]:
                cand[1, 0] += 1e-3
            history = SimpleNamespace(
                last_gradient=item["last_gradient"].clone(),
                last_update=item["last_update"].clone(),
                log_scale=item["log_scale"].clone(),
            )
            state = SimpleNamespace(
                positions=fr["positions"].clone(),
                velocity=fr["velocity"].clone(),
                previous_velocity=None,
                frame=item["frame"],
                iteration=item["iteration"],
                candidate=cand,
                inertial=fr["inertial"].clone(),
                history=history,
            )
            physics = fr["physics"]
            state.body_contact = SimpleNamespace(**physics["body"])
            state.collision_snapshot = SimpleNamespace(
                reference=physics["cloth"]["reference"], contacts=SimpleNamespace(**physics["cloth"]["contacts"])
            )
            model = _MiniModel(g["rest"], self.edges, g["pin_mask"], ep_data["material"])
            model.vertex_mass = physics["mass"]
            solver = SimpleNamespace(
                model=model,
                config=SimpleNamespace(iterations=ep_data["iterations"]),
                graph=self.graph,
            )
            ep = SimpleNamespace(sequence=seq, solver=solver, state=state, cloth_contact=ep_data["cloth_contact"])
            episodes[slot] = ep
            before[slot] = (ep, item["frame"], item["iteration"])
        return episodes, list(row["selected"]), before, row


class _SynthBatch:
    """Differentiable quadratic-energy batch runner for real EquivOptV4/V5 CPU training tests."""

    def __init__(self, network: torch.nn.Module, *, sabotage: bool = False) -> None:
        self.network = network
        self.sabotage = sabotage
        self.call_count = 0

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        self.call_count += 1
        self.network.zero_grad(set_to_none=True)
        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64)
        node_ids = torch.repeat_interleave(torch.arange(len(sizes), dtype=torch.int64), lengths)
        candidate = torch.cat([e.state.candidate for e in group])
        inertial = torch.cat([e.state.inertial for e in group])
        pinned = torch.cat([e.solver.model.pinned for e in group])
        # Quadratic target energy E(x) = 0.5 * ||x - inertial||^2 => grad = (x - inertial)
        gradient = (candidate - inertial).detach()
        last_g = torch.cat([e.state.history.last_gradient[0] for e in group])
        last_u = torch.cat([e.state.history.last_update[0] for e in group])
        log_s = torch.cat([e.state.history.log_scale for e in group])

        # Join graphs
        nbrs, rptr = [], []
        v_off, e_off = 0, 0
        for e in group:
            g = e.solver.graph
            nbrs.append(g.neighbors + v_off)
            rptr.append(g.row_ptr[:-1] + e_off)
            v_off += len(g.row_ptr) - 1
            e_off += len(g.neighbors)
        rptr.append(torch.tensor([e_off], dtype=torch.int64))
        joined = _MiniGraph(torch.cat(nbrs), torch.cat(rptr))

        updates, log_scales, raw_grad = self.network.forward_packed_raw(
            gradient, last_g, last_u, log_s, pinned, lengths, node_ids, joined
        )
        proposal = candidate + updates
        proposal = torch.where(pinned[:, None], candidate, proposal)
        per_node_e = 0.5 * (proposal - inertial).square().sum(dim=-1)
        energies = torch.zeros(len(sizes), dtype=proposal.dtype).index_add(0, node_ids, per_node_e)

        keep_indices = list(range(len(selected)))
        if self.sabotage and self.call_count == 2:
            # Simulate invalid proposal on slot 0 of batch
            keep_indices = [1]

        losses = energies[keep_indices]
        losses.sum().backward()

        finite = True
        if self.sabotage and self.call_count == 3:
            finite = False

        pos_slices = proposal.detach().split(sizes)
        grad_slices = raw_grad.detach().split(sizes)
        upd_slices = (proposal - candidate).detach().split(sizes)
        completed = []
        for row in keep_indices:
            pos = pos_slices[row].clone()
            if self.sabotage and self.call_count == 4 and row == 0:
                # Stretch all free vertices 20x to trigger bad_edges check
                pos[1:] = pos[1:] * 20.0 + 50.0
            hist = SimpleNamespace(
                last_gradient=grad_slices[row][None],
                last_update=upd_slices[row][None],
                log_scale=log_scales.detach()[row : row + 1],
            )
            completed.append(
                (selected[row], SimpleNamespace(positions=pos, history=hist, energy=energies[row].detach()))
            )
        return completed, losses.detach(), finite


class _SimpleOptim:
    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer

    def set_lr(self, rate: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def step(self, gradients, divisor: int) -> None:
        for g in gradients:
            g.div_(divisor)
        self.optimizer.step()


def test_controlled_stream_manifest_and_payload_tampering(tmp_path: Path) -> None:
    stream_dir, manifest, payload = _make_synthetic_stream(tmp_path, steps=4)
    validate_stream_manifest(manifest, manifest_dir=stream_dir, verify_stream_bytes=True)
    verify_stream_payload(payload, manifest)

    cfg = {"horizon_caps": {4: 32}, "lr_schedule": (0.01, 0.02)}
    verify_stream_payload(dict(payload, config=cfg), dict(manifest, config=json.loads(json.dumps(cfg))))
    with pytest.raises(ValueError, match="config"):
        verify_stream_payload(dict(payload, config=cfg), manifest)

    # Flipping non-closed-loop flags must fail
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["closed_loop"] = True
    with pytest.raises(ValueError, match="non-closed-loop"):
        validate_stream_manifest(bad_manifest)

    # Altering exposure_sha256 must fail
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["steps_index"][1]["exposure_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exposure_sha256"):
        validate_stream_manifest(bad_manifest)

    # Altering a single candidate float inside stream.pt must fail payload verification
    bad_payload = copy.deepcopy(payload)
    bad_payload["step_items"][2]["items"][0]["candidate"][1, 0] += 1e-4
    with pytest.raises(ValueError, match="problem digest mismatch"):
        verify_stream_payload(bad_payload, manifest)

    for keys in (("mass",), ("body", "face_ids"), ("cloth", "reference"), ("cloth", "contacts", "edge_a")):
        bad_payload = copy.deepcopy(payload)
        tensor = bad_payload["frames"]["0:0"]["physics"]
        for key in keys:
            tensor = tensor[key]
        tensor[0] += 1
        with pytest.raises(ValueError, match="frame .*digest mismatch"):
            verify_stream_payload(bad_payload, manifest)

    # Altering stream.pt on disk must fail byte digest verification
    (stream_dir / "stream.pt").write_bytes((stream_dir / "stream.pt").read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="stream payload bytes changed"):
        validate_stream_manifest(manifest, manifest_dir=stream_dir, verify_stream_bytes=True)


def test_controlled_training_real_updates_and_reset_invariance_across_arches(tmp_path: Path) -> None:
    stream_dir, manifest, payload = _make_synthetic_stream(tmp_path, steps=6, pool_size=4, batch_size=2)
    manifest_path = stream_dir / "stream_manifest.json"
    manifest_sha = sha(manifest_path)

    def _run(name: str, arch: str, *, post_rms: bool = False, sabotage: bool = False) -> Path:
        torch.manual_seed(317)
        mcfg = build_model_config(arch, width=16, depth=1, n_vecs=4, post_rms=post_rms)
        net = build_model(arch, **mcfg).train()
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        out = tmp_path / name
        run_controlled_loop(
            out=out,
            arch=arch,
            model_config=mcfg,
            curriculum="official",
            seed=317,
            total_steps=6,
            lr=1e-2,
            min_lr=1e-3,
            ema_decay=0.99,
            log_every=3,
            save_every=6,
            cfg_dict={"seed": 317},
            max_edge_ratio=4.0,
            max_bad_edge_fraction=0.05,
            lr_fn=lambda s: 1e-2,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            manifest=manifest,
            provenance={
                "source_sha256": "1" * 64,
                "train_yaml_sha256": "2" * 64,
                "data_sha256": "3" * 64,
                "trainer_sha256": "7" * 64,
                "stream_code_sha256": "5" * 64,
                "model_source_sha256": "8" * 64,
            },
            network=net,
            ema_net=ema,
            optimizers={"adamw": opt},
            optim=_SimpleOptim(opt),
            batch=_SynthBatch(net, sabotage=sabotage),
            replayer=_SynthReplayer(payload),
            device=torch.device("cpu"),
            gpu_name="cpu",
        )
        return out

    run_v4 = _run("run_v4", "equiv_v4")
    run_v5 = _run("run_v5", "equiv_v5", post_rms=True)
    run_bad = _run("run_sabotaged", "equiv_v4", sabotage=True)

    rep_v4 = audit_run(run_v4, stream_manifest=stream_dir, verify_stream_bytes=True)
    assert rep_v4["schema"] == TRAINING_SCHEMA
    assert rep_v4["protocol"] == PROTOCOL
    assert rep_v4["training_mode"] == TRAINING_MODE
    assert rep_v4["closed_loop"] is False
    assert rep_v4["official_closed_loop_equivalent"] is False
    assert rep_v4["sampling"] == SAMPLING_MODE
    assert rep_v4["optimizer_steps"] == 6
    assert rep_v4["nonzero_update_steps"] == 6
    assert rep_v4["weights_changed"] is True
    assert rep_v4["weights_verified"] is True
    assert rep_v4["stream_manifest_verified"] is True
    assert rep_v4["training_status"] == "no_recorded_rejections"

    rep_bad = audit_run(run_bad, stream_manifest=stream_dir, verify_stream_bytes=True)
    assert rep_bad["segment_resets"] == {"invalid_proposal": 1, "nonfinite_gradient": 2, "bad_edges": 1}
    assert rep_bad["optimizer_steps"] == 5
    assert rep_bad["skipped_steps"] == 1
    assert rep_bad["nonfinite_steps"] == 1
    assert rep_bad["weights_changed"] is True
    assert rep_bad["training_status"] == "review_required"

    # Compare all three runs: V4, V5, and Sabotaged V4 (with resets on steps 2, 3, 4)
    group = audit_runs([run_v4, run_v5, run_bad], stream_manifest=stream_dir, verify_stream_bytes=True)
    assert group["all_same_exposure"] is True
    assert group["all_weights_changed"] is True
    assert group["all_weights_verified"] is True
    comp_v5, comp_bad = group["comparisons"]
    assert comp_v5["same_exposure"] is True
    assert comp_v5["different_steps"]["reset"] == 0
    assert comp_bad["same_exposure"] is True
    assert comp_bad["different_steps"]["selected"] == 0
    assert comp_bad["different_steps"]["exposure_sha256"] == 0
    assert comp_bad["different_steps"]["problem_sha256s"] == 0
    assert comp_bad["different_steps"]["reset"] == 3
    assert comp_bad["first_difference"]["reset"] == 2

    # CLI audit exit codes: 0 for clean pair, 1 for valid pair with review_required, 2 for tampered artifact
    cli = [sys.executable, "-m", "research.official_lopt.controlled", "audit"]
    p_clean = subprocess.run(
        [*cli, str(run_v4), "--pair", str(run_v5), "--stream-manifest", str(stream_dir), "--verify-stream-bytes"],
        capture_output=True,
        text=True,
    )
    assert p_clean.returncode == 0, p_clean.stdout + p_clean.stderr
    assert json.loads(p_clean.stdout)["all_same_exposure"] is True

    p_review = subprocess.run(
        [*cli, str(run_v4), "--pair", str(run_bad), "--stream-manifest", str(stream_dir)],
        capture_output=True,
        text=True,
    )
    assert p_review.returncode == 1, p_review.stdout + p_review.stderr
    assert json.loads(p_review.stdout)["all_same_exposure"] is True

    # Tamper with weights artifact -> exit 2
    (run_v5 / "weights_000006.pt").write_bytes(b"corrupted")
    p_bad = subprocess.run(
        [*cli, str(run_v5), "--stream-manifest", str(stream_dir)],
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode == 2


def test_controlled_live_drift_detection_aborts_before_step(tmp_path: Path) -> None:
    stream_dir, manifest, payload = _make_synthetic_stream(tmp_path, steps=4, pool_size=4, batch_size=2)
    manifest_path = stream_dir / "stream_manifest.json"
    mcfg = build_model_config("equiv_v4", width=16, depth=1, n_vecs=4)
    net = build_model("equiv_v4", **mcfg).train()
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)

    with pytest.raises(ValueError, match="live materialized batch diverged"):
        run_controlled_loop(
            out=tmp_path / "drift",
            arch="equiv_v4",
            model_config=mcfg,
            curriculum="official",
            seed=317,
            total_steps=4,
            lr=1e-2,
            min_lr=1e-3,
            ema_decay=0.99,
            log_every=2,
            save_every=4,
            cfg_dict={"seed": 317},
            max_edge_ratio=4.0,
            max_bad_edge_fraction=0.05,
            lr_fn=lambda s: 1e-2,
            manifest_path=manifest_path,
            manifest_sha256=sha(manifest_path),
            manifest=manifest,
            provenance={
                "source_sha256": "1" * 64,
                "train_yaml_sha256": "2" * 64,
                "data_sha256": "3" * 64,
                "trainer_sha256": "7" * 64,
                "stream_code_sha256": "5" * 64,
                "model_source_sha256": "8" * 64,
            },
            network=net,
            ema_net=ema,
            optimizers={"adamw": opt},
            optim=_SimpleOptim(opt),
            batch=_SynthBatch(net),
            replayer=_SynthReplayer(payload, corrupt_step=2),
            device=torch.device("cpu"),
            gpu_name="cpu",
        )


def test_build_model_config_validation() -> None:
    assert build_model_config("official", width=96, depth=1) == {"width": 96, "depth": 1, "initial_scale": 1e-4}
    assert build_model_config("equiv_v4", post_rms=True)["post_rms"] is True
    assert build_model_config("equiv_v5", post_rms=True)["post_rms"] is True
    with pytest.raises(ValueError, match="post-rms"):
        build_model_config("official", post_rms=True)
    with pytest.raises(ValueError, match="post-rms"):
        build_model_config("equiv_v5", local_scale_mode="none", post_rms=True)


@pytest.mark.cuda
def test_controlled_cluster_record_train_audit_official_v4_v5(tmp_path: Path) -> None:
    if not ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    stream_dir = tmp_path / "stream"
    rec = subprocess.run(
        [
            sys.executable,
            "-m",
            "research.official_lopt.controlled",
            "record",
            "--out",
            str(stream_dir),
            "--steps",
            "4",
            "--source",
            "donor",
            "--pool-size",
            "4",
            "--batch-size",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert rec.returncode == 0, rec.stdout + rec.stderr
    rec_info = json.loads(rec.stdout.splitlines()[-1])
    assert rec_info["steps"] == 4
    assert rec_info["nonzero_history_items"] > 0

    runs = []
    for name, extra in (
        ("official", ["--arch", "official", "--width", "48", "--depth", "1"]),
        ("v4", ["--arch", "equiv_v4", "--width", "32", "--depth", "1", "--n-vecs", "4"]),
        ("v5", ["--arch", "equiv_v5", "--width", "32", "--depth", "1", "--n-vecs", "4", "--post-rms"]),
    ):
        run_dir = tmp_path / f"train_{name}"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "research.official_lopt.controlled",
                "train",
                "--stream",
                str(stream_dir),
                "--out",
                str(run_dir),
                "--steps",
                "4",
                "--log-every",
                "2",
                "--save-every",
                "4",
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert proc.returncode == 0, f"{name} failed:\n{proc.stdout}\n{proc.stderr}"
        runs.append(run_dir)

    aud = subprocess.run(
        [
            sys.executable,
            "-m",
            "research.official_lopt.controlled",
            "audit",
            *[str(r) for r in runs],
            "--stream-manifest",
            str(stream_dir),
            "--verify-stream-bytes",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert aud.returncode == 0, aud.stdout + aud.stderr
    report = json.loads(aud.stdout)
    assert report["closed_loop"] is False
    assert report["official_closed_loop_equivalent"] is False
    assert report["all_same_exposure"] is True
    assert report["all_weights_changed"] is True
    assert report["all_weights_verified"] is True
    assert report["stream_manifest_verified"] is True
    assert len(report["comparisons"]) == 2
