"""Paired inference ablation on a frozen training checkout. Launch as a script on a leased GPU."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
WEIGHTS = json.loads((HERE / "weights.json").read_text())
TRAIN = Path("/data/shared/checkouts") / WEIGHTS["revision"][:10]
BEAMS = ("beam-mass-ratio", "beam-stiffness-ratio")
RATIOS = (100, 1, 10, 30, 300, 1000)
ARMS = ("base", "extra2", "first", "last", "both", "cold_last")
DEVICE = torch.device("cuda")


def build(ev, name, network, ratio):
    """Change only the upper band before constructing per-vertex masses / stiffnesses."""
    import infer

    original = infer.load_plan_and_scene

    def load(path, device):
        plan, config, scene = original(path, device)
        if name in BEAMS:
            field, low = ("tet_density", 10.0) if name == BEAMS[0] else ("tet_stiffness_scale", 1.0)
            bands = getattr(scene, field)
            assert bands.unique().tolist() == [low, 100 * low]
            if ratio != 100:
                bands[bands > low] = low * ratio
            assert float(bands.max()) == low * ratio and float(bands.min()) == low
        return plan, config, scene

    with patch.object(infer, "load_plan_and_scene", load):
        _, cfg, scene, model, solver, *_ = ev._build_scene_solver(name, network, DEVICE, use_cuda_graph=False)
    spec = ev.SCENES[name]
    assert len(model.rest) == spec["verts"] and cfg.solver.iterations == spec["iterations"]
    assert (solver.dat is not None) == spec["dat"] and solver.inference_network() is network
    return cfg, scene, solver


def gradient(solver, st):
    g = solver.network_inputs(st, st.candidate)["gradient"][0]
    return g.masked_fill(solver.model.pinned[:, None], 0).double()


def energy(solver, st):
    return float(
        solver.energy.evaluate(
            st.candidate, st.inertial, st.positions, st.body_contact, cloth_pairs=st.collision_snapshot.contacts
        )[0]
    )


def proposal(solver, st):
    inputs = solver.network_inputs(st, st.candidate)
    u, h = solver.network_update(inputs)
    return inputs["gradient"][0].masked_fill(solver.model.pinned[:, None], 0).double(), u, h


def branch(solver, st, ctrl, p, scale=1.0, write=False):
    # evaluate_update can replace the contact snapshot. Never refresh contacts on the parent.
    child = replace(st)
    _, u, h = p
    if write:
        h = replace(h, log_scale=h.log_scale + scale.log().to(h.log_scale))
    update = u if isinstance(scale, float) and scale == 1 else u * scale
    result = solver.evaluate_update(child, ctrl, update, h, compute_energy=False)
    solver.accept(child, result)
    return child


def first_scale(g, y, h, fixed=False):
    raw = g.new_tensor(0.01) if fixed else g.norm() / y.norm().clamp_min(1e-30)
    return raw.maximum((-20 - h.log_scale.double().amin()).exp()).clamp_max(1).to(h.log_scale)


def last_scale(g, y):
    den = y.square().sum()
    return torch.where(den > 0, (-(g * y).sum() / den).clamp(0, 1), 1.0)


def advance(solver, st, ctrl, k):
    while st.iteration < k:
        solver.accept(st, solver.iterate(st, ctrl, compute_energy=False))
    assert st.iteration == k


def cold(solver, st, ctrl, k):
    """Share prefixes. Arm names are first/last policy, A adaptive, F fixed, N unchanged."""
    solver.prepare(st, ctrl)
    p = proposal(solver, st)
    g = p[0]
    output = {"g0": float(g.norm()), "e0": energy(solver, st), "arms": {}}

    def save(key, child, a=1.0, b=1.0, grad=None):
        if grad is None:
            grad = gradient(solver, child)
        output["arms"][key] = dict(
            k=child.iteration, g=float(grad.norm()), e=energy(solver, child), a=float(a), b=float(b)
        )

    unscaled = branch(solver, st, ctrl, p)
    dg = gradient(solver, unscaled) - g
    for tag in ("N", "F", "A", "no_history"):
        a = 1.0 if tag == "N" else first_scale(g, dg, p[2], tag == "F")
        path = unscaled if tag == "N" else branch(solver, st, ctrl, p, a, tag != "no_history")
        if tag in ("N", "F", "A"):
            output["g1_" + tag] = float(gradient(solver, path).norm())
        for budget in [k - 2, k] if tag == "A" else [k]:
            advance(solver, path, ctrl, budget - 1)
            q = proposal(solver, path)
            end = branch(solver, path, ctrl, q)
            gt = gradient(solver, end)
            b = last_scale(q[0], gt - q[0])
            alt = branch(solver, path, ctrl, q, b)
            if budget != k:
                save("short", alt, a, b)
                continue
            if tag == "no_history":
                save(tag, alt, a, b)
                save("no_history_first", end, a, grad=gt)
                continue
            save(tag + "N", end, a, grad=gt)
            save(tag + "A", alt, a, b)
            save(tag + "F", branch(solver, path, ctrl, q, 0.5), a, 0.5)
            if tag == "N":
                for extra in (1, 2):
                    advance(solver, end, ctrl, k + extra)
                    save(f"extra{extra}", end)
    repeat = replace(st, history=st.history.clone())
    advance(solver, repeat, ctrl, k)
    save("repeat", repeat)
    assert st.iteration == 0
    return output


def frozen(scene, solver, dt, snapshots):
    from nedo.energy import StitchEnergy
    from nedo.state import Control, State

    attach = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    for s in snapshots:
        frame = s["frame"]
        prev = s["previous_velocity"]
        st = State(
            s["positions"].to(DEVICE),
            s["velocity"].to(DEVICE),
            previous_velocity=None if prev is None else prev.to(DEVICE),
            frame=frame,
        )
        body = s["body_next"].to(DEVICE)
        ctrl = Control(
            s["body_current"].to(DEVICE),
            body,
            scene.pins_at((frame + 1) * dt).to(DEVICE) if solver.has_pins else None,
            scene.targets(body) if attach else None,
        )
        yield {"frame": frame, **cold(solver, st, ctrl, solver.config.iterations)}


def rollout(scene, solver, dt, snapshots, tag, total):
    from nedo.state import Control, State

    assert solver.dat is None and solver.has_pins and solver.config.iterations == 15
    model = solver.model
    st = State(scene.positions.clone(), scene.velocity.clone())
    refs = {s["frame"]: s["positions"].to(DEVICE) for s in snapshots}
    k = solver.config.iterations + 2 * (tag == "extra2")
    for frame in range(total):
        assert st.frame == frame and (st.history is None) == (frame == 0)
        ctrl = Control(
            scene.body_at(frame * dt), scene.body_at((frame + 1) * dt), scene.pins_at((frame + 1) * dt).to(DEVICE)
        )
        row = dict(frame=frame, arm=tag, k=k)
        if frame in refs:
            row["ref_mm"] = float((st.positions - refs[frame]).double().square().sum(-1).mean().sqrt() * 1000)
        torch.cuda.synchronize()
        start = time.perf_counter()
        solver.prepare(st, ctrl)
        p = proposal(solver, st)
        trial = branch(solver, st, ctrl, p)
        a, b = 1.0, 1.0
        if tag in ("first", "both") or (tag == "cold_last" and frame == 0):
            a = first_scale(p[0], gradient(solver, trial) - p[0], p[2])
            st = branch(solver, st, ctrl, p, a, True)
        else:
            st = trial
        advance(solver, st, ctrl, k - 1)
        q = proposal(solver, st)
        trial = branch(solver, st, ctrl, q)
        if tag in ("last", "both", "cold_last"):
            b = last_scale(q[0], gradient(solver, trial) - q[0])
            st = branch(solver, st, ctrl, q, b)
        else:
            st = trial
        torch.cuda.synchronize()
        row["solve_ms"] = 1000 * (time.perf_counter() - start)
        row.update(g0=float(p[0].norm()), g=float(gradient(solver, st).norm()), a=float(a), b=float(b))
        solver.finish(st)
        edges = model.edge_ratios(st.positions)
        corners = st.positions[model.tets].double()
        det = torch.linalg.det(corners[:, 1:] - corners[:, :1])
        row.update(
            edge=float(edges.max()),
            bad=float((edges > 4).float().mean()),
            min_vol=float(det.min()) / 6,
            inverted=int((det <= 0).sum()),
            vmax=float(st.velocity.norm(dim=1).max()),
        )
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=[*WEIGHTS["weights"], "release"], required=True)
    parser.add_argument("--part", choices=["transfer", "beams", "roll", "smoke"], required=True)
    parser.add_argument("--scene", choices=BEAMS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert (TRAIN / ".nedo_sha").read_text().strip() == WEIGHTS["revision"]
    sys.path.insert(0, str(TRAIN))
    from research.official_lopt import matched_eval as ev
    from research.official_lopt import protocol

    from nedo.nn.fused import FusedOptimizer

    assert Path(ev.__file__).resolve().is_relative_to(TRAIN)
    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    spec = WEIGHTS["weights"].get(
        args.key, dict(store=str(ev.OFFICIAL_CKPT), sha=protocol.PINS["release_sha256"], step=-1)
    )
    net, meta = ev._load_model(Path(spec["store"]), DEVICE, "online" if args.key == "release" else "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"] and all(p.dtype == torch.float32 for p in net.parameters())
    transfer = [s for s in ev.COLD_SCENES if s not in BEAMS]
    assert len(transfer) == 12
    names = dict(transfer=transfer, beams=BEAMS, roll=[args.scene], smoke=[*BEAMS, "basketball", "squishy-ball"])[
        args.part
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        (args.out / "rows.jsonl").open("x") as sink,
    ):
        for name in names:
            protocol.plan_for(name)
            path = ev.REFERENCE / (name + ".pt")
            assert protocol.sha(path) == ev.SCENES[name]["ref_sha256"]
            ref = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
            snapshots, total = ref["snapshots"], ev.SCENES[name]["total_steps"]
            assert ref["scene"] == name and [s["frame"] for s in snapshots] == protocol.frame_ids(total)
            for ratio in RATIOS if args.part == "beams" else [100 if name in BEAMS else None]:
                print(args.key, name, ratio, flush=True)
                cfg, scene, solver = build(ev, name, net, ratio)
                dt = cfg.physics.dt
                if args.part == "roll":
                    runs = [rollout(scene, solver, dt, snapshots, tag, total) for tag in ARMS]
                elif args.part == "smoke":
                    runs = [frozen(scene, solver, dt, snapshots[:1])]
                    if name in BEAMS:
                        runs += [rollout(scene, solver, dt, snapshots, "both", 3)]
                else:
                    runs = [frozen(scene, solver, dt, snapshots)]
                for run in runs:
                    for row in run:
                        sink.write(
                            json.dumps(dict(key=args.key, scene=name, ratio=ratio, **row), allow_nan=False) + "\n"
                        )
                    sink.flush()
                    print("recorded", name, flush=True)
                del scene, solver
    audit = dict(
        diagnostic_only=True,
        key=args.key,
        part=args.part,
        checkpoint=spec["sha"],
        source=protocol.PINS["source_sha256"],
        train=WEIGHTS["revision"],
        torch=str(torch.__version__),
        script=protocol.sha(Path(__file__)),
        plan=protocol.sha(HERE / "PLAN.md"),
        rows=protocol.sha(args.out / "rows.jsonl"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
