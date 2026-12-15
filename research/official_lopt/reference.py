"""Replay one prepared optimization problem. Never used to score a native rollout.

The reference retains the pinned Warp functions. One CUDA thread visits primitives in
index order for every scatter kernel. This is deliberately slow and diagnostic only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch
from research.official_lopt.eval_official import OFFICIAL_CKPT, _ensure_official_import, _load_model
from research.official_lopt.protocol import COLD_SCENES, REFERENCE, SCENES, plan_for, validate_source


@cache
def _serial(kernel):
    import warp as wp

    # Same Python function, a private Warp module. The originals stay untouched.
    return wp.kernel(kernel.func, module="unique", grid_stride=True, module_options={"enable_backward": False})


def ordered_launch(kernel, count, inputs, *, device=None):
    import warp as wp

    from nedo.warp_utils import _arg_device, _to_warp_arg

    name = kernel.func.__name__
    dev = device or _arg_device(inputs[0])
    args = [_to_warp_arg(v) for v in inputs]
    kwargs = {}
    if name in {"elasticity_gradient", "_tet_gradient", "_stitch_constraints"}:
        kernel = _serial(kernel)
        kwargs = {"block_dim": 1, "max_blocks": 1}
    elif name in {"cloth_vt_gradient", "cloth_ee_gradient"}:
        # These two kernels already implement a manual grid-stride loop.
        count = args[-2] = 1
    elif name not in {"vertex_gradient", "build_primitive_spheres"}:
        raise ValueError(f"unclassified gradient kernel {name}")
    wp.launch(kernel, dim=count, inputs=args, device=dev, stream=wp.get_stream(dev), **kwargs)


def _hash(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        if t is None:
            h.update(b"None")
            continue
        a = t.detach().cpu().contiguous().numpy()
        if t.is_floating_point() and not torch.isfinite(torch.from_numpy(a)).all():
            raise ValueError("nonfinite replay tensor")
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right, strict=True), 1):
        for key in ("input", "gradient", "update", "positions", "history"):
            if a[key] != b[key]:
                return {"iteration": i, "field": key}
    return None


def trace(solver, initial, control, steps, ordered):
    # accept() replaces candidate and history. Deep-copying all fields also isolates
    # the mutable collision snapshot used by DAT.
    state = copy.deepcopy(initial)
    result = []
    for _ in range(steps):

        def inputs():
            return solver.network_inputs(state, state.candidate)

        start = _hash(
            state.positions,
            state.inertial,
            state.candidate,
            *vars(state.history).values(),
            *state.collision_snapshot.contacts.tensors(),
            *(vars(state.body_contact).values() if state.body_contact is not None else ()),
        )
        raw = inputs()
        drift = None
        if ordered:
            with ExitStack() as ctx:
                energy = solver.energy
                while energy is not None:
                    ctx.enter_context(patch.object(energy.launcher, "launch", ordered_launch))
                    energy = getattr(energy, "base", None)
                fixed = inputs()
            a, b = raw["gradient"].double(), fixed["gradient"].double()
            drift = float((a - b).norm() / a.norm().clamp_min(1e-12))
            if not drift <= 1e-5:
                raise ValueError(f"reference failed gradient parity: {drift}")
            raw = fixed
        update, history = solver.network_update(raw)
        step = solver.evaluate_update(state, control, update, history, compute_energy=False)
        solver.accept(state, step)
        result.append(
            dict(
                input=start,
                gradient=_hash(raw["gradient"]),
                update=_hash(update),
                positions=_hash(state.candidate),
                history=_hash(*vars(state.history).values()),
                gradient_relative_error=drift,
            )
        )
    return result


@torch.no_grad()
def replay(name, frame_index, steps, repeats, weights, kind, step):
    _ensure_official_import()
    from research.official_lopt.matched_eval import _build_scene_solver

    from nedo.energy import StitchEnergy
    from nedo.nn.fused import FusedOptimizer
    from nedo.state import Control, State

    validate_source()
    plan_for(name)
    spec = SCENES[name]
    if not 0 <= frame_index < 8 or not 0 < steps <= spec["iterations"] or repeats < 2:
        raise ValueError("expected a frozen frame, K in 1..default and at least two replays")
    raw = (REFERENCE / f"{name}.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["ref_sha256"]:
        raise ValueError("unexpected snapshot bytes")
    snap = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["snapshots"][frame_index]
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(317)
    net, model = _load_model(weights, device, kind, step)
    with patch.object(FusedOptimizer, "supports", return_value=False):
        _, cfg, scene, _, solver, _, _ = _build_scene_solver(name, net, device, use_cuda_graph=False)
        if solver.inference_network() is not net:
            raise ValueError("expected FP32 eager network")
        previous = snap["previous_velocity"]
        state = State(
            snap["positions"].to(device),
            snap["velocity"].to(device),
            previous_velocity=None if previous is None else previous.to(device),
            frame=snap["frame"],
        )
        body = snap["body_next"].to(device)
        pins = scene.pins_at((state.frame + 1) * cfg.physics.dt).to(device) if solver.has_pins else None
        attached = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
        control = Control(snap["body_current"].to(device), body, pins, scene.targets(body) if attached else None)
        solver.prepare(state, control)
        traces = {}
        differences = {}
        for mode in ("parallel", "ordered"):
            runs = [trace(solver, state, control, steps, mode == "ordered") for _ in range(repeats)]
            differences[mode] = [first_difference(runs[0], r) for r in runs[1:]]
            traces[mode] = runs
    if len({r[0]["input"] for runs in traces.values() for r in runs}) != 1:
        raise ValueError("prepared problem changed between replays")
    return dict(
        protocol="prepared-fp32-replay-v1",
        diagnostic_only=True,
        scene=name,
        frame=state.frame,
        ref_sha256=spec["ref_sha256"],
        model=model,
        first_difference=differences,
        traces=traces,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=COLD_SCENES, default="basketball")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    parser.add_argument("--weights-kind", choices=("online", "ema"), default="online")
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = replay(
        args.scene, args.frame_index, args.iterations, args.repeats, args.weights, args.weights_kind, args.step
    )
    raw = json.dumps(data, allow_nan=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "replay.json").open("x") as f:
            f.write(raw + "\n")
        print(data["first_difference"])
    else:
        print(raw)
    raise SystemExit(int(any(data["first_difference"]["ordered"])))


if __name__ == "__main__":
    main()
