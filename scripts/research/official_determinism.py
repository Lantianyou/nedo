"""Isolated diagnostics for the pinned basketball scene. Never imported by the official scorer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

from research.official_lopt.protocol import PINS, ROOT, plan_for, sha, validate_source
from scripts.research.official_checkpoint import (
    CheckpointSpec,
    add_checkpoint_args,
    has_custom_checkpoint_args,
    load_verified_checkpoint,
    parse_checkpoint_args,
    release_spec,
    verify_checkpoint_unchanged,
)

# Per logical thread, per target array. See 5f9e94f nedo/energy/{kernels,stitch}.py.
# Elasticity has 3 face + 4 hinge updates. Stitch has 3 seam + 1 attachment.
# Contact has 4 corners per pair. Values include contact energy and friction.
RECORDS = {
    "elasticity_gradient": 7,
    "cloth_vt_gradient": 4,
    "cloth_ee_gradient": 4,
    "_stitch_constraints": 4,
    "physical_values": 4,
}
CONTACT = {"cloth_vt_gradient", "cloth_ee_gradient"}
DIRECT = {"vertex_gradient", "build_primitive_spheres"}


def one_pair_per_thread(count, inputs):
    # The native kernels loop over pairs in strides. Reusing the native stride
    # with a bound of four would silently truncate scatter records in a graph.
    capacity = inputs[4].shape[0]
    if not 0 < count <= capacity or inputs[5].shape[0] != capacity or inputs[-2] != count:
        raise ValueError("unexpected contact launch layout")
    return capacity, [*inputs[:-2], capacity, inputs[-1]]


@cache
def deterministic_kernel(original):
    import warp as wp

    options = {
        **{k: original.module.options[k] for k in ("enable_backward", "fuse_fp", "fast_math")},
        "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        "deterministic_max_records": RECORDS[original.func.__name__],
    }
    kernel = wp.kernel(original.func, module="unique", grid_stride=original.grid_stride, module_options=options)
    if any(kernel.module.options.get(k) != v for k, v in options.items()):
        raise RuntimeError("Warp ignored deterministic compilation options")
    return kernel


@contextmanager
def warp_reductions(seen):
    import warp as wp

    from nedo.solver.graph import IterationGraph
    from nedo.warp_utils import KernelLauncher

    launch, capture, end = KernelLauncher.launch, IterationGraph._capture_graph, wp.capture_end

    def dispatch(self, kernel, count, inputs, *, device=None):
        # The pinned solver also uses this launcher for prediction and
        # collision min/max. Only replace energy reductions.
        if not kernel.func.__module__.startswith("nedo.energy."):
            return launch(self, kernel, count, inputs, device=device)
        name = kernel.func.__name__
        if name in RECORDS:
            if name in CONTACT:
                count, inputs = one_pair_per_thread(count, inputs)
            kernel = deterministic_kernel(kernel)
            seen.add(name)
        elif name not in DIRECT:
            raise ValueError(f"unclassified basketball kernel {name}")
        return launch(self, kernel, count, inputs, device=device)

    def capture_with_owner(self, *args, **kwargs):
        # The official external capture discards wp.capture_end()'s return.
        # In Warp 1.18 the graph owns sort buffers needed on *every* replay.
        owners = []

        def retain(*a, **kw):
            graph = end(*a, **kw)
            owners.append(graph)
            return graph

        with patch.object(wp, "capture_end", retain):
            capture(self, *args, **kwargs)
        if not owners:
            raise RuntimeError("missing external Warp capture")
        self._warp_graph_owners = owners

    with (
        patch.object(KernelLauncher, "launch", dispatch),
        patch.object(IterationGraph, "_capture_graph", capture_with_owner),
    ):
        yield


def first_operator(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            field = next(k for k in ("op", "input", "output") if a[k] != b[k])
            return {"index": i, "op": a["op"], "field": field, "other_op": b["op"]}
    if len(left) != len(right):
        return {"index": min(len(left), len(right)), "field": "length"}
    return None


def geometry():
    import infer
    import torch
    from research.official_lopt.reference import _hash
    from torch.utils._debug_mode import DebugMode

    _, config, scene = infer.load_plan_and_scene(plan_for("basketball"), torch.device("cuda"))
    infer.reorder_scene(scene)
    builder = infer.ModelBuilder(
        scene.rest, scene.faces, pinned=scene.pin_mask, stitches=(scene.stitch_indices, scene.stitch_ratios)
    )
    report = {}
    for strict in (False, True):
        torch.use_deterministic_algorithms(strict)
        runs = []
        for _ in range(3):
            # Rebuild instead of reusing ModelBuilder.build()'s geometry cache.
            # Hash before mutation, not just after index_add_. Norms can collide.
            with DebugMode() as dm, DebugMode.log_tensor_hashes(hash_fn=_hash, hash_inputs=True):
                _, area, _ = builder._build_geometry()
            ops = [
                dict(op=str(c.op), input=c.log.get("input_hash"), output=c.log.get("hash"))
                for c in dm.logs
                if hasattr(c, "op") and c.log
            ]
            if not any("index_add_" in c["op"] and c["input"] and c["output"] for c in ops):
                raise RuntimeError("DebugMode did not observe vertex area accumulation")
            runs.append(dict(mass=_hash(area * config.material.density), ops=ops))
        report["strict" if strict else "default"] = dict(
            runs=runs, first_difference=[first_operator(runs[0]["ops"], r["ops"]) for r in runs[1:]]
        )
    return report


def prepared():
    """Use the slow serial kernel only as an independent numerical oracle."""
    import torch
    from research.official_lopt.reference import replay

    torch.use_deterministic_algorithms(True)
    seen = set()
    with warp_reductions(seen):
        data = replay("basketball", 0, 20, 3, ROOT / "checkpoints/2026-12-08.pt", "online", -1)
    if seen != RECORDS.keys() - {"physical_values"}:
        raise RuntimeError(f"incomplete gradient coverage: {seen}")
    return dict(
        replay=data,
        warp_run_to_run=sorted(seen),
        max_gradient_relative_error=max(
            row["gradient_relative_error"] for run in data["traces"]["ordered"] for row in run
        ),
    )


def rollout(mode, plan, output, eager, checkpoint: CheckpointSpec | None = None):
    import infer
    import torch
    from research.official_lopt.reference import _hash

    from nedo.nn.fused import FusedOptimizer
    from nedo.solver.graph import IterationGraph
    from nedo.solver.solver import Solver

    spec = release_spec() if checkpoint is None else checkpoint
    state, model_meta = load_verified_checkpoint(spec)
    official = model_meta["arch"] == "official"
    expected = model_meta["expected_backend"]
    expected_network_cls = "LearnedOptimizer" if official else expected
    use_fused_official = expected == "FusedOptimizer"

    strict = mode in ("torch", "both")
    warp = mode in ("warp", "both")
    torch.use_deterministic_algorithms(strict)
    seen, masses, networks, captures = set(), [], set(), []
    init, network, capture = Solver.__init__, Solver.inference_network, IterationGraph.__init__

    def record_mass(self, *args, **kwargs):
        init(self, *args, **kwargs)
        masses.append(_hash(self.model.vertex_mass))
        if self.config.cuda_graph == eager or self.config.iterations != 20:
            raise ValueError("unexpected solver configuration")
        if type(self.network).__name__ != expected_network_cls:
            raise ValueError(
                f"unexpected network class: expected {expected_network_cls}, got {type(self.network).__name__}"
            )
        if getattr(self.network, "_use_fused", False) or getattr(self.network, "_compiled_infer", None) is not None:
            raise ValueError("unexpected diagnostic fusion or compilation enabled on solver network")
        actual = self.network.state_dict()
        if actual.keys() != state.keys() or any(not torch.equal(actual[k].cpu(), t) for k, t in state.items()):
            raise ValueError("solver parameters differ from selected checkpoint")

    def record_backend(self):
        net = network(self)
        backend_name = type(net).__name__
        networks.add(backend_name)
        if backend_name != expected or isinstance(net, FusedOptimizer) != use_fused_official:
            raise ValueError(f"unexpected inference backend: expected {expected}, got {backend_name}")
        if not use_fused_official and net is not self.network:
            raise ValueError(f"expected direct model backend {expected}, got {backend_name}")
        return net

    def record_capture(self, *args, **kwargs):
        capture(self, *args, **kwargs)
        captures.append(True)

    checkpoint_path = Path(model_meta["weights"])
    with ExitStack() as stack:
        stack.enter_context(patch.object(Solver, "__init__", record_mass))
        stack.enter_context(patch.object(Solver, "inference_network", record_backend))
        stack.enter_context(patch.object(IterationGraph, "__init__", record_capture))
        if not model_meta["is_release"]:

            def verified_load(path):
                if Path(path).resolve() != checkpoint_path:
                    raise ValueError(f"unexpected checkpoint path passed to infer: {path}")
                return None

            stack.enter_context(patch.object(infer, "load_checkpoint", verified_load))
            stack.enter_context(
                patch.object(
                    infer,
                    "inference_weights",
                    lambda _: {"network": state, "config": {"network": model_meta["model_config"]}},
                )
            )
        if not official:
            from research.official_lopt.models import build_model

            stack.enter_context(
                patch.object(infer, "LearnedOptimizer", lambda **cfg: build_model(model_meta["arch"], **cfg))
            )
        if warp:
            stack.enter_context(warp_reductions(seen))
        infer.run_rollout(plan, checkpoint_path, output)
    verify_checkpoint_unchanged(model_meta)
    if len(masses) != 1 or networks != {expected} or bool(captures) == eager or (warp and seen != RECORDS.keys()):
        raise RuntimeError(f"incomplete backend coverage: {masses}, {networks}, {len(captures)}, {seen}")
    if torch.are_deterministic_algorithms_enabled() != strict:
        raise RuntimeError("PyTorch determinism changed during rollout")
    return dict(
        mass=masses[0],
        backend=sorted(networks),
        expected_backend=expected,
        model=model_meta,
        captures=len(captures),
        torch_deterministic=strict,
        warp_run_to_run=sorted(seen),
        plan_sha256=sha(plan),
        cuda_graph=not eager,
        native_unmodified_path=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("geometry", "prepared", "torch", "warp", "both"), default="geometry")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    add_checkpoint_args(parser)
    args = parser.parse_args()
    probe = args.mode in ("geometry", "prepared")
    if probe != (args.config is None) or (probe and args.eager):
        parser.error("only rollout modes require --config and accept --eager")
    if probe and has_custom_checkpoint_args(args):
        parser.error("custom checkpoint flags apply only to rollout modes")
    spec = release_spec() if probe else parse_checkpoint_args(args, parser)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(ROOT))
    import torch
    import warp as wp

    validate_source()
    torch.manual_seed(317)
    dev = torch.cuda.get_device_properties(0)
    report = dict(
        diagnostic_only=True,
        mode=args.mode,
        gpu=str(dev.uuid),
        torch=torch.__version__,
        warp=wp.__version__,
        cuda=torch.version.cuda,
        source=PINS["source_sha256"],
        release=PINS["release_sha256"] if spec.is_release else None,
        seed=317,
        worker_sha256=sha(Path(__file__)),
        cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
    )
    if probe:
        args.out.mkdir(parents=True, exist_ok=True)
        report.update(geometry() if args.mode == "geometry" else prepared())
    else:
        report.update(rollout(args.mode, args.config, args.out, args.eager, checkpoint=spec))
    validate_source()
    with (args.out / "determinism.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    if args.mode == "geometry":
        for label in ("default", "strict"):
            print(label, report[label]["first_difference"])
        runs = report["strict"]["runs"]
        if any(report["strict"]["first_difference"]) or len({run["mass"] for run in runs}) != 1:
            raise SystemExit("strict geometry diverged")
    elif args.mode == "prepared":
        diff = report["replay"]["first_difference"]
        print(diff, report["max_gradient_relative_error"])
        if any(any(v) for v in diff.values()):
            raise SystemExit("prepared gradient replay diverged")


if __name__ == "__main__":
    main()
