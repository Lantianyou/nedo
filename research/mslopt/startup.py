"""First-update ablations under the native physical oracle.

plain changes only initial state. history reuses the first *actual* update.
probe and energy are explicit numerical calibration controls. Never count
their extra calls as free. All variants use UnifiedSolver's ordinary frame loop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unified_eval as ue  # noqa: E402
from response import predict_log_gain  # noqa: E402
from transition import history  # noqa: E402

from nedo.solver.unified import UnifiedSolver  # noqa: E402


def secant_factor(grad, dx, delta_grad, *, objective="energy"):
    """Scale along dx for a secant model. This control uses a numerical rule."""
    if objective == "energy":
        numerator = -(grad * dx).sum()
        denominator = (delta_grad * dx).sum()
    elif objective == "residual":
        numerator = -(grad * delta_grad).sum()
        denominator = delta_grad.square().sum()
    else:
        raise ValueError(objective)
    return positive_ratio(numerator, denominator)


def positive_ratio(num, den):
    valid = (num > 0) & (den > 0)
    ratio = num / den.clamp_min(1e-30)
    return torch.where(valid, ratio.clamp(1e-5, 100.0), torch.ones_like(ratio))


class Prefix:
    """A per-solve wrapper. A new frame never inherits a previous frame's probe."""

    def __init__(self, net, method, initial_scale, steps, damping, sync, weights=None):
        self.weights = weights
        self.net = net
        self.initial_scale = initial_scale
        self.method = method
        self.steps = steps
        self.damping = damping
        self.sync = sync
        self.oracle = None
        self.phys = None
        self.extra_grads = 0
        self.extra_energies = 0

    def __call__(self, grad, previous, last, log_scale, pinned, graph, iteration):
        if self.method == "history" and iteration == 1:
            # k=0 was an actual, budgeted move. Complete that same line at k=1.
            a = secant_factor(previous.double(), last.double(), (grad - previous).double()).float()
            a = a * self.damping
            return (a - 1) * last, log_scale + a.log() if self.sync else log_scale
        dx, next_log = self.net(grad, previous, last, log_scale, pinned, graph, iteration)
        if iteration >= self.steps or self.method in ("ls", "plain", "history"):
            return dx, next_log
        oracle, phys = self.oracle, self.phys
        assert oracle is not None and phys is not None
        g, d = grad.double(), dx.double()
        if self.method == "transition" and iteration == 1:
            # Only the realized state, no candidate evaluation on this step.
            assert self.weights is not None
            h = history(previous.double(), g, last.double(), d)
            s = (h @ self.weights[4:-1] + self.weights[-1]).float()
            return dx * s.exp(), next_log + s
        if self.method == "energy":
            # Two actual objective evaluations per calibrated step.
            e0 = oracle.evaluate_lagged_energy(phys, phys.x, x_lag=phys.x)
            e1 = oracle.evaluate_lagged_energy(phys, phys.x + d, x_lag=phys.x)
            self.extra_energies += 2
            slope = (g * d).sum()
            a = positive_ratio(-slope, 2 * (e1 - e0 - slope))
        else:
            trial = oracle.evaluate_direct_step(phys, phys.x + d, x_lag=phys.x, need_energy=False)
            self.extra_grads += 1
            if not trial.direct_fast_path:
                raise RuntimeError("Gradient probes require a gradient-only oracle")
            if self.method in ("learned", "online", "transition"):
                # No explicit step cap, line minimizer, acceptance test or retry.
                assert self.weights is not None
                log_gain = predict_log_gain(g, d, trial.grad_f64 - g, self.weights[:4]).float()
                return dx * log_gain.exp(), next_log + log_gain
            obj = "residual" if self.method == "minres" else "energy"
            a = secant_factor(g, d, trial.grad_f64 - g, objective=obj)
        a = a.float() * self.damping
        return dx * a, next_log + a.log() if self.sync else next_log


class PrefixSolver(UnifiedSolver):
    def __init__(self, model: Prefix, cfg):
        super().__init__(None, cfg, direct_model=model)
        self.prefix = model

    def solve_frame(self, oracle, phys, opt, budget=None, *, record_trace=False, tracker=None):
        if record_trace or not oracle._can_use_direct_fast_eval() or oracle.dat_enabled:
            raise ValueError("Inference study limited to plain single-domain physical oracles")
        model = self.prefix
        model.oracle, model.phys = oracle, phys
        model.extra_grads = model.extra_energies = 0
        try:
            result = super().solve_frame(oracle, phys, opt, budget, tracker=tracker)
            result.telemetry.energy_evals += model.extra_energies
            result.telemetry.grad_evals += model.extra_grads
            result.telemetry.direct_fast_evals += model.extra_grads
            return result
        finally:
            model.oracle = model.phys = None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=("1205", "1208", "ms"), default="1208")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--method",
        choices=("ls", "plain", "probe", "minres", "energy", "history", "learned", "online", "transition"),
        required=True,
    )
    p.add_argument("--scale", type=float)
    p.add_argument(
        "--learned-radius", action="store_true", help="Load the cloth-trained reference scale; omit --scale."
    )
    p.add_argument("--damping", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("--ks", default="1,5,8,15,30")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--seed", type=int, default=873190)
    p.add_argument("--families", default="proc_cloth,tet")
    args = p.parse_args(argv)
    if args.learned_radius:
        if args.scale is not None or args.method not in ("plain", "online", "transition"):
            p.error("Use --learned-radius with plain, online or transition and no --scale")
        trained = json.loads(Path(__file__).with_name("radius.json").read_text())
        args.scale = trained["radius"]
    elif args.scale is None:
        args.scale = 1e-4
    if not (args.scale > 0 and args.damping > 0 and args.steps >= 1 and args.frames >= 1 and args.count >= 1):
        p.error("Scales, steps, frames and count must be positive")
    device = torch.device("cuda")
    ks = ue.parse_ks(args.ks)
    families = ue.parse_families(args.families)
    saved = {}
    if args.variant == "ms":
        if not args.checkpoint:
            p.error("Supply an MS checkpoint")
        cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_config"]
        saved = {k: cfg[k] for k in ("width", "levels", "fusion")}
    spec = ue.build_solver(
        variant=args.variant, device=device, inputs_dir=args.inputs, checkpoint=args.checkpoint, **saved
    )
    net = spec.solver.direct_model
    if args.learned_radius and (spec.checkpoint_sha256 != trained["sha256"] or args.seed in trained["train_seeds"]):
        p.error("Wrong backbone or overlapping seed for the learned reference scale")
    weights = None
    if args.method in ("learned", "online", "transition"):
        if args.no_sync or args.damping != 1.0:
            p.error("The learned head always updates memory and has no damping")
        if args.method == "learned":
            head = json.loads(Path(__file__).with_name("response.json").read_text())
            values = head["weights"]
        else:
            head = (
                trained if args.learned_radius else json.loads(Path(__file__).with_name("transition.json").read_text())
            )
            if spec.checkpoint_sha256 != head["sha256"] or args.seed in head["train_seeds"]:
                p.error("Wrong backbone or overlapping seed for the online study")
            values = head["first"]
            if args.method == "transition":
                if args.steps != 2:
                    p.error("Use --steps 2 for the history-only second transition")
                values = values + head["second"]
        weights = torch.tensor(values, device=device, dtype=torch.float64)
    prefix = Prefix(net, args.method, args.scale, args.steps, args.damping, not args.no_sync, weights)
    solver = PrefixSolver(prefix, spec.solver.cfg)
    plain = args.method != "ls"
    torch.manual_seed(args.seed)
    cases = ue.build_eval_cases(
        device, count=args.count, seed=args.seed, families=families, no_ls=plain, prefer_direct=True
    )

    def run(chosen, budgets, frames):
        return ue.evaluate_cases(
            solver=solver, variant=args.variant, cases=chosen, ks=budgets, frames=frames, device=device, no_ls=plain
        )

    warm = run([next(c for c in cases if c.family == f) for f in families], (2,), 1)
    if any(r["failed"] for r in warm):
        print("Warning: warmup failed", [(r["name"], r["failure_reason"]) for r in warm])
    rows = run(cases, ks, args.frames)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        git_sha=ue._git_head_short(),
        params=spec.num_params + int(args.learned_radius) + (weights.numel() if weights is not None else 0),
        sha256=spec.checkpoint_sha256,
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ks=list(ks),
        families=list(families),
        device=torch.cuda.get_device_name(),
    )
    (args.out / "study.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    print("rows", len(rows), "failed", sum(r["failed"] for r in rows))


if __name__ == "__main__":
    main()
