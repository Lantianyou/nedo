"""Reusable CUDA Graphs for learned startup and ordinary direct steps.

Capture once per static topology, reset the complete state between trials and
exercise both the original velocity and an altered one on each captured graph.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from graph_replay import (
    PureDirect1208GraphRunner,
    build_eval_cases,
    build_solver,
    compare_snapshots,
    compute_post_solve_diagnostics,
    run_unified_solver_frame,
)
from startup import Prefix, PrefixSolver
from unified_eval import configure_oracle_step_policy


class Phase(torch.nn.Module):
    """Capture with the correct recurrent phase fixed at graph creation."""

    def __init__(self, head, index):
        super().__init__()
        self.head = head
        self.index = index

    def forward(self, *args):
        return self.head(*args[:-1], self.index)


@torch.no_grad()
def measure(spec, case, weights, k, steps, repeats):
    oracle = case.oracle
    protected = oracle.step_policy
    if not protected.use_line_search:
        raise ValueError("Need the original protected policy")
    spec.solver.reuse_direct_energy = True
    direct = configure_oracle_step_policy(oracle, no_ls=True)
    net = spec.solver.direct_model
    initial = net.initial_scale

    def head():
        return Prefix(net, "learned", initial, steps, 1.0, True, weights)

    solver = replace(spec, solver=PrefixSolver(head(), spec.solver.cfg))
    session = PureDirect1208GraphRunner(oracle, net, initial_scale=initial)
    phys = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
    early = head()
    early.oracle, early.phys = oracle, session.phys_buf
    graphs = []
    setup = []
    # A9 needs a separate capture after the fifth proposal. Use the true
    # iteration value for the first step of each distinct execution path.
    schedule = [0, steps]
    if net.fusion == "early_scale":
        if steps > 5:
            raise ValueError("A9 startup longer than the early phase")
        if steps < 5:
            schedule.append(5)
    elif net.levels != 1:
        raise ValueError("Only original and A9 supported")
    for index in schedule:
        session.model = Phase(early, index)
        state = session.capture_step_graph(phys)
        if not state.succeeded:
            raise RuntimeError(state.error)
        setup.append(asdict(state))
        assert session.step_graph is not None
        graphs.append(session.step_graph)
    results = []
    for velocity in (1.0, -0.75):
        c = replace(case, initial_velocity=case.initial_velocity * velocity)
        phys = oracle.make_physics_state(c.initial_positions, c.initial_velocity)

        def reference(c=c):
            return run_unified_solver_frame(solver, c, k_steps=k, initial_scale=initial, device=torch.device("cuda"))

        try:
            oracle._step_policy = protected

            def baseline(c=c):
                return run_unified_solver_frame(spec, c, k_steps=k, initial_scale=initial, device=torch.device("cuda"))

            ls, _, _, cost = baseline()
            ls_times = [baseline()[1] for _ in range(3)]
            if cost["line_search_calls"] != k:
                raise ValueError("Missing line search control")
        finally:
            oracle._step_policy = direct
        ref, _, _, tel = reference()
        repeats_eager = [reference() for _ in range(3)]
        ref_times = [t[1] for t in repeats_eager]
        # Precompute the replay sequence. No per-step sync or runtime branching.
        repeat_graphs = [graphs[sum(j >= threshold for threshold in schedule) - 1] for j in range(k)]
        samples = []
        for _ in range(repeats + 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            session.reset_buffers(phys)
            for graph in repeat_graphs:
                graph.replay()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
        replay = session.snapshot()
        results.append(
            dict(
                velocity_factor=velocity,
                wall_ms=statistics.median(samples[2:]),
                samples_ms=samples[2:],
                eager_ms=statistics.median(ref_times),
                eager_samples_ms=ref_times,
                telemetry=tel,
                ls_ms=statistics.median(ls_times),
                ls_samples_ms=ls_times,
                ls_cost=cost,
                ls=compute_post_solve_diagnostics(oracle, phys, ls.x),
                eager_noise=compare_snapshots(repeats_eager[-1][0], ref, oracle.pinned),
                diff=compare_snapshots(replay, ref, oracle.pinned),
                eager=compute_post_solve_diagnostics(oracle, phys, ref.x),
                replay=compute_post_solve_diagnostics(oracle, phys, replay.x),
            )
        )
    oracle._step_policy = protected
    return dict(name=case.name, n=int(oracle.num_nodes), setup=setup, results=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=1920393)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.steps, args.k, args.count, args.repeats) < 1 or args.steps > args.k:
        parser.error("Invalid budget")
    device = torch.device("cuda")
    if args.checkpoint:
        spec = build_solver(
            variant="ms", device=device, checkpoint=args.checkpoint, width=192, levels=3, fusion="early_scale"
        )
    else:
        spec = build_solver(variant="1208", device=device, inputs_dir=args.inputs)
    head = json.loads(Path(__file__).with_name("response.json").read_text())
    weights = torch.tensor(head["weights"], device=device, dtype=torch.float64)
    torch.manual_seed(args.seed)
    cases = build_eval_cases(
        device, count=args.count, seed=args.seed, families=("proc_cloth", "tet"), no_ls=False, prefer_direct=True
    )
    records = [measure(spec, c, weights, args.k, args.steps, args.repeats) for c in cases]
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(
        sha256=spec.checkpoint_sha256,
        params=spec.num_params + 4,
        gpu=torch.cuda.get_device_name(),
        seed=args.seed,
        k=args.k,
        steps=args.steps,
        records=records,
    )
    (args.out / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for r in records:
        print(
            r["name"],
            r["n"],
            [
                (v["wall_ms"], v["eager_ms"], v["diff"]["max_abs_x"], v["eager"]["rel_grad"], v["replay"]["rel_grad"])
                for v in r["results"]
            ],
        )


if __name__ == "__main__":
    main()
