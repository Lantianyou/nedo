"""Two reusable CUDA Graphs for learned startup and ordinary direct steps.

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


@torch.no_grad()
def measure(spec, case, weights, k, steps, repeats):
    oracle = case.oracle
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
    for module in (early, net):
        session.model = module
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

        ref, _, _, tel = reference()
        ref_times = [reference()[1] for _ in range(5)]
        samples = []
        for _ in range(repeats + 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            session.reset_buffers(phys)
            for j in range(k):
                graphs[int(j >= steps)].replay()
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
                diff=compare_snapshots(replay, ref, oracle.pinned),
                eager=compute_post_solve_diagnostics(oracle, phys, ref.x),
                replay=compute_post_solve_diagnostics(oracle, phys, replay.x),
            )
        )
    return dict(name=case.name, n=int(oracle.num_nodes), setup=setup, results=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1920393)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.steps, args.k, args.count, args.repeats) < 1 or args.steps > args.k:
        parser.error("Invalid budget")
    device = torch.device("cuda")
    spec = build_solver(variant="1208", device=device, inputs_dir=args.inputs)
    head = json.loads(Path(__file__).with_name("response.json").read_text())
    weights = torch.tensor(head["weights"], device=device, dtype=torch.float64)
    torch.manual_seed(args.seed)
    cases = build_eval_cases(
        device, count=args.count, seed=args.seed, families=("proc_cloth", "tet"), no_ls=True, prefer_direct=True
    )
    records = [measure(spec, c, weights, args.k, args.steps, args.repeats) for c in cases]
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(gpu=torch.cuda.get_device_name(), seed=args.seed, k=args.k, steps=args.steps, records=records)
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
