"""Pre-compute exact float64 Newton reference trajectories on OOD-isolated procedural CoupledCurriculumSampler scenes.

Strictly training-only: never imports or touches any Dev or Holdout benchmark scene.
Saves per-scene float32 `(x_traj, v_traj)` shards so `CoupledFamilyAdapter` can blend
exact variational energy loss with condition-number-free displacement supervision `||x - x*||`
at zero runtime reference-solve cost.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from nedo.data.coupled import CoupledCurriculumSampler
from nedo.physics.coupled import solve_coupled_reference


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--seed", type=int, default=9001)
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=200)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--max-iter", type=int, default=25)
    p.add_argument("--stiffness-max", type=float, default=1e6)
    p.add_argument("--coupling-max", type=float, default=1e7)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sampler = CoupledCurriculumSampler(
        seed=args.seed,
        device=device,
        stiffness_span_range=(1e2, args.stiffness_max),
        mass_ratio_range=(1.0, 1e3),
        coupling_stiffness_range=(1e2, args.coupling_max),
    )

    t0 = time.perf_counter()
    saved = 0
    for idx in range(args.start_idx, args.end_idx):
        out_path = out_dir / f"scene_{idx:05d}.pt"
        if out_path.exists():
            saved += 1
            continue
        sys_c = sampler.sample(idx)
        pos = sys_c.initial_positions.clone()
        vel = sys_c.initial_velocity.clone()
        x_list = [pos.detach().cpu().float()]
        v_list = [vel.detach().cpu().float()]
        ok = True
        for _ in range(args.frames):
            inert = pos + sys_c.dt * vel
            if bool(sys_c.pinned.any()):
                inert[sys_c.pinned] = pos[sys_c.pinned]
            try:
                x_star, _ = solve_coupled_reference(
                    sys_c, inert, inert, pos, max_iter=args.max_iter,
                )
            except Exception as exc:
                print(f"[warn] idx={idx} {sys_c.name} failed: {exc}", flush=True)
                ok = False
                break
            if (not bool(torch.isfinite(x_star).all())) or float(x_star.abs().max().item()) > 100.0:
                ok = False
                break
            vel = (x_star - pos) / sys_c.dt
            pos = x_star.detach()
            x_list.append(pos.detach().cpu().float())
            v_list.append(vel.detach().cpu().float())
        if ok:
            torch.save(
                {
                    "seed": args.seed,
                    "index": idx,
                    "name": sys_c.name,
                    "stiffness_max": args.stiffness_max,
                    "coupling_max": args.coupling_max,
                    "x_traj": torch.stack(x_list, dim=0),
                    "v_traj": torch.stack(v_list, dim=0),
                },
                out_path,
            )
            saved += 1
        if (idx - args.start_idx + 1) % 5 == 0 or idx == args.end_idx - 1:
            print(
                f"[shard {args.start_idx}:{args.end_idx}] done={idx - args.start_idx + 1}/{args.end_idx - args.start_idx} "
                f"saved={saved} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
