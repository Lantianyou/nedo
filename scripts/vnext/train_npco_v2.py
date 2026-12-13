"""Unified 8-family W=1 trainer CLI for NeDO vNext (NPCO v2).

Combines:
  - Procedural `CoupledCurriculumSampler` multi-physics episodes (`abd+cloth`, `abd+tet`,
    `rod+cloth`, `rod+abd`, `4way`) using strictly odd training topologies disjoint from OOD scenes.
  - Procedural contact/friction/HOI episodes (non-snapshot randomized frame starts).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from nedo.bench_hoi.scenes_hoi import build_hoi_scene
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.data.coupled import COUPLED_COMBINATIONS, CoupledCurriculumSampler
from nedo.vnext import (
    BenchProblemOracle,
    CoupledSystemOracle,
    EpisodePool,
    NPCOv2Config,
    NPCOv2Net,
    NPCOv2TrainConfig,
    NPCOv2Trainer,
    TrainingEpisode,
    count_parameters,
)


def _build_coupled_episodes(
    device: torch.device,
    *,
    per_combination: int = 2,
    seed: int = 0,
) -> list[TrainingEpisode]:
    sampler = CoupledCurriculumSampler(device=device, seed=seed)
    episodes: list[TrainingEpisode] = []
    idx = 0
    for combo in COUPLED_COMBINATIONS:
        for _ in range(per_combination):
            sys = sampler.sample(idx, combination=combo)
            oracle = CoupledSystemOracle(sys)
            rng = random.Random(seed + 1000 + idx)

            def _make_state(o: CoupledSystemOracle = oracle, r: random.Random = rng):
                x = o.system.initial_positions.detach().clone()
                v = o.system.initial_velocity.detach().clone()
                jitter = r.uniform(0.5, 1.5)
                return o.make_physics_state(x, v * jitter)

            episodes.append(
                TrainingEpisode(
                    family=f"coupled_{combo.replace('+', '_')}",
                    name=sys.name,
                    oracle=oracle,
                    make_state=_make_state,
                )
            )
            idx += 1
    return episodes


def _build_contact_and_hoi_episodes(
    device: torch.device,
    *,
    seed: int = 0,
) -> list[TrainingEpisode]:
    specs: tuple[tuple[str, str, bool], ...] = (
        ("contact_manip", "cnt_bilateral_pinch", False),
        ("fric_manip", "fric_stick_slip", False),
        ("hoi_manip", "hoi_soft_pad_rigid_twist", True),
        ("hoi_manip", "hoi_rigid_block_grasp_lift", True),
    )
    episodes: list[TrainingEpisode] = []
    for i, (fam, sid, is_hoi) in enumerate(specs):
        prob = build_hoi_scene(sid, device=device) if is_hoi else build_scene(sid, device=device)
        oracle = BenchProblemOracle(prob)
        rng = random.Random(seed + 5000 + i)
        n_frames = max(2, int(prob.manifest.num_frames))

        def _make_state(o: BenchProblemOracle = oracle, r: random.Random = rng, nf: int = n_frames):
            f_idx = r.randrange(min(nf, 8))
            x = o.problem.initial_positions.detach().clone()
            v = torch.zeros_like(x)
            b = o.problem.initial_body()
            ctrl = o.problem.control_at(f_idx)
            ctx = o.problem.prepare_step(x, b, ctrl)
            return o.make_physics_state(x, v, b, ctrl, ctx)

        episodes.append(TrainingEpisode(family=fam, name=sid, oracle=oracle, make_state=_make_state))
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeDO vNext (NPCO v2) unified learned optimizer")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and metrics")
    parser.add_argument("--steps", type=int, default=600, help="Total optimizer steps")
    parser.add_argument("--episodes-per-step", type=int, default=4, help="Balanced episodes accumulated per step")
    parser.add_argument("--coupled-per-combo", type=int, default=2, help="Procedural scenes per coupled combination")
    parser.add_argument("--width", type=int, default=64, help="GNN hidden width")
    parser.add_argument("--latent-dim", type=int, default=16, help="GRU latent dimension")
    parser.add_argument("--lr", type=float, default=8e-4, help="Peak AdamW learning rate")
    parser.add_argument("--max-escalations-train", type=int, default=0, help="Tier-1 escalations allowed in training")
    parser.add_argument("--save-interval", type=int, default=100, help="Checkpoint save interval")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Training device")
    parser.add_argument("--include-contact-hoi", action="store_true", default=True, help="Include contact & HOI families")
    args = parser.parse_args()

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)

    solver_cfg = NPCOv2Config(
        width=args.width,
        latent_dim=args.latent_dim,
        use_learned_vcycle=True,
        bptt_window=1,
        use_fused_kernels=(dev.type == "cuda"),
    )
    train_cfg = NPCOv2TrainConfig(
        total_steps=args.steps,
        lr=args.lr,
        episodes_per_step=args.episodes_per_step,
        max_escalations_train=args.max_escalations_train,
        save_interval=args.save_interval,
        seed=args.seed,
    )

    episodes = _build_coupled_episodes(dev, per_combination=args.coupled_per_combo, seed=args.seed)
    if args.include_contact_hoi:
        episodes.extend(_build_contact_and_hoi_episodes(dev, seed=args.seed))
    pool = EpisodePool(episodes, seed=args.seed)

    model = NPCOv2Net(
        use_learned_vcycle=solver_cfg.use_learned_vcycle,
        width=solver_cfg.width,
        latent_dim=solver_cfg.latent_dim,
    ).to(dev)
    print(
        f"[npco-v2] params={count_parameters(model):,} | families={pool.families} | steps={args.steps}",
        flush=True,
    )

    trainer = NPCOv2Trainer(model, solver_cfg, train_cfg, pool)

    def _log(m) -> None:
        if m.step == 1 or m.step % train_cfg.log_interval == 0 or m.step == args.steps:
            print(
                f"[step {m.step:04d}/{args.steps}] loss={m.loss_total:.4f} "
                f"(acc={m.loss_acc:.4f} prop={m.loss_prop:.4f} feas={m.loss_feas:.4f}) "
                f"| gnorm={m.grad_norm:.3f} | t0_acc={m.tier0_accept_rate * 100:.1f}% "
                f"| lr={m.lr:.2e} | {m.wall_ms:.0f}ms",
                flush=True,
            )

    trainer.train(args.steps, out_dir=args.out_dir, on_step=_log)


if __name__ == "__main__":
    main()
