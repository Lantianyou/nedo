"""Unified multi-family online-rollout W=1 trainer CLI for NPCO v2.

Trains across all physics families using zero-leakage procedural samplers with online multi-frame
rollout carry-over so ``UnifiedSolver`` sees cold-start AND deep mid-rollout buckling, compression,
pinch, lift, stick-slip, and two-way rigid-soft HOI states:
  - ``proc_cloth``      : ``ClothCurriculumSampler`` (procedural cloth, membrane/bending/ground)
  - ``tet``             : ``TetCurriculumSampler`` (heterogeneous & near-incompressible Neo-Hookean tets)
  - ``coupled``         : ``CoupledCurriculumSampler`` (``abd+cloth``, ``abd+tet``, ``rod+cloth``, ``rod+abd``, ``4way``)
  - ``hoi_manip``       : ``HOICurriculumSampler`` (zero-leakage procedural two-way surface-IPC + RigidDAT HOI)
  - ``contact_manip``   : online multi-frame rollouts on bilateral pinch, moving-body lift, & stick-slip
  - ``garment_rollout`` : large-mesh SMPL garment clips via ``SceneOracle``
  - ``tet_untangle``    : procedural scrambled/heterogeneous ``TetModelBuilder`` clips via ``SceneOracle``
"""
from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from ..config import Material, PhysicsConfig, SolverConfig, TetMaterial
from ..data.cloth.curriculum import ClothCurriculumSampler
from ..data.coupled import COUPLED_COMBINATIONS, CoupledCurriculumSampler
from ..data.dataset import GarmentDataset, Sequence
from ..data.hoi import HOICurriculumSampler, HOISample
from ..data.tet.curriculum import TetCurriculumSampler
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder, TetModelBuilder
from ..network.checkpoint import load_npco_v2_checkpoint
from ..network.npco import NPCOv2Net, count_parameters
from ..physics.coupled import CoupledSystem
from ..solver.config import NPCOv2Config
from ..solver.oracle import CoupledSystemOracle, SceneOracle
from ..solver.state import PhysicsState
from .trainer import (
    EpisodePool,
    NPCOv2TrainConfig,
    NPCOv2Trainer,
    TrainingEpisode,
    TrainStepMetrics,
)


@dataclass
class _RolloutState:
    x: torch.Tensor
    v: torch.Tensor
    frame: int = 0


@dataclass
class _BenchRolloutState:
    x: torch.Tensor
    v: torch.Tensor
    body: Any
    frame: int = 0


@dataclass
class _GarmentRolloutState:
    seq: Sequence
    x: torch.Tensor
    v: torch.Tensor
    frame: int = 0


def _make_coupled_rollout_episode(
    family: str,
    name: str,
    oracle: CoupledSystemOracle,
    *,
    horizon: int = 24,
    hoi_sample: HOISample | None = None,
) -> TrainingEpisode:
    dt = float(oracle.system.dt)
    state = _RolloutState(
        x=oracle.system.initial_positions.detach().clone(),
        v=oracle.system.initial_velocity.detach().clone(),
    )

    def _reset() -> None:
        state.x = oracle.system.initial_positions.detach().clone()
        state.v = oracle.system.initial_velocity.detach().clone()
        state.frame = 0
        if hoi_sample is not None:
            hoi_sample.update_targets(0.0)
            hoi_sample.step_servo_prev(oracle.system.initial_positions.detach())

    if hoi_sample is not None:
        _reset()

    def _make_state() -> PhysicsState:
        if hoi_sample is not None:
            hoi_sample.update_targets((state.frame + 1) * dt)
        return oracle.make_physics_state(state.x, state.v)

    def _on_complete(phys: PhysicsState, exploded: bool) -> None:
        f_next = state.frame + 1
        if exploded or f_next >= horizon:
            _reset()
            return
        x_new = phys.x.detach().float()
        x_old = phys.x_prev.detach().float()
        v_new = (x_new - x_old) / max(dt, 1e-6)
        v_new[oracle.pinned] = 0.0
        if float(v_new.abs().max().item()) > 25.0 or not bool(torch.isfinite(x_new).all()):
            _reset()
            return
        state.x = x_new
        state.v = v_new
        state.frame = f_next
        if hoi_sample is not None:
            hoi_sample.step_servo_prev(x_new)

    return TrainingEpisode(
        family=family,
        name=name,
        oracle=oracle,
        make_state=_make_state,
        on_complete=_on_complete,
    )


def _build_proc_cloth_episodes(
    device: torch.device, *, count: int, horizon: int, seed: int,
) -> list[TrainingEpisode]:
    sampler = ClothCurriculumSampler(seed=seed + 101, device=device)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        sample = sampler.sample(i)
        dt = float(sample.model.config.dt)
        sys = CoupledSystem(
            name=f"train_cloth_{i:04d}",
            dt=dt,
            device=device,
            cloth_model=sample.model,
            cloth_x0=sample.x0.to(device=device, dtype=torch.float32),
            cloth_v0=sample.v0.to(device=device, dtype=torch.float32),
            cloth_ground_y=None,
            cloth_ground_k=0.0,
        )
        oracle = CoupledSystemOracle(sys)
        episodes.append(_make_coupled_rollout_episode("proc_cloth", sys.name, oracle, horizon=horizon))
    return episodes


def _build_tet_episodes(
    device: torch.device, *, count: int, horizon: int, seed: int,
) -> list[TrainingEpisode]:
    sampler = TetCurriculumSampler(seed=seed + 202, device=device)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        s = sampler.sample(i)
        tet_sys = HeterogeneousTetSystem(
            s.rest.to(device),
            s.tets.to(device),
            tet_mu=s.tet_mu.to(device),
            tet_lam=s.tet_lam.to(device),
            tet_density=s.tet_density.to(device),
            pinned=s.pin_mask.to(device),
            dt=float(s.dt),
            gravity=float(s.gravity),
            has_ground=bool(s.has_ground),
            ground_y=float(s.ground_y),
        )
        sys = CoupledSystem(
            name=f"train_tet_{i:04d}",
            dt=float(s.dt),
            device=device,
            tet=tet_sys,
            tet_x0=s.initial_positions.to(device=device, dtype=torch.float32),
            tet_v0=s.initial_velocity.to(device=device, dtype=torch.float32),
        )
        oracle = CoupledSystemOracle(sys)
        episodes.append(_make_coupled_rollout_episode("tet", sys.name, oracle, horizon=horizon))
    return episodes


def _build_coupled_episodes(
    device: torch.device, *, per_combo: int, horizon: int, seed: int,
) -> list[TrainingEpisode]:
    sampler = CoupledCurriculumSampler(device=device, seed=seed + 303)
    episodes: list[TrainingEpisode] = []
    idx = 0
    for combo in COUPLED_COMBINATIONS:
        fam = "abd_rod_coupled" if combo in ("rod+abd", "abd+cloth", "abd+tet") else "coupled_4way"
        for _ in range(per_combo):
            sys = sampler.sample(idx, combination=combo)
            oracle = CoupledSystemOracle(sys)
            episodes.append(_make_coupled_rollout_episode(fam, sys.name, oracle, horizon=horizon))
            idx += 1
    return episodes


def _build_hoi_episodes(
    device: torch.device, *, count: int, horizon: int, seed: int,
) -> list[TrainingEpisode]:
    sampler = HOICurriculumSampler(seed=seed + 404, device=device, enable_rigid_dat=True)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        hs = sampler.sample(i)
        oracle = CoupledSystemOracle(hs.system)
        episodes.append(
            _make_coupled_rollout_episode(
                "hoi_manip",
                f"proc_hoi_{hs.meta.regime}_{i:04d}",
                oracle,
                horizon=horizon,
                hoi_sample=hs,
            )
        )
    return episodes


def _build_contact_manip_episodes(device: torch.device, *, horizon: int) -> list[TrainingEpisode]:
    from ..bench_v2.scenes_batch1 import build_scene
    from ..benchmark.adapter import BenchProblemOracle

    specs: tuple[tuple[str, str], ...] = (
        ("contact_manip", "cnt_bilateral_pinch"),
        ("contact_manip", "manip_cloth_pinch_lift"),
        ("contact_manip", "fric_stick_slip"),
    )
    episodes: list[TrainingEpisode] = []
    for fam, sid in specs:
        prob = build_scene(sid, device=device)
        oracle = BenchProblemOracle(prob)
        dt = float(prob.dt)
        max_f = min(horizon, max(2, int(prob.manifest.num_frames) - 1))
        st = _BenchRolloutState(
            x=prob.initial_positions.detach().clone(),
            v=torch.zeros_like(prob.initial_positions),
            body=prob.initial_body(),
        )

        def _reset(s: _BenchRolloutState = st, p: Any = prob) -> None:
            s.x = p.initial_positions.detach().clone()
            s.v = torch.zeros_like(p.initial_positions)
            s.body = p.initial_body()
            s.frame = 0

        def _make_state(s: _BenchRolloutState = st, o: Any = oracle, p: Any = prob) -> PhysicsState:
            ctrl = p.control_at(s.frame)
            ctx = p.prepare_step(s.x, s.body, ctrl)
            return o.make_physics_state(s.x, s.v, s.body, ctrl, ctx)

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            s: _BenchRolloutState = st,
            p: Any = prob,
            mf: int = max_f,
            d: float = dt,
        ) -> None:
            f_next = s.frame + 1
            if exploded or f_next >= mf:
                _reset(s, p)
                return
            x_new = phys.x.detach().float()
            x_old = phys.x_prev.detach().float()
            v_new = (x_new - x_old) / max(d, 1e-6)
            v_new[p.pinned] = 0.0
            if float(v_new.abs().max().item()) > 25.0 or not bool(torch.isfinite(x_new).all()):
                _reset(s, p)
                return
            s.x = x_new
            s.v = v_new
            s.body = phys.body_pos
            s.frame = f_next

        episodes.append(
            TrainingEpisode(
                family=fam,
                name=sid,
                oracle=oracle,
                make_state=_make_state,
                on_complete=_on_complete,
            )
        )
    return episodes


def _build_garment_rollout_episodes(
    device: torch.device,
    *,
    dataset_root: Path,
    count: int,
    horizon: int,
    family_slots: int,
    seed: int,
    use_dat: bool = True,
) -> list[TrainingEpisode]:
    """Build large-mesh SMPL garment episodes via ``SceneOracle`` (0% eval overlap)."""
    ds_cfg = SimpleNamespace(
        smpl_root=str(dataset_root / "SMPL_python_v.1.1.0"),
        hood_root=str(dataset_root / "hood_data"),
        ccraft_root=str(dataset_root / "ccraft_data"),
        vto_root=str(dataset_root / "vto-dataset" / "dress"),
        motion_root=str(dataset_root / "vto-dataset" / "motions_dress_shape01_30hz"),
        hood_garments=["tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"],
        ccraft_garments=[
            "beatrice_019::bottom",
            "ben_004::top_tshirt",
            "ben_004::top_coat",
            "ben_004::scarf",
            "aaron_022::bottom_pants",
            "aaron_022::top_blouse",
            "celina_002::top_blouse",
            "cindy_020::bottom_skirt",
        ],
        body_shape_range=[-3.0, 3.0],
    )
    dataset = GarmentDataset(ds_cfg, device=device)
    gen = torch.Generator().manual_seed(seed + 707)
    py_rng = random.Random(seed + 708)

    def _sample_garment_oracle() -> tuple[SceneOracle, Sequence]:
        seq = dataset.sample(gen, steps=max(horizon + 2, 16), factor=10)
        mat = Material(
            density=py_rng.uniform(0.1, 1.0),
            tri_ke=py_rng.uniform(5.0, 25.0),
            tri_ka=py_rng.uniform(10.0, 50.0),
            edge_ke=10.0 ** py_rng.uniform(-5.0, -2.3),
            friction=py_rng.uniform(0.1, 1.5),
            cloth_friction=py_rng.uniform(0.1, 1.5),
        )
        phys_cfg = PhysicsConfig(
            dt=float(seq.dt),
            gravity=9.81,
            body_contact_radius=0.004,
            body_contact_stiffness=1000.0,
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
            friction_eps=0.01,
            contact_model="cubic",
        )
        sol_cfg = SolverConfig(
            dat=bool(use_dat),
            query_radius=0.007,
            dat_gamma=0.85,
            vt_buffer_size=256,
            ee_buffer_size=512,
        )
        model = ModelBuilder(
            seq.rest.to(device),
            seq.faces.to(device),
            pinned=seq.pin_mask.to(device) if bool(seq.pin_mask.any()) else None,
        ).build(mat, phys_cfg, filter_rings=sol_cfg.filter_rings)
        oracle = SceneOracle(
            model,
            seq.body_faces.to(device),
            solver_config=sol_cfg,
            friction_majorizer=True,
        )
        return oracle, seq

    episodes: list[TrainingEpisode] = []
    n_slots = max(1, int(family_slots))
    for i in range(count):
        oracle0, seq0 = _sample_garment_oracle()
        fam_name = f"garment_rollout_{i % n_slots}" if n_slots > 1 else "garment_rollout"
        st = _GarmentRolloutState(
            seq=seq0,
            x=seq0.initial_positions.detach().to(device=device, dtype=torch.float32).clone(),
            v=torch.zeros_like(seq0.initial_positions, device=device, dtype=torch.float32),
        )
        ep_ref: list[TrainingEpisode] = []

        def _resample(s: _GarmentRolloutState = st, ref: list[TrainingEpisode] = ep_ref) -> None:
            new_o, new_seq = _sample_garment_oracle()
            s.seq = new_seq
            s.x = new_seq.initial_positions.detach().to(device=device, dtype=torch.float32).clone()
            s.v = torch.zeros_like(new_seq.initial_positions, device=device, dtype=torch.float32)
            s.frame = 0
            if ref:
                ref[0].oracle = new_o

        def _make_state(s: _GarmentRolloutState = st, ref: list[TrainingEpisode] = ep_ref) -> PhysicsState:
            o_c = ref[0].oracle
            assert isinstance(o_c, SceneOracle)
            b_curr = s.seq.body_at(s.frame)
            b_next = s.seq.body_at(min(s.frame + 1, s.seq.num_steps))
            pins_next = s.seq.pins_at(min(s.frame + 1, s.seq.num_steps))
            return o_c.make_physics_state(
                s.x,
                s.v,
                body_curr=b_curr,
                body_next=b_next,
                pin_targets=pins_next,
                previous_velocity=(s.v if s.frame == 0 else None),
            )

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            s: _GarmentRolloutState = st,
            ref: list[TrainingEpisode] = ep_ref,
            h_max: int = horizon,
        ) -> None:
            o_c = ref[0].oracle
            assert isinstance(o_c, SceneOracle)
            f_next = s.frame + 1
            if exploded or f_next >= min(h_max, int(s.seq.num_steps)):
                _resample(s, ref)
                return
            x_new, v_new, _ = o_c.finalize_frame(phys, compute_energy=False)
            v_new[o_c.pinned] = 0.0
            ratio = o_c.model.edge_ratios(x_new)
            bad_frac = float((ratio > 4.0).float().mean().item())
            if bad_frac > 0.05 or float(v_new.abs().max().item()) > 25.0 or not bool(torch.isfinite(x_new).all()):
                _resample(s, ref)
                return
            s.x = x_new
            s.v = v_new
            s.frame = f_next

        ep = TrainingEpisode(
            family=fam_name,
            name=f"garment_{i:02d}",
            oracle=oracle0,
            make_state=_make_state,
            on_complete=_on_complete,
        )
        ep_ref.append(ep)
        episodes.append(ep)
    return episodes


def _build_tet_untangle_episodes(
    device: torch.device,
    *,
    count: int,
    horizon: int,
    seed: int,
) -> list[TrainingEpisode]:
    """Procedural ``TetModelBuilder`` episodes (including scrambled/inverted states) via ``SceneOracle``."""
    sampler = TetCurriculumSampler(seed=seed + 909, device=device)
    py_rng = random.Random(seed + 910)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        s = sampler.sample(i)
        rest = s.rest.to(device=device, dtype=torch.float32)
        tets = s.tets.to(device=device, dtype=torch.long)
        is_scrambled = i % 2 == 0
        pin_mask = None if is_scrambled else (s.pin_mask.to(device) if bool(s.pin_mask.any()) else None)
        tet_mat = TetMaterial(
            young_modulus=float(py_rng.uniform(2e3, 2e5)),
            poisson_ratio=float(py_rng.uniform(0.25, 0.46)),
            density=float(py_rng.uniform(500.0, 2000.0)),
        )
        phys_cfg = PhysicsConfig(
            dt=1.0 / 300.0 if is_scrambled else float(s.dt),
            gravity=0.0 if is_scrambled else float(s.gravity),
            body_contact_stiffness=0.0,
            cloth_contact_stiffness=0.0,
        )
        sol_cfg = SolverConfig(dat=False)
        model = TetModelBuilder(
            rest,
            tets,
            pinned=pin_mask,
            tet_density=None if is_scrambled else s.tet_density.to(device),
            tet_stiffness_scale=None if is_scrambled else (s.tet_mu / s.tet_mu.mean().clamp_min(1e-6)).to(device),
        ).build(tet_mat, phys_cfg, filter_rings=sol_cfg.filter_rings)
        oracle = SceneOracle(model, None, solver_config=sol_cfg, friction_majorizer=True)
        lo = rest.amin(dim=0)
        hi = rest.amax(dim=0)
        st = _RolloutState(x=rest.clone(), v=torch.zeros_like(rest))
        gen_i = torch.Generator(device=device).manual_seed(seed + 1000 + i)
        init_pos_i = s.initial_positions.to(device=device, dtype=torch.float32)

        def _reset(
            state_d: _RolloutState = st,
            r0: torch.Tensor = rest,
            l0: torch.Tensor = lo,
            h0: torch.Tensor = hi,
            scram: bool = is_scrambled,
            g_loc: torch.Generator = gen_i,
            init_pos: torch.Tensor = init_pos_i,
            o: SceneOracle = oracle,
        ) -> None:
            if scram:
                # Perturb vertices strongly around rest (~40-50% inverted tets) without astronomical initial E
                noise = torch.randn(r0.shape, device=device, dtype=torch.float32, generator=g_loc)
                extent = (h0 - l0).clamp_min(0.05)
                state_d.x = r0 + 0.35 * extent[None] * noise
            else:
                state_d.x = init_pos.clone()
            state_d.v = torch.zeros_like(r0)
            state_d.frame = 0
            o.invalidate_caches()

        _reset()

        def _make_state(state_d: _RolloutState = st, o: SceneOracle = oracle) -> PhysicsState:
            return o.make_physics_state(
                state_d.x,
                state_d.v,
                previous_velocity=(state_d.v if state_d.frame == 0 else None),
            )

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            state_d: _RolloutState = st,
            o: SceneOracle = oracle,
            rst: Any = _reset,
            h_max: int = horizon,
        ) -> None:
            f_next = state_d.frame + 1
            if exploded or f_next >= h_max:
                rst()
                return
            x_new, v_new, _ = o.finalize_frame(phys, compute_energy=False)
            v_new[o.pinned] = 0.0
            if float(v_new.abs().max().item()) > 40.0 or not bool(torch.isfinite(x_new).all()):
                rst()
                return
            state_d.x = x_new
            state_d.v = v_new
            state_d.frame = f_next

        episodes.append(
            TrainingEpisode(
                family="tet_untangle",
                name=f"tet_untangle_{i:02d}",
                oracle=oracle,
                make_state=_make_state,
                on_complete=_on_complete,
            )
        )
    return episodes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train NeDO NPCO v2 unified multi-family learned optimizer",
    )
    parser.add_argument(
        "--out-dir", "--out", dest="out_dir", type=Path, required=True, help="Output directory for checkpoints and metrics"
    )
    parser.add_argument("--steps", type=int, default=800, help="Total optimizer steps")
    parser.add_argument("--episodes-per-step", type=int, default=6, help="Balanced episodes accumulated per step")
    parser.add_argument("--horizon", type=int, default=20, help="Online rollout horizon before episode reset")
    parser.add_argument("--cloth-count", type=int, default=6, help="Procedural cloth episodes")
    parser.add_argument("--tet-count", type=int, default=6, help="Procedural tet episodes")
    parser.add_argument("--coupled-per-combo", type=int, default=2, help="Procedural scenes per coupled combination")
    parser.add_argument("--hoi-count", type=int, default=6, help="Zero-leakage procedural HOI episodes")
    parser.add_argument(
        "--no-contact-manip",
        action="store_true",
        help="Disable contact_manip episodes built via bench_v2 scenes",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Root of Official NeDO datasets (SMPL/hood/ccraft/vto)",
    )
    parser.add_argument("--garment-count", type=int, default=0, help="Large-mesh SMPL garment rollout episodes")
    parser.add_argument("--garment-horizon", type=int, default=60, help="Frames per SMPL garment clip before resampling")
    parser.add_argument(
        "--garment-family-slots",
        type=int,
        default=2,
        help="Distinct family slots for garment sampling weight",
    )
    parser.add_argument(
        "--tet-untangle-count",
        type=int,
        default=0,
        help="SceneOracle scrambled/heterogeneous tet episodes",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional NPCO v2 checkpoint to warm-start from",
    )
    parser.add_argument("--width", type=int, default=64, help="GNN hidden width")
    parser.add_argument("--latent-dim", type=int, default=16, help="GRU latent dimension")
    parser.add_argument(
        "--w-d",
        type=float,
        default=None,
        help="Unified dense subspace trust weight (default: 0.35, or checkpoint value on warm-start)",
    )
    parser.add_argument(
        "--w-c",
        type=float,
        default=None,
        help="Unified coarse subspace trust weight (default: 0.15, or checkpoint value on warm-start)",
    )
    parser.add_argument(
        "--amg-refresh-interval",
        type=int,
        default=None,
        help="AMG refresh interval inside each frame (default: 1, or checkpoint value on warm-start)",
    )
    parser.add_argument(
        "--amg-frame-refresh",
        type=int,
        default=None,
        help="AMG frame refresh interval (default: 1, or checkpoint value on warm-start)",
    )
    parser.add_argument("--lr", type=float, default=8e-4, help="Peak AdamW learning rate")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="Final cosine LR")
    parser.add_argument("--k-choices", type=str, default="8,15", help="Comma-separated K budgets sampled per step")
    parser.add_argument("--max-escalations-train", type=int, default=0, help="Tier-1 escalations allowed in training")
    parser.add_argument(
        "--save-interval", "--save-every", dest="save_interval", type=int, default=100, help="Checkpoint save interval"
    )
    parser.add_argument(
        "--log-interval", "--log-every", dest="log_interval", type=int, default=20, help="Log print interval"
    )
    parser.add_argument(
        "--auto-bench",
        type=str,
        choices=("funnel", "fast", "standard", "extended"),
        default=None,
        help="Emit atomic auto_bench/*.ready checkpoint notices for asynchronous screening/promotion",
    )
    parser.add_argument(
        "--screen-scene",
        type=str,
        default="extreme_stiff_1e8_coupled",
        help="Development screen scene ID published in auto_bench/*.ready events",
    )
    parser.add_argument("--screen-k", type=int, default=30, help="Iteration budget K for auto_bench screening")
    parser.add_argument(
        "--screen-patience",
        type=int,
        default=0,
        help="Consecutive rejected screens before early stop (0 disables early stop)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Training device")
    return parser


def _init_distributed(requested_device: str) -> tuple[int, int, int, torch.device, bool]:
    """Initialize process group when launched under ``torch.distributed.run`` (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    req_dev = torch.device(requested_device)
    created_pg = False
    if world_size > 1:
        if req_dev.type == "cuda":
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            dev = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
            created_pg = True
        return rank, world_size, local_rank, dev, created_pg
    return 0, 1, 0, req_dev, False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.amg_refresh_interval is not None and args.amg_refresh_interval < 1:
        raise ValueError(f"--amg-refresh-interval must be >= 1, got {args.amg_refresh_interval}")
    if args.amg_frame_refresh is not None and args.amg_frame_refresh < 1:
        raise ValueError(f"--amg-frame-refresh must be >= 1, got {args.amg_frame_refresh}")
    if args.screen_k < 1:
        raise ValueError(f"--screen-k must be >= 1, got {args.screen_k}")
    if args.screen_patience < 0:
        raise ValueError(f"--screen-patience must be >= 0, got {args.screen_patience}")

    rank, world_size, _local_rank, dev, created_pg = _init_distributed(args.device)
    try:
        rank_seed = int(args.seed) + 1000 * rank
        torch.manual_seed(rank_seed)
        k_choices = tuple(int(tok.strip()) for tok in args.k_choices.split(",") if tok.strip())

        train_cfg = NPCOv2TrainConfig(
            total_steps=args.steps,
            lr=args.lr,
            min_lr=args.min_lr,
            episodes_per_step=args.episodes_per_step,
            k_choices=k_choices,
            max_escalations_train=args.max_escalations_train,
            log_interval=args.log_interval,
            save_interval=args.save_interval,
            seed=args.seed,
            auto_bench=args.auto_bench,
            screen_scene=args.screen_scene,
            screen_k=args.screen_k,
            screen_patience=args.screen_patience,
        )

        episodes: list[TrainingEpisode] = []
        if args.cloth_count > 0:
            episodes.extend(_build_proc_cloth_episodes(dev, count=args.cloth_count, horizon=args.horizon, seed=rank_seed))
        if args.tet_count > 0:
            episodes.extend(_build_tet_episodes(dev, count=args.tet_count, horizon=args.horizon, seed=rank_seed))
        if args.coupled_per_combo > 0:
            episodes.extend(
                _build_coupled_episodes(dev, per_combo=args.coupled_per_combo, horizon=args.horizon, seed=rank_seed)
            )
        if args.hoi_count > 0:
            episodes.extend(_build_hoi_episodes(dev, count=args.hoi_count, horizon=args.horizon, seed=rank_seed))
        if not args.no_contact_manip:
            episodes.extend(_build_contact_manip_episodes(dev, horizon=args.horizon))
        if args.garment_count > 0:
            if args.dataset_root is None:
                raise ValueError("--dataset-root is required when --garment-count > 0")
            episodes.extend(
                _build_garment_rollout_episodes(
                    dev,
                    dataset_root=args.dataset_root,
                    count=args.garment_count,
                    horizon=args.garment_horizon,
                    family_slots=args.garment_family_slots,
                    seed=rank_seed,
                )
            )
        if args.tet_untangle_count > 0:
            episodes.extend(
                _build_tet_untangle_episodes(
                    dev,
                    count=args.tet_untangle_count,
                    horizon=args.horizon,
                    seed=rank_seed,
                )
            )
        pool = EpisodePool(episodes, seed=rank_seed)

        if args.init_checkpoint is not None:
            model, loaded_cfg, meta = load_npco_v2_checkpoint(
                args.init_checkpoint,
                device=dev,
                use_ema=True,
                eval_mode=False,
            )
            solver_cfg = replace(
                loaded_cfg,
                w_d=(loaded_cfg.w_d if args.w_d is None else float(args.w_d)),
                w_c=(loaded_cfg.w_c if args.w_c is None else float(args.w_c)),
                bptt_window=1,
                amg_refresh_interval=(
                    loaded_cfg.amg_refresh_interval
                    if args.amg_refresh_interval is None
                    else int(args.amg_refresh_interval)
                ),
                amg_frame_refresh=(
                    loaded_cfg.amg_frame_refresh
                    if args.amg_frame_refresh is None
                    else int(args.amg_frame_refresh)
                ),
                use_core_cuda_graph=False,
                use_fused_kernels=(dev.type == "cuda"),
            )
            if rank == 0:
                print(
                    f"[npco-v2] warm-started from {args.init_checkpoint} "
                    f"(step={meta.get('step', '?')}, width={solver_cfg.width}, "
                    f"w_d={solver_cfg.w_d}, w_c={solver_cfg.w_c}, "
                    f"amg_refresh={solver_cfg.amg_refresh_interval})",
                    flush=True,
                )
        else:
            default_cfg = NPCOv2Config()
            solver_cfg = NPCOv2Config(
                width=args.width,
                latent_dim=args.latent_dim,
                use_learned_vcycle=True,
                w_d=(default_cfg.w_d if args.w_d is None else float(args.w_d)),
                w_c=(default_cfg.w_c if args.w_c is None else float(args.w_c)),
                amg_refresh_interval=(
                    default_cfg.amg_refresh_interval
                    if args.amg_refresh_interval is None
                    else int(args.amg_refresh_interval)
                ),
                amg_frame_refresh=(
                    default_cfg.amg_frame_refresh
                    if args.amg_frame_refresh is None
                    else int(args.amg_frame_refresh)
                ),
                bptt_window=1,
                use_fused_kernels=(dev.type == "cuda"),
            )
            torch.manual_seed(args.seed)
            model = NPCOv2Net(
                use_learned_vcycle=solver_cfg.use_learned_vcycle,
                width=solver_cfg.width,
                latent_dim=solver_cfg.latent_dim,
            ).to(dev)

        # Ensure all DDP ranks start with bit-identical initial parameters
        if world_size > 1 and dist.is_initialized():
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)

        if rank == 0:
            print(
                f"[npco-v2] params={count_parameters(model):,} | world_size={world_size} "
                f"| total_episodes={len(episodes)} | families={pool.families} | steps={args.steps} "
                f"| K={k_choices} | w_d={solver_cfg.w_d} w_c={solver_cfg.w_c} "
                f"| amg_refresh={solver_cfg.amg_refresh_interval}",
                flush=True,
            )

        trainer = NPCOv2Trainer(model, solver_cfg, train_cfg, pool, rank=rank, world_size=world_size)

        def _log(m: TrainStepMetrics) -> None:
            if m.step == 1 or m.step % train_cfg.log_interval == 0 or m.step == args.steps:
                fam_str = " ".join(f"{k}={v:.3f}" for k, v in sorted(m.family_losses.items()))
                print(
                    f"[step {m.step:04d}/{args.steps}] loss={m.loss_total:.4f} "
                    f"(acc={m.loss_acc:.4f} prop={m.loss_prop:.4f} feas={m.loss_feas:.4f}) "
                    f"| gnorm={m.grad_norm:.3f} | t0_acc={m.tier0_accept_rate * 100:.1f}% "
                    f"| lr={m.lr:.2e} | {m.wall_ms:.0f}ms | {fam_str}",
                    flush=True,
                )

        trainer.train(args.steps, out_dir=args.out_dir, on_step=_log)
        return 0
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
