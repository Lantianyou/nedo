"""Unified 8-family online-rollout W=1 trainer CLI for NeDO vNext (NPCO v2).

Trains across all 8 physics families using zero-leakage procedural samplers with online multi-frame
rollout carry-over (so the solver sees cold-start AND deep mid-rollout buckling, compression,
pinch, lift, stick-slip, and two-way rigid-soft HOI states):
  - `proc_cloth`    : `ClothCurriculumSampler` (odd-grid procedural cloth, membrane/bending/ground)
  - `tet`           : `TetCurriculumSampler` (heterogeneous & near-incompressible Neo-Hookean tets)
  - `coupled`       : `CoupledCurriculumSampler` (`abd+cloth`, `abd+tet`, `rod+cloth`, `rod+abd`, `4way`)
  - `hoi_manip`     : `HOICurriculumSampler` (zero-leakage procedural two-way surface-IPC + RigidDAT HOI)
  - `contact_manip` : online multi-frame rollouts on bilateral pinch, moving-body lift, & stick-slip
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial
from nedo.data.cloth.curriculum import ClothCurriculumSampler
from nedo.data.coupled import COUPLED_COMBINATIONS, CoupledCurriculumSampler
from nedo.data.dataset import GarmentDataset
from nedo.data.tet.curriculum import TetCurriculumSampler
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.physics.coupled import CoupledSystem
from nedo.train.multiphysics.hoi_manip import HOICurriculumSampler, HOISample
from nedo.vnext import (
    BenchProblemOracle,
    CoupledSystemOracle,
    EpisodePool,
    FoundationSolverOracle,
    NPCOv2Config,
    NPCOv2Net,
    NPCOv2TrainConfig,
    NPCOv2Trainer,
    PhysicsState,
    TrainingEpisode,
    count_parameters,
    load_npco_v2_checkpoint,
)


def _make_coupled_rollout_episode(
    family: str,
    name: str,
    oracle: CoupledSystemOracle,
    *,
    horizon: int = 24,
    hoi_sample: HOISample | None = None,
) -> TrainingEpisode:
    dt = float(oracle.system.dt)
    state: dict[str, object] = {
        "x": oracle.system.initial_positions.detach().clone(),
        "v": oracle.system.initial_velocity.detach().clone(),
        "frame": 0,
    }

    def _reset() -> None:
        state["x"] = oracle.system.initial_positions.detach().clone()
        state["v"] = oracle.system.initial_velocity.detach().clone()
        state["frame"] = 0
        if hoi_sample is not None:
            hoi_sample.update_targets(0.0)
            hoi_sample.step_servo_prev(oracle.system.initial_positions.detach())

    if hoi_sample is not None:
        _reset()

    def _make_state() -> PhysicsState:
        f_idx = int(state["frame"])  # type: ignore[arg-type]
        if hoi_sample is not None:
            hoi_sample.update_targets((f_idx + 1) * dt)
        x_c = state["x"]
        v_c = state["v"]
        assert isinstance(x_c, torch.Tensor) and isinstance(v_c, torch.Tensor)
        return oracle.make_physics_state(x_c, v_c)

    def _on_complete(phys: PhysicsState, exploded: bool) -> None:
        f_next = int(state["frame"]) + 1  # type: ignore[arg-type]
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
        state["x"] = x_new
        state["v"] = v_new
        state["frame"] = f_next
        if hoi_sample is not None:
            hoi_sample.step_servo_prev(x_new)

    return TrainingEpisode(
        family=family,
        name=name,
        oracle=oracle,
        make_state=_make_state,
        on_complete=_on_complete,
    )


def _build_proc_cloth_episodes(device: torch.device, *, count: int, horizon: int, seed: int) -> list[TrainingEpisode]:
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


def _build_tet_episodes(device: torch.device, *, count: int, horizon: int, seed: int) -> list[TrainingEpisode]:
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


def _build_coupled_episodes(device: torch.device, *, per_combo: int, horizon: int, seed: int) -> list[TrainingEpisode]:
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


def _build_hoi_episodes(device: torch.device, *, count: int, horizon: int, seed: int) -> list[TrainingEpisode]:
    sampler = HOICurriculumSampler(seed=seed + 404, device=device, enable_rigid_dat=True)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        hs = sampler.sample(i)
        oracle = CoupledSystemOracle(hs.system)
        episodes.append(
            _make_coupled_rollout_episode("hoi_manip", f"proc_hoi_{hs.meta.regime}_{i:04d}", oracle, horizon=horizon, hoi_sample=hs)
        )
    return episodes


def _build_contact_manip_episodes(device: torch.device, *, horizon: int) -> list[TrainingEpisode]:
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
        st: dict[str, object] = {
            "x": prob.initial_positions.detach().clone(),
            "v": torch.zeros_like(prob.initial_positions),
            "b": prob.initial_body(),
            "frame": 0,
        }

        def _reset(s: dict[str, object] = st, p=prob) -> None:
            s["x"] = p.initial_positions.detach().clone()
            s["v"] = torch.zeros_like(p.initial_positions)
            s["b"] = p.initial_body()
            s["frame"] = 0

        def _make_state(s: dict[str, object] = st, o: BenchProblemOracle = oracle, p=prob) -> PhysicsState:
            f_idx = int(s["frame"])  # type: ignore[arg-type]
            x_c = s["x"]
            v_c = s["v"]
            b_c = s["b"]
            assert isinstance(x_c, torch.Tensor) and isinstance(v_c, torch.Tensor)
            ctrl = p.control_at(f_idx)
            ctx = p.prepare_step(x_c, b_c, ctrl)  # type: ignore[arg-type]
            return o.make_physics_state(x_c, v_c, b_c, ctrl, ctx)  # type: ignore[arg-type]

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            s: dict[str, object] = st,
            p=prob,
            mf: int = max_f,
            d: float = dt,
        ) -> None:
            f_next = int(s["frame"]) + 1  # type: ignore[arg-type]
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
            s["x"] = x_new
            s["v"] = v_new
            s["b"] = phys.body_pos
            s["frame"] = f_next

        episodes.append(TrainingEpisode(family=fam, name=sid, oracle=oracle, make_state=_make_state, on_complete=_on_complete))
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
    """Build large-mesh SMPL garment episodes from Original NeDO's official training datasets (0% eval overlap)."""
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

    def _sample_garment_oracle() -> tuple[FoundationSolverOracle, object]:
        seq = dataset.sample(gen, steps=max(horizon + 2, 16), factor=10)
        # Sample materials across Original NeDO train.yaml ranges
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
        oracle = FoundationSolverOracle(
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
        st: dict[str, object] = {
            "seq": seq0,
            "x": seq0.initial_positions.detach().to(device=device, dtype=torch.float32).clone(),  # type: ignore[attr-defined]
            "v": torch.zeros_like(seq0.initial_positions, device=device, dtype=torch.float32),  # type: ignore[attr-defined]
            "frame": 0,
        }
        ep_ref: list[TrainingEpisode] = []

        def _resample(s: dict[str, object] = st, ref: list[TrainingEpisode] = ep_ref) -> None:
            new_o, new_seq = _sample_garment_oracle()
            s["seq"] = new_seq
            s["x"] = new_seq.initial_positions.detach().to(device=device, dtype=torch.float32).clone()  # type: ignore[attr-defined]
            s["v"] = torch.zeros_like(new_seq.initial_positions, device=device, dtype=torch.float32)  # type: ignore[attr-defined]
            s["frame"] = 0
            if ref:
                ref[0].oracle = new_o

        def _make_state(s: dict[str, object] = st, ref: list[TrainingEpisode] = ep_ref) -> PhysicsState:
            f_idx = int(s["frame"])  # type: ignore[arg-type]
            seq_c = s["seq"]
            o_c = ref[0].oracle
            assert isinstance(o_c, FoundationSolverOracle)
            x_c = s["x"]
            v_c = s["v"]
            assert isinstance(x_c, torch.Tensor) and isinstance(v_c, torch.Tensor)
            b_curr = seq_c.body_at(f_idx)  # type: ignore[attr-defined]
            b_next = seq_c.body_at(min(f_idx + 1, seq_c.num_steps))  # type: ignore[attr-defined]
            pins_next = seq_c.pins_at(min(f_idx + 1, seq_c.num_steps))  # type: ignore[attr-defined]
            return o_c.make_physics_state(x_c, v_c, body_curr=b_curr, body_next=b_next, pin_targets=pins_next)

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            s: dict[str, object] = st,
            ref: list[TrainingEpisode] = ep_ref,
            h_max: int = horizon,
        ) -> None:
            seq_c = s["seq"]
            o_c = ref[0].oracle
            assert isinstance(o_c, FoundationSolverOracle)
            f_next = int(s["frame"]) + 1  # type: ignore[arg-type]
            if exploded or f_next >= min(h_max, int(seq_c.num_steps)):  # type: ignore[attr-defined]
                _resample(s, ref)
                return
            x_new = phys.x.detach().float()
            x_old = phys.x_prev.detach().float()
            v_new = (x_new - x_old) / max(float(o_c.model.config.dt), 1e-6)
            v_new[o_c.pinned] = 0.0
            ratio = o_c.model.edge_ratios(x_new)
            bad_frac = float((ratio > 4.0).float().mean().item())
            if bad_frac > 0.05 or float(v_new.abs().max().item()) > 25.0 or not bool(torch.isfinite(x_new).all()):
                _resample(s, ref)
                return
            s["x"] = x_new
            s["v"] = v_new
            s["frame"] = f_next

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
    """Procedural TetModelBuilder episodes (including scrambled/inverted initial states) via FoundationSolverOracle."""
    sampler = TetCurriculumSampler(seed=seed + 909, device=device)
    py_rng = random.Random(seed + 910)
    episodes: list[TrainingEpisode] = []
    for i in range(count):
        s = sampler.sample(i)
        rest = s.rest.to(device=device, dtype=torch.float32)
        tets = s.tets.to(device=device, dtype=torch.long)
        is_scrambled = (i % 2 == 0)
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
        oracle = FoundationSolverOracle(model, None, solver_config=sol_cfg, friction_majorizer=True)
        lo = rest.amin(dim=0)
        hi = rest.amax(dim=0)
        st: dict[str, object] = {"x": rest.clone(), "v": torch.zeros_like(rest), "frame": 0}
        gen_i = torch.Generator(device=device).manual_seed(seed + 1000 + i)

        def _reset(
            state_d: dict[str, object] = st,
            r0: torch.Tensor = rest,
            l0: torch.Tensor = lo,
            h0: torch.Tensor = hi,
            scram: bool = is_scrambled,
            g_loc: torch.Generator = gen_i,
            init_pos: torch.Tensor = s.initial_positions.to(device=device, dtype=torch.float32),
        ) -> None:
            if scram:
                # Perturb vertices strongly around rest (~40-50% inverted tets) without astronomical initial E
                noise = torch.randn(r0.shape, device=device, dtype=torch.float32, generator=g_loc)
                extent = (h0 - l0).clamp_min(0.05)
                state_d["x"] = r0 + 0.35 * extent[None] * noise
            else:
                state_d["x"] = init_pos.clone()
            state_d["v"] = torch.zeros_like(r0)
            state_d["frame"] = 0

        _reset()

        def _make_state(state_d: dict[str, object] = st, o: FoundationSolverOracle = oracle) -> PhysicsState:
            x_c = state_d["x"]
            v_c = state_d["v"]
            assert isinstance(x_c, torch.Tensor) and isinstance(v_c, torch.Tensor)
            return o.make_physics_state(x_c, v_c)

        def _on_complete(
            phys: PhysicsState,
            exploded: bool,
            state_d: dict[str, object] = st,
            o: FoundationSolverOracle = oracle,
            rst=_reset,
            h_max: int = horizon,
        ) -> None:
            f_next = int(state_d["frame"]) + 1  # type: ignore[arg-type]
            if exploded or f_next >= h_max:
                rst()
                return
            x_new = phys.x.detach().float()
            x_old = phys.x_prev.detach().float()
            v_new = (x_new - x_old) / max(float(o.model.config.dt), 1e-6)
            v_new[o.pinned] = 0.0
            if float(v_new.abs().max().item()) > 40.0 or not bool(torch.isfinite(x_new).all()):
                rst()
                return
            state_d["x"] = x_new
            state_d["v"] = v_new
            state_d["frame"] = f_next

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeDO vNext (NPCO v2) unified 8-family learned optimizer")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and metrics")
    parser.add_argument("--steps", type=int, default=800, help="Total optimizer steps")
    parser.add_argument("--episodes-per-step", type=int, default=6, help="Balanced episodes accumulated per step")
    parser.add_argument("--horizon", type=int, default=20, help="Online rollout horizon before episode reset")
    parser.add_argument("--cloth-count", type=int, default=6, help="Procedural cloth episodes")
    parser.add_argument("--tet-count", type=int, default=6, help="Procedural tet episodes")
    parser.add_argument("--coupled-per-combo", type=int, default=2, help="Procedural scenes per coupled combination")
    parser.add_argument("--hoi-count", type=int, default=6, help="Zero-leakage procedural HOI episodes")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Root of Official NeDO datasets (SMPL/hood/ccraft/vto)")
    parser.add_argument("--garment-count", type=int, default=0, help="Large-mesh SMPL garment rollout episodes")
    parser.add_argument("--garment-horizon", type=int, default=60, help="Frames per SMPL garment clip before resampling")
    parser.add_argument("--garment-family-slots", type=int, default=2, help="Distinct family slots for garment sampling weight")
    parser.add_argument("--tet-untangle-count", type=int, default=0, help="FoundationSolverOracle scrambled/hetero tet episodes")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Optional NPCO v2 checkpoint to warm-start from")
    parser.add_argument("--width", type=int, default=64, help="GNN hidden width")
    parser.add_argument("--latent-dim", type=int, default=16, help="GRU latent dimension")
    parser.add_argument("--lr", type=float, default=8e-4, help="Peak AdamW learning rate")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="Final cosine LR")
    parser.add_argument("--k-choices", type=str, default="8,15", help="Comma-separated K budgets sampled per step")
    parser.add_argument("--max-escalations-train", type=int, default=0, help="Tier-1 escalations allowed in training")
    parser.add_argument("--save-interval", type=int, default=100, help="Checkpoint save interval")
    parser.add_argument("--log-interval", type=int, default=20, help="Log print interval")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Training device")
    args = parser.parse_args()

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    k_choices = tuple(int(tok.strip()) for tok in args.k_choices.split(",") if tok.strip())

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
        min_lr=args.min_lr,
        episodes_per_step=args.episodes_per_step,
        k_choices=k_choices,
        max_escalations_train=args.max_escalations_train,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        seed=args.seed,
    )

    episodes: list[TrainingEpisode] = []
    if args.cloth_count > 0:
        episodes.extend(_build_proc_cloth_episodes(dev, count=args.cloth_count, horizon=args.horizon, seed=args.seed))
    if args.tet_count > 0:
        episodes.extend(_build_tet_episodes(dev, count=args.tet_count, horizon=args.horizon, seed=args.seed))
    if args.coupled_per_combo > 0:
        episodes.extend(_build_coupled_episodes(dev, per_combo=args.coupled_per_combo, horizon=args.horizon, seed=args.seed))
    if args.hoi_count > 0:
        episodes.extend(_build_hoi_episodes(dev, count=args.hoi_count, horizon=args.horizon, seed=args.seed))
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
                seed=args.seed,
            )
        )
    if args.tet_untangle_count > 0:
        episodes.extend(
            _build_tet_untangle_episodes(
                dev,
                count=args.tet_untangle_count,
                horizon=args.horizon,
                seed=args.seed,
            )
        )
    pool = EpisodePool(episodes, seed=args.seed)

    if args.init_checkpoint is not None:
        model, loaded_cfg, meta = load_npco_v2_checkpoint(
            args.init_checkpoint, device=dev, use_ema=True, eval_mode=False,
        )
        solver_cfg = NPCOv2Config(
            width=loaded_cfg.width,
            latent_dim=loaded_cfg.latent_dim,
            use_learned_vcycle=loaded_cfg.use_learned_vcycle,
            bptt_window=1,
            use_fused_kernels=(dev.type == "cuda"),
        )
        print(
            f"[npco-v2] warm-started from {args.init_checkpoint} (step={meta.get('step', '?')}, width={solver_cfg.width})",
            flush=True,
        )
    else:
        model = NPCOv2Net(
            use_learned_vcycle=solver_cfg.use_learned_vcycle,
            width=solver_cfg.width,
            latent_dim=solver_cfg.latent_dim,
        ).to(dev)
    print(
        f"[npco-v2] params={count_parameters(model):,} | total_episodes={len(episodes)} "
        f"| families={pool.families} | steps={args.steps} | K={k_choices}",
        flush=True,
    )

    trainer = NPCOv2Trainer(model, solver_cfg, train_cfg, pool)

    def _log(m) -> None:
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


if __name__ == "__main__":
    main()
