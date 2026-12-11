"""Rung 1 Fast Batched Heterogeneous Tet Trainer with 5-layer online diagnostic probes.

Isolates Most Difficult Problem #1:
  - Near-incompressible volumetric locking (nu up to 0.499, dt up to 1/30s)
  - Extreme spatial stiffness/mass heterogeneity (up to 10,000:1)
  - Single-launch GPU batched Warp Stable Neo-Hookean + exact 3x3 block-diagonal Hessian
  - Clean single-variable ablation knobs & structured JSONL logging
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.checkpoint import save_checkpoint
from nedo.config import NetworkConfig
from nedo.data.tet import ProceduralTetSample, TetCurriculumSampler
from nedo.energy.tet_hessian import (
    compute_tet_dm_and_volume,
    eval_batched_tet_packed,
    tet_deformation_det,
)
from nedo.nn import (
    MeshGraph,
    MultigridMeshGraph,
)
from nedo.nn import (
    OptimizerNetwork as LearnedOptimizer,
)
from nedo.nn import (
    build_graph as build_foundation_graph,
)
from nedo.nn import (
    extract_packed_features as packed_features_for,
)
from nedo.nn import (
    forward_packed_step as forward_packed,
)
from nedo.nn import (
    join_multigrid_graphs as join_graphs,
)
from nedo.state import History
from nedo.train.batch import _TotalEnergy, _TotalEnergyNormalized
from nedo.train.unroll import _unroll_weights


def _unique_tet_edges(tets: torch.Tensor) -> torch.Tensor:
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    return pairs.sort(dim=1).values.unique(dim=0)


def _sample_to_device(sample: ProceduralTetSample, device: torch.device) -> ProceduralTetSample:
    """Ensure all tensor fields of a ProceduralTetSample reside on ``device``."""
    if sample.rest.device == device:
        return sample
    return replace(
        sample,
        rest=sample.rest.to(device),
        initial_positions=sample.initial_positions.to(device),
        initial_velocity=sample.initial_velocity.to(device),
        tets=sample.tets.to(device),
        pin_mask=sample.pin_mask.to(device),
        pin_targets=None if sample.pin_targets is None else sample.pin_targets.to(device),
        tet_density=sample.tet_density.to(device),
        tet_mu=sample.tet_mu.to(device),
        tet_lam=sample.tet_lam.to(device),
    )


@dataclass
class TetEpisode:
    sample: ProceduralTetSample
    dm_inv: torch.Tensor
    volume: torch.Tensor
    vertex_mass: torch.Tensor
    inertia_diag: torch.Tensor
    tets_i32: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    frame: int
    iteration: int
    budget: int
    horizon: int
    frozen_preconditioner: torch.Tensor | None = None
    grad_cache: torch.Tensor | None = None
    hess_cache: torch.Tensor | None = None


class TetEpisodePool:
    def __init__(
        self,
        sampler: TetCurriculumSampler,
        network: LearnedOptimizer,
        device: torch.device,
        pool_size: int,
        budgets: tuple[int, ...] = (10, 15, 25),
        horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        horizon_unlock_steps: int = 1500,
        loss_mode: str = "global",
    ):
        self.sampler = sampler
        self.network = network
        self.device = device
        self.pool_size = pool_size
        self.budgets = budgets
        self.horizons = horizons
        self.horizon_unlock_steps = horizon_unlock_steps
        if loss_mode not in ("global", "precond_h025", "precond_h050"):
            raise ValueError(f"Unknown tet loss_mode: {loss_mode!r}")
        self.loss_mode = loss_mode
        self.resets = 0
        self.resets_by_regime: dict[str, int] = {}
        self._rng = np.random.default_rng(int(getattr(sampler, "_seed", 0)) + 17)
        self._sample_counter = 0
        self.episodes: list[TetEpisode] = []
        # Stratified regime quota across pool slots so no regime starves
        regimes = ["locking", "hetero", "drop", "inversion"]
        probs = [0.40, 0.35, 0.15, 0.10]
        self.slot_regimes = []
        for idx in range(pool_size):
            r = regimes[0] if idx < int(pool_size * probs[0]) else (
                regimes[1] if idx < int(pool_size * (probs[0] + probs[1])) else (
                    regimes[2] if idx < int(pool_size * (probs[0] + probs[1] + probs[2])) else regimes[3]
                )
            )
            self.slot_regimes.append(r)
        for idx in range(pool_size):
            self.episodes.append(self._make_episode(step=0, regime=self.slot_regimes[idx]))

    def _active_horizons(self, step: int) -> list[int]:
        if self.horizon_unlock_steps <= 0:
            return list(self.horizons)
        cnt = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return list(self.horizons[:cnt])

    def _draw_sample(self, regime: str) -> ProceduralTetSample:
        idx = self._sample_counter
        self._sample_counter += 1
        sampler = self.sampler
        overrides: dict = {}
        difficulty: float | None = None
        avail_regimes = sampler.regimes
        avail_mats = sampler.materials

        def _pick(candidates: tuple[str, ...], allowed: tuple[str, ...]) -> str:
            valid = [c for c in candidates if c in allowed]
            pool = valid if valid else list(allowed)
            return pool[int(self._rng.integers(0, len(pool)))]

        if regime == "locking":
            overrides["regime"] = _pick(("cantilever_gravity", "compression_or_twist"), avail_regimes)
            if "uniform" in avail_mats:
                overrides["material"] = "uniform"
            nu_lo, nu_hi = sampler.nu_range
            lo = min(max(nu_lo, 0.45), nu_hi)
            overrides["nu"] = float(self._rng.uniform(lo, nu_hi))
            difficulty = 1.0
        elif regime == "hetero":
            overrides["regime"] = _pick(("cantilever_gravity", "compression_or_twist"), avail_regimes)
            hetero_mats = tuple(m for m in avail_mats if m != "uniform")
            if hetero_mats:
                overrides["material"] = hetero_mats[int(self._rng.integers(0, len(hetero_mats)))]
            difficulty = 1.0
        elif regime == "drop":
            overrides["regime"] = _pick(("drop_impact",), avail_regimes)
        elif regime == "inversion":
            overrides["regime"] = _pick(("collapse_recovery",), avail_regimes)
        elif regime in avail_regimes:
            overrides["regime"] = regime

        sample = sampler.sample(idx, difficulty=difficulty, **overrides)
        return _sample_to_device(sample, self.device)

    @torch.no_grad()
    def _make_episode(self, step: int, regime: str) -> TetEpisode:
        sample = self._draw_sample(regime)
        dm_inv, vol = compute_tet_dm_and_volume(sample.rest, sample.tets)
        tet_mu, tet_lam = sample.lame(shift=True)
        tet_mu = tet_mu.contiguous()
        tet_lam = tet_lam.contiguous()
        vmass = torch.zeros(len(sample.rest), device=self.device, dtype=torch.float32)
        tmass = vol * sample.tet_density / 4.0
        for c in range(4):
            vmass.index_add_(0, sample.tets[:, c], tmass)
        inert_diag = vmass / (sample.dt * sample.dt)
        tets_i32 = sample.tets.to(torch.int32).contiguous()

        # Estimate static vertex stiffness for stiffness_amg coarsening (fast 1-pass proxy)
        v_stiff = inert_diag.clone()
        tet_k = vol * (tet_mu + tet_lam) / (vol.clamp_min(1e-12).pow(2.0 / 3.0))
        for c in range(4):
            v_stiff.index_add_(0, sample.tets[:, c], tet_k * 0.25)

        preconditioner: torch.Tensor | None = None
        if self.loss_mode in ("precond_h025", "precond_h050"):
            nv = len(sample.rest)
            nt = len(sample.tets)
            dt_v = sample.rest.new_full((nv,), float(sample.dt))
            grav_v = sample.rest.new_full((nv,), float(sample.gravity))
            has_g_v = torch.full((nv,), 1 if sample.has_ground else 0, dtype=torch.int32, device=self.device)
            gy_v = sample.rest.new_full((nv,), float(sample.ground_y))
            v_lens = torch.tensor([nv], dtype=torch.int64, device=self.device)
            t_lens = torch.tensor([nt], dtype=torch.int64, device=self.device)
            _, _, h0 = eval_batched_tet_packed(
                sample.rest, sample.rest, sample.rest, vmass, dt_v, grav_v, has_g_v, gy_v,
                tets_i32, dm_inv, vol, tet_mu, tet_lam, v_lens, t_lens,
                need_energy=False, need_grad=False, need_hess=True,
            )
            h_diag = h0[:, :3].mean(dim=-1).clamp_min(1e-6)
            alpha = 0.25 if self.loss_mode == "precond_h025" else 0.5
            preconditioner = (h_diag + 1e-6).pow(-alpha).detach()
            v_stiff = h0[:, :3].sum(dim=-1).clamp_min(1e-6)

        edges = _unique_tet_edges(sample.tets)
        loops = torch.arange(len(sample.rest), device=self.device).expand(2, -1)
        adj = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj,
            len(sample.rest),
            multigrid=self.network.multigrid,
            coarse_levels=self.network.coarse_levels,
            coarsen_mode=self.network.coarsen_mode,
            target_coarsen_ratio=self.network.target_coarsen_ratio,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=self.network.amg_ratio_threshold,
        )

        pos = sample.initial_positions.clone()
        vel = sample.initial_velocity.clone()
        inert = pos + sample.dt * vel
        if sample.pin_targets is not None and bool(sample.pinned.any()):
            inert[sample.pinned] = sample.pin_targets
        cand = inert.clone()
        hist = self.network.initial_history(pos[None])

        avail_h = self._active_horizons(step)
        horizon = avail_h[int(self._rng.integers(0, len(avail_h)))]
        budget = self.budgets[int(self._rng.integers(0, len(self.budgets)))]
        return TetEpisode(
            sample=sample,
            dm_inv=dm_inv,
            volume=vol,
            vertex_mass=vmass,
            inertia_diag=inert_diag,
            tets_i32=tets_i32,
            tet_mu=tet_mu,
            tet_lam=tet_lam,
            graph=graph,
            positions=pos,
            velocity=vel,
            candidate=cand,
            inertial=inert,
            history=hist,
            frame=0,
            iteration=0,
            budget=budget,
            horizon=horizon,
            frozen_preconditioner=preconditioner,
        )

    def reset(self, slot: int, step: int):
        reg = self.slot_regimes[slot]
        self.episodes[slot] = self._make_episode(step, reg)
        self.resets += 1
        self.resets_by_regime[reg] = self.resets_by_regime.get(reg, 0) + 1


def _lr_at(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 500) -> float:
    if step < warmup:
        return lr_max * max(step, 1) / max(warmup, 1)
    frac = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
    return lr_min + 0.5 * (1.0 + math.cos(math.pi * frac)) * (lr_max - lr_min)


def _build_optimizers(network: LearnedOptimizer, lr: float, weight_decay: float = 1e-6):
    matrix = []
    other = []
    output_heads = [network.direction_head[-1], network.scale_head[-1]]
    if getattr(network, "latent_head", None) is not None:
        output_heads.append(network.latent_head)
    if getattr(network, "coarse_update_head", None) is not None:
        output_heads.append(network.coarse_update_head)
    out_ids = {id(p) for h in output_heads for p in h.parameters()}
    for p in network.parameters():
        if p.ndim == 2 and id(p) not in out_ids:
            matrix.append(p)
        else:
            other.append(p)
    opt_adam = torch.optim.AdamW(other, lr=lr, weight_decay=weight_decay, fused=True)
    opt_muon = torch.optim.Muon(matrix, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw") if matrix else None
    return opt_adam, opt_muon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--coarse-depth", type=int, default=2)
    parser.add_argument("--coarse-levels", type=int, default=2)
    parser.add_argument("--hessian-features", type=str, default="none", choices=["none", "scalar", "diag3x3"])
    parser.add_argument("--step-anchor", type=str, default="none", choices=["none", "newton_scale", "newton_hybrid"])
    parser.add_argument("--coarsen-mode", type=str, default="fixed", choices=["fixed", "adaptive_ratio", "stiffness_amg"])
    parser.add_argument("--target-coarsen-ratio", type=float, default=10.0)
    parser.add_argument("--amg-ratio-threshold", type=float, default=10.0)
    parser.add_argument("--offset-min", type=float, default=-5.0)
    parser.add_argument("--offset-max", type=float, default=1.0)
    parser.add_argument("--coarse-skip", action="store_true")
    parser.add_argument("--grad-norm-mode", type=str, default="l2", choices=["l2", "asinh"])
    parser.add_argument("--grad-asinh-scale", type=float, default=1.0)
    parser.add_argument("--nu-max", type=float, default=0.499)
    parser.add_argument("--stiff-max", type=float, default=10000.0)
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=10000)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Physical scale initialization: dimensionless when anchored to p_scale, meters otherwise.
    init_scale = 0.25 if args.step_anchor != "none" else 1e-4
    max_ls = 4.0 if args.step_anchor != "none" else 0.0

    net_cfg = NetworkConfig(
        width=args.width,
        depth=1,
        initial_scale=init_scale,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=args.coarse_levels,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=max_ls,
        hessian_features=args.hessian_features,
        step_anchor=args.step_anchor,
        coarsen_mode=args.coarsen_mode,
        target_coarsen_ratio=args.target_coarsen_ratio,
        amg_ratio_threshold=args.amg_ratio_threshold,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        coarse_skip=args.coarse_skip,
    )
    network = build_from_config(net_cfg, device, train=True)
    if args.init_weights is not None:
        ck = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        network.load_state_dict(ck["network"], strict=False)

    opt_adam, opt_muon = _build_optimizers(network, args.lr)
    sampler = TetCurriculumSampler(
        nu_range=(0.30, args.nu_max),
        young_range=(2e4, 5e5),
        stiffness_ratio_range=(1.0, args.stiff_max),
        mass_ratio_range=(1.0, 1000.0),
        dt_choices=(1.0 / 300.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0),
        seed=args.seed,
    )
    pool = TetEpisodePool(sampler, network, device, pool_size=args.pool_size)

    use_hess = args.hessian_features != "none"
    need_hess_step = use_hess

    def _step_impl(
        gradient, last_gradient, last_update, log_scale, latent,
        pinned, lengths, node_ids,
        neighbors, row_ptr, c_neighbors, c_row_ptr, f2c, r_members, r_row_ptr,
        hess6, inert_diag, grad_scale,
    ):
        coarse = MeshGraph(c_neighbors, c_row_ptr)
        graph = MultigridMeshGraph(neighbors, row_ptr, coarse, f2c, r_members, r_row_ptr)
        hist = History(last_gradient, last_update, log_scale, latent)
        feats, raw_g, p_newt, p_sc = packed_features_for(
            network,
            gradient=gradient,
            history=hist,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            hessian6=hess6 if use_hess else None,
            inertia_diag=inert_diag if use_hess else None,
            return_newton=True,
        )
        upd, next_ls, next_lat = forward_packed(
            network, feats, graph, log_scale, lengths, node_ids,
            previous_latent=latent, pinned=pinned, grad_scale=grad_scale,
            p_newton=p_newt, p_scale=p_sc,
        )
        return upd, next_ls, next_lat, raw_g

    compiled_step = torch.compile(_step_impl, mode="default", dynamic=True)

    n_params = sum(p.numel() for p in network.parameters())
    start_meta = {
        "event": "start",
        "params": n_params,
        "network": asdict(net_cfg),
        "args": vars(args),
    }
    print(json.dumps(start_meta), flush=True)
    with (out_dir / "config.json").open("w") as f:
        json.dump(start_meta, f, indent=2)

    t0 = time.monotonic()
    gen = torch.Generator().manual_seed(args.seed + 1000)

    # Running probe accumulators for online 5-layer observability
    acc_rho: list[float] = []
    acc_mono_hits = 0
    acc_mono_tot = 0
    acc_zz: list[float] = []
    acc_soft: list[float] = []
    acc_hard: list[float] = []
    acc_regime_rho: dict[str, list[float]] = {}

    for step in range(1, args.steps + 1):
        lr = _lr_at(step, args.steps, args.lr, args.lr_min)
        for g in opt_adam.param_groups:
            g["lr"] = lr
        if opt_muon is not None:
            for g in opt_muon.param_groups:
                g["lr"] = lr

        selected = torch.randperm(args.pool_size, generator=gen)[:args.batch_size].tolist()
        group = [pool.episodes[i] for i in selected]

        # Pack batch into single flat Warp arrays
        v_sizes = [len(e.sample.rest) for e in group]
        t_sizes = [len(e.sample.tets) for e in group]
        v_lens = torch.tensor(v_sizes, dtype=torch.int64, device=device)
        t_lens = torch.tensor(t_sizes, dtype=torch.int64, device=device)
        node_ids = torch.repeat_interleave(torch.arange(len(group), device=device, dtype=torch.int64), v_lens)

        cand = torch.cat([e.candidate for e in group]).detach()
        inert = torch.cat([e.inertial for e in group]).detach()
        cur = torch.cat([e.positions for e in group]).detach()
        mass = torch.cat([e.vertex_mass for e in group])
        inert_diag = torch.cat([e.inertia_diag for e in group])
        pinned = torch.cat([e.sample.pinned for e in group])
        pin_mask = pinned[:, None]

        dt_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.dt) for e in group])
        grav_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.gravity) for e in group])
        has_g_v = torch.cat([torch.full((len(e.sample.rest),), 1 if e.sample.has_ground else 0, dtype=torch.int32, device=device) for e in group])
        gy_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.ground_y) for e in group])

        tets_list = []
        v_off = 0
        for e, nv in zip(group, v_sizes):
            tets_list.append(e.tets_i32 + v_off)
            v_off += nv
        tets_packed = torch.cat(tets_list, dim=0)
        dm_inv = torch.cat([e.dm_inv for e in group], dim=0)
        vol = torch.cat([e.volume for e in group], dim=0)
        tet_mu = torch.cat([e.tet_mu for e in group], dim=0)
        tet_lam = torch.cat([e.tet_lam for e in group], dim=0)

        graph = join_graphs([e.graph for e in group])
        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        latent = torch.cat([e.history.latent[0] for e in group]).detach()

        log_step = (step == 1 or step % args.log_every == 0 or step == args.steps)

        # Initial energy/grad/hess
        e_prev, grad, hess6 = eval_batched_tet_packed(
            cand, inert, cur, mass, dt_v, grav_v, has_g_v, gy_v,
            tets_packed, dm_inv, vol, tet_mu, tet_lam, v_lens, t_lens,
            need_energy=log_step, need_grad=True, need_hess=(need_hess_step or log_step),
        )
        grad0 = grad.masked_fill(pin_mask, 0.0) if log_step else None
        h6_0 = hess6 if log_step else None

        k_steps = min(args.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")
        weight_tensors = [cand.new_tensor(w) for w in weights]

        for p in network.parameters():
            p.grad = None

        episode_ok = torch.ones(len(group), dtype=torch.bool, device=device)
        total_loss = None
        prev_u_probe = None
        dummy_h = cand.new_empty((0, 6))
        dummy_i = cand.new_empty((0,))

        for k in range(k_steps):
            upd, next_ls, next_lat, raw_g = compiled_step(
                grad, last_grad, last_upd, log_scale, latent,
                pinned, v_lens, node_ids,
                graph.neighbors, graph.row_ptr,
                graph.coarse.neighbors, graph.coarse.row_ptr,
                graph.fine_to_coarse, graph.restrict_members, graph.restrict_row_ptr,
                hess6 if use_hess else dummy_h,
                inert_diag if use_hess else dummy_i,
                weight_tensors[k],
            )
            upd_free = upd.masked_fill(pin_mask, 0.0)
            proposal = cand + upd_free
            after, prop_grad, prop_hess = eval_batched_tet_packed(
                proposal.detach(), inert, cur, mass, dt_v, grav_v, has_g_v, gy_v,
                tets_packed, dm_inv, vol, tet_mu, tet_lam, v_lens, t_lens,
                need_energy=True, need_grad=True, need_hess=(need_hess_step and (k + 1 < k_steps)),
            )

            if args.grad_norm_mode != "l2" or k_steps > 1:
                step_e = _TotalEnergyNormalized.apply(
                    proposal, after, prop_grad, node_ids, v_lens, tuple(v_sizes),
                    args.grad_norm_mode, args.grad_asinh_scale, None, None,
                )
            else:
                step_e = _TotalEnergy.apply(proposal, after, prop_grad, node_ids)

            p_fin = torch.segment_reduce(torch.isfinite(proposal).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            ls_exp = next_ls.detach().exp()
            ls_ok = (torch.isfinite(ls_exp) & (ls_exp >= torch.finfo(ls_exp.dtype).tiny)).all(dim=(1, 2))
            lat_ok = torch.segment_reduce(torch.isfinite(next_lat).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            episode_ok = episode_ok & torch.isfinite(after) & p_fin & ls_ok & lat_ok

            if log_step and e_prev is not None:
                acc_mono_hits += int((after < e_prev).sum())
                acc_mono_tot += len(group)
                e_prev = after.detach()
                if prev_u_probe is not None:
                    u_cur_p = upd_free.detach()
                    un = u_cur_p.norm(dim=-1)
                    pun = prev_u_probe.norm(dim=-1)
                    mz = (~pinned) & (un > 1e-12) & (pun > 1e-12)
                    if bool(mz.any()):
                        cz = ((u_cur_p[mz] * prev_u_probe[mz]).sum(-1) / (un[mz] * pun[mz])).clamp(-1.0, 1.0)
                        acc_zz.append(float(torch.median(cz)))
                prev_u_probe = upd_free.detach()

            w_loss = step_e.sum() * weights[k] if k_steps > 1 else step_e.sum()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            if k + 1 < k_steps:
                cand = proposal.detach()
                last_grad = raw_g.detach()
                last_upd = upd_free.detach()
                log_scale = next_ls
                latent = next_lat
                grad = prop_grad
                hess6 = prop_hess

        ok_flags = episode_ok.cpu().tolist()
        all_ok = all(ok_flags)
        finite_grad = False
        if all_ok and total_loss is not None:
            total_loss.backward()
            grads = [p.grad for p in network.parameters() if p.grad is not None]
            finite_grad = bool(torch.stack(torch._foreach_norm(grads, float("inf"))).isfinite().all()) if grads else True
            if finite_grad:
                torch._foreach_div_(grads, len(group))
                opt_adam.step()
                if opt_muon is not None:
                    opt_muon.step()

        # Online 5-layer convergence probes on log steps
        if log_step and all_ok and grad0 is not None and h6_0 is not None:
            grad_end = prop_grad.masked_fill(pin_mask, 0.0)
            off = 0
            for ep, sz in zip(group, v_sizes):
                sl = slice(off, off + sz)
                off += sz
                fr = ~ep.sample.pinned
                if bool(fr.any()):
                    g0_r = float(grad0[sl][fr].square().mean().sqrt())
                    gk_r = float(grad_end[sl][fr].square().mean().sqrt())
                    if g0_r > 1e-12 and gk_r > 0.0:
                        rho_v = math.log10(g0_r / max(gk_r, 1e-20)) / k_steps
                        acc_rho.append(rho_v)
                        acc_regime_rho.setdefault(ep.sample.regime, []).append(rho_v)
                    ht = (h6_0[sl, 0] + h6_0[sl, 1] + h6_0[sl, 2])[fr] / 3.0
                    g0_v = grad0[sl][fr].norm(dim=-1)
                    gk_v = grad_end[sl][fr].norm(dim=-1)
                    q90 = torch.quantile(ht, 0.90)
                    q50 = torch.quantile(ht, 0.50)
                    hm = ht >= q90
                    sm = ht <= q50
                    if bool(hm.any()) and float(g0_v[hm].mean()) > 1e-12:
                        acc_hard.append(1.0 - float(gk_v[hm].mean() / g0_v[hm].mean()))
                    if bool(sm.any()) and float(g0_v[sm].mean()) > 1e-12:
                        acc_soft.append(1.0 - float(gk_v[sm].mean() / g0_v[sm].mean()))

        # Update episodes or reset bad ones
        if all_ok and finite_grad:
            pos_slices = proposal.detach().split(v_sizes)
            rg_slices = raw_g.detach().split(v_sizes)
            u_slices = upd_free.detach().split(v_sizes)
            lat_slices = next_lat.detach().split(v_sizes)
            ls_det = next_ls.detach()
            for row, slot in enumerate(selected):
                ep = pool.episodes[slot]
                ep.candidate = pos_slices[row]
                ep.history = History(rg_slices[row][None], u_slices[row][None], ls_det[row:row + 1], lat_slices[row][None])
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    # Physics-aware health check: check NaN, extreme stretch, or severe inversion (except inversion regime frame 0)
                    j = tet_deformation_det(ep.candidate, ep.sample.tets, ep.dm_inv)
                    max_disp = float((ep.candidate - ep.sample.rest).abs().max())
                    bad = (not torch.isfinite(j).all()) or (max_disp > 5.0)
                    if ep.sample.regime not in ("inversion", "collapse_recovery") and float((j < -0.5).float().mean()) > 0.15:
                        bad = True
                    if bad or (ep.frame + 1 >= ep.horizon):
                        pool.reset(slot, step)
                    else:
                        ep.velocity = (ep.candidate - ep.positions) / ep.sample.dt
                        ep.positions = ep.candidate.clone()
                        ep.frame += 1
                        ep.iteration = 0
                        ep.inertial = ep.positions + ep.sample.dt * ep.velocity
                        if ep.sample.pin_targets is not None and bool(ep.sample.pinned.any()):
                            ep.inertial[ep.sample.pinned] = ep.sample.pin_targets
                        ep.candidate = ep.inertial.clone()
        else:
            for slot, ok in zip(selected, ok_flags):
                if (not ok) or (not finite_grad):
                    pool.reset(slot, step)

        if log_step:
            rec = {
                "step": step,
                "loss": float(after.mean()) if all_ok else None,
                "accepted": len(group) if (all_ok and finite_grad) else 0,
                "lr": lr,
                "resets": pool.resets,
                "rho_K": sum(acc_rho) / len(acc_rho) if acc_rho else None,
                "monotone_rate": acc_mono_hits / max(1, acc_mono_tot) if acc_mono_tot else None,
                "zigzag_cos_p50": sum(acc_zz) / len(acc_zz) if acc_zz else None,
                "soft_drop": sum(acc_soft) / len(acc_soft) if acc_soft else None,
                "hard_drop": sum(acc_hard) / len(acc_hard) if acc_hard else None,
                "rho_by_regime": {k: sum(v) / len(v) for k, v in acc_regime_rho.items() if v},
                "seconds": time.monotonic() - t0,
            }
            line = json.dumps(rec)
            print(line, flush=True)
            with (out_dir / "train.jsonl").open("a") as f:
                f.write(line + "\n")
            acc_rho.clear()
            acc_mono_hits = 0
            acc_mono_tot = 0
            acc_zz.clear()
            acc_soft.clear()
            acc_hard.clear()
            acc_regime_rho.clear()

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "network": {k: v.detach().cpu() for k, v in network.state_dict().items()},
                "config": {"network": asdict(net_cfg)},
            }
            save_checkpoint(out_dir / f"weights_{step:06d}.pt", payload)
            save_checkpoint(out_dir / "weights_latest.pt", payload)


if __name__ == "__main__":
    main()
