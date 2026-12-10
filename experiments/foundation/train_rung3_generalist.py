"""Rung 3 & Rung 4 Unified Multi-Physics General Dynamics Foundation Trainer.

Trains a single LearnedOptimizer simultaneously across any subset of the 4
physics families:
  - cloth : Real garments (GarmentDataset + SMPL body contact + cloth self-contact,
            wide materials, multi-dt, optional DAT-in-the-loop + IPC barrier)
  - tet   : Procedural 3D volumetric Stable Neo-Hookean tets (extreme locking nu->0.499,
            10,000:1 heterogeneity, inversion recovery, multi-dt)
  - rod   : Procedural 1D discrete rods/cables/braids/nets (stretch/bend up to 1e6)
  - abd   : Rigid Affine Body Dynamics chains, joints (ball/revolute/distance),
            ground stacking, 1000:1 heterogeneity, and coupled rigid-soft systems

All 4 families share the exact same unified (V, 6) 3x3 block-diagonal Hessian
interface (`hessian_features="diag3x3"`, `coarsen_mode="stiffness_amg"`,
`coarse_skip=True`).

Features:
  - Sequential per-family forward+backward (4x lower peak VRAM, exact per-family grads)
  - Multi-GPU DDP via `torchrun` (coalesced gradient AllReduce, rank-seeded pools)
  - Cross-family parameter gradient cosine conflict matrix C_ab by layer group
    logged to `grad_conflict.jsonl`
  - Optional per-family gradient-norm equalization (`--eq-family-grad`)
  - Structured per-family telemetry in `train.jsonl` (no plotting code)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nedo.config import Material, NetworkConfig, PhysicsConfig, SolverConfig
from nedo.energy import Energy
from nedo.energy.cloth_hessian import cloth_block_hessian6
from nedo.energy.tet_hessian import eval_batched_tet_packed
from experiments.foundation._compat import (
    MeshGraph,
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    build_from_config,
    forward_packed_any as forward_packed,
    join_multigrid_graphs as join_graphs,
    packed_features_for,
)
from nedo.physics.rod import RodCurriculumSampler, RodSystem
from nedo.solver.solver import StepResult
from nedo.state import ContactPairs, History
from nedo.train.batch import (
    BatchedEnergy,
    _compute_gradients,
    _pack_episode_inputs,
    _TotalEnergyNormalized,
)
from nedo.train.unroll import _unroll_weights
from nedo.train.cloth_generators import ClothCurriculumSampler, stitch_energy_grad_hess6
from nedo.train.config import DataConfig, TrainConfig, TrainingConfig
from nedo.train.pool import EpisodePool
from nedo.train.tet_generators_legacy import TetCurriculumSampler
from experiments.foundation.train_rung1_tet import TetEpisodePool
from experiments.foundation.train_rung2_abd import (
    ABDCurriculumSampler,
    ABDEpisodePool,
    PackedBatch as ABDPackedBatch,
)
from experiments.foundation.train_rung2b_rod import _rod_graph


ALL_FAMILIES = ("cloth", "proc_cloth", "tet", "rod", "abd")


# ---------------------------------------------------------------------------
# Learning rate & optimizer helpers
# ---------------------------------------------------------------------------


def _lr_at(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 500) -> float:
    if warmup > 0 and step < warmup:
        return lr_max * (step + 1) / warmup
    t = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t))


def _build_optimizers(network: LearnedOptimizer, lr: float, weight_decay: float = 1e-6):
    muon_params, adam_params = [], []
    for p in network.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opts = []
    if muon_params and hasattr(torch.optim, "Muon"):
        opts.append(torch.optim.Muon(muon_params, lr=lr, weight_decay=weight_decay))
        if adam_params:
            opts.append(torch.optim.AdamW(adam_params, lr=lr, weight_decay=weight_decay))
    else:
        opts.append(torch.optim.AdamW(list(network.parameters()), lr=lr, weight_decay=weight_decay))
    return opts


def _parameter_groups(network: LearnedOptimizer) -> dict[str, list[int]]:
    """Map architectural layer groups to indices in list(network.parameters())."""
    groups: dict[str, list[int]] = {
        "encoder": [],
        "fine_blocks": [],
        "coarse_blocks": [],
        "output_head": [],
    }
    for idx, (name, p) in enumerate(network.named_parameters()):
        if not p.requires_grad:
            continue
        if name.startswith("encoder"):
            groups["encoder"].append(idx)
        elif name.startswith("coarse_"):
            groups["coarse_blocks"].append(idx)
        elif name.startswith("blocks") or name.startswith("post_blocks"):
            groups["fine_blocks"].append(idx)
        else:
            groups["output_head"].append(idx)
    return groups


def _net_step_packed(
    net: LearnedOptimizer,
    grad: torch.Tensor,
    last_grad: torch.Tensor,
    last_upd: torch.Tensor,
    log_scale: torch.Tensor,
    latent: torch.Tensor | None,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    hess6: torch.Tensor | None,
    inertia_diag: torch.Tensor | None,
):
    hist = History(last_grad, last_upd, log_scale, latent)
    need_newton = getattr(net, "step_anchor", "none") in ("newton_scale", "newton_hybrid")
    res = packed_features_for(
        net,
        gradient=grad,
        history=hist,
        pinned=pinned,
        lengths=lengths,
        node_ids=node_ids,
        graph=graph,
        local_features=net.local_features,
        hessian6=hess6,
        inertia_diag=inertia_diag,
        hessian_features=net.hessian_features,
        return_newton=need_newton,
    )
    if need_newton:
        features, raw_grad, p_newton, p_scale = res
    else:
        features, raw_grad = res
        p_newton, p_scale = None, None
    updates, next_log_scale, next_latent = forward_packed(
        net, features, graph, log_scale, lengths, node_ids,
        previous_latent=latent, pinned=pinned, p_newton=p_newton, p_scale=p_scale,
    )
    return updates, next_log_scale, next_latent, raw_grad


# ---------------------------------------------------------------------------
# Family 1: Cloth Adapter (GarmentDataset + BatchedEnergy + cloth_block_hessian6)
# ---------------------------------------------------------------------------


class ClothFamilyAdapter:
    name = "cloth"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
        data_root: Path,
        wide_material: bool = True,
        multi_dt: bool = True,
        dat_ipc: bool = False,
        contact_ramp_steps: int = 10000,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.unroll_steps = unroll_steps
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.dat_ipc = dat_ipc
        self.contact_ramp_steps = contact_ramp_steps
        self.rng = np.random.default_rng(seed)

        data_cfg = DataConfig(
            smpl_root=str(data_root / "SMPL_python_v.1.1.0"),
            hood_root=str(data_root / "hood_data"),
            ccraft_root=str(data_root / "ccraft_data"),
            vto_root=str(data_root / "vto-dataset" / "dress"),
            motion_root=str(data_root / "vto-dataset" / "motions_dress_shape01_30hz"),
        )
        if wide_material:
            mat_ranges = {
                "density": [0.1, 1.5],
                "tri_ke": [5.0, 250.0],
                "tri_ka": [10.0, 500.0],
                "edge_ke": [1e-6, 0.05],
                "friction": [0.1, 1.5],
            }
        else:
            mat_ranges = {
                "density": [0.1, 1.0],
                "tri_ke": [5.0, 25.0],
                "tri_ka": [10.0, 50.0],
                "edge_ke": [1e-6, 0.005],
                "friction": [0.1, 1.5],
            }

        physics = PhysicsConfig(
            contact_model="ipc_cloth" if dat_ipc else "cubic",
            cloth_contact_stiffness=10000.0 if dat_ipc else 1000.0,
        )
        solver_cfg = SolverConfig(
            iterations=15,
            dat=dat_ipc,
            dat_gamma=0.5,
            dat_clamp_log_scale=True,
            cuda_graph=False,
        )
        train_cfg = TrainConfig(
            pool_size=pool_size,
            batch_size=self.batch_size,
            dt_subdivisions=[1, 2, 5, 10] if multi_dt else [10],
            iteration_budgets=[10, 15, 25],
            unroll_steps=unroll_steps,
            grad_norm_mode=grad_norm_mode,
            grad_asinh_scale=grad_asinh_scale,
            dat_ste_mode="tangent" if dat_ipc else "ste",
            dat_unproj_weight=0.1 if dat_ipc else 0.0,
            horizons=[1, 2, 4, 8, 16, 32, 64],
            horizon_caps={32: max(2, pool_size // 4), 64: max(2, pool_size // 4)},
            horizon_unlock_steps=2000,
            contact_scale_start=1.0 if dat_ipc else 1.0 / 300.0,
            contact_ramp_steps=contact_ramp_steps,
            cloth_contact_prob=1.0,
            material_ranges=mat_ranges,
        )
        tcfg = TrainingConfig(
            seed=seed,
            data=data_cfg,
            material=Material(),
            physics=physics,
            solver=solver_cfg,
            train=train_cfg,
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.pool = EpisodePool(tcfg, network, device, gen, step=0)
        self.tcfg = tcfg
        self._last_stats = {"rho_K": 0.0, "monotone_rate": 0.0, "resets": 0}

    def _contact_stiffnesses(self, step: int) -> tuple[float, float]:
        cfg = self.tcfg
        ramp = 1.0 if self.contact_ramp_steps <= 0 else min(1.0, step / self.contact_ramp_steps)
        scale = cfg.train.contact_scale_start + (1.0 - cfg.train.contact_scale_start) * ramp
        body_k = cfg.physics.body_contact_stiffness * scale
        cloth_k = cfg.physics.cloth_contact_stiffness * scale
        return float(body_k), float(cloth_k)

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        pool = self.pool
        selected = self.rng.choice(len(pool.episodes), size=self.batch_size, replace=False).tolist()
        group = [pool.episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, _ = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        body_k, cloth_k = self._contact_stiffnesses(step)
        energy = BatchedEnergy(group, body_k, cloth_k)
        with torch.no_grad():
            e_start, grad = energy.total_and_gradient(candidate, inertial, current)
        keys = [(body_k, cloth_k)] * len(group)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=len(candidate),
        )

        net = self.network
        has_latent = getattr(net, "latent_dim", 0) > 0
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"

        last_grad = torch.cat([s.history.last_gradient[0] for s in states]).detach()
        last_upd = torch.cat([s.history.last_update[0] for s in states]).detach()
        log_scale = torch.cat([s.history.log_scale for s in states]).detach()
        latent = torch.cat([s.history.latent[0] for s in states]).detach() if has_latent else None

        k_steps = min(
            self.unroll_steps,
            min(max(1, e.solver.config.iterations - e.state.iteration) for e in group),
        )
        weights = _unroll_weights(k_steps, "linear")
        pin_mask = pinned[:, None] if pins is not None else None
        has_dat = self.dat_ipc and any(e.solver.dat is not None for e in group)
        dat_max_ls = None
        if has_dat:
            caps = [e.solver.max_log_scale for e in group if e.solver.max_log_scale is not None]
            if caps:
                dat_max_ls = min(caps)

        cand = candidate.detach()
        e_prev = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        proposal = cand
        proposal_grad = grad
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            hess6 = None
            inertia_diag = None
            if need_hess:
                h_list, i_list = [], []
                off_h = 0
                for ep, sz in zip(group, sizes):
                    h_ep, i_ep = cloth_block_hessian6(
                        ep.solver.model,
                        cand[off_h:off_h + sz],
                        body_contact=ep.state.body_contact,
                        cloth_pairs=ep.state.collision_snapshot.contacts if ep.cloth_contact else None,
                        body_stiffness=body_k,
                        cloth_stiffness=cloth_k if ep.cloth_contact else 0.0,
                    )
                    h_list.append(h_ep)
                    i_list.append(i_ep)
                    off_h += sz
                hess6 = torch.cat(h_list, dim=0)
                inertia_diag = torch.cat(i_list, dim=0)
            updates, next_log_scale, next_latent, raw_grad = _net_step_packed(
                net, grad, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
            )
            if dat_max_ls is not None:
                next_log_scale = next_log_scale.clamp_max(dat_max_ls)
            updates_free = updates.masked_fill(pin_mask, 0.0) if pin_mask is not None else updates
            proposed = cand + updates_free

            wall_dir = None
            unproj_loss = None
            if has_dat:
                with torch.no_grad():
                    prop_det = proposed.detach()
                    proj_slices = []
                    off = 0
                    for ep, sz in zip(group, sizes):
                        p_sl = prop_det[off:off + sz]
                        c_sl = cand.detach()[off:off + sz]
                        off += sz
                        if ep.solver.dat is not None:
                            pr = ep.solver.dat.project(ep.state.collision_snapshot, p_sl, c_sl)
                            p_sl = pr.positions.detach()
                            if pr.needs_refresh[0]:
                                ep.state.collision_snapshot = ep.solver.detect(p_sl)
                        proj_slices.append(p_sl)
                    proj_det = torch.cat(proj_slices, dim=0)
                    diff = prop_det - proj_det
                    dnorm = diff.norm(dim=-1, keepdim=True)
                    wall_dir = torch.where(dnorm > 1e-9, diff / dnorm.clamp_min(1e-9), torch.zeros_like(diff))
                    energy = BatchedEnergy(group, body_k, cloth_k)
                # Unprojected anchor + Tangent-STE
                with torch.no_grad():
                    u_after, u_grad = energy.total_and_gradient(proposed.detach(), inertial, current)
                u_terms = _TotalEnergyNormalized.apply(
                    proposed, u_after, u_grad, node_ids, lengths, tuple(sizes),
                    self.grad_norm_mode, self.grad_asinh_scale, None, None,
                )
                unproj_loss = u_terms
                proposal = proposed + (proj_det - proposed.detach())
            else:
                proposal = proposed

            with torch.no_grad():
                after, proposal_grad = energy.total_and_gradient(proposal.detach(), inertial, current)
                step_ok = torch.isfinite(after) & torch.isfinite(proposal.detach()).all(dim=-1).all()
                monotone_hits += int((after <= e_prev + 1e-5 * e_prev.abs()).sum().item())
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal, after, proposal_grad, node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, wall_dir,
            )
            step_loss = e_term if unproj_loss is None else (0.9 * e_term + 0.1 * unproj_loss)
            w_k = weights[k]
            w_loss = w_k * step_loss.mean()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            actual_step = (proposal - cand).detach()
            cand = proposal.detach()
            grad = proposal_grad.detach()
            last_grad = raw_grad.detach()
            last_upd = actual_step
            log_scale = next_log_scale.detach()
            latent = next_latent.detach() if next_latent is not None else None
            episode_ok = episode_ok & torch.isfinite(after) & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            mono_rate = monotone_hits / max(1, monotone_total)

            # Advance episodes in pool
            completed = []
            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                if not bool(episode_ok[idx_i]):
                    pool.reset(slot, step)
                    continue
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                hist = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                )
                ep._cache.pending_grad = (keys[idx_i], proposal_grad[sl].detach())
                completed.append((slot, StepResult(cand[sl].detach(), hist, after[idx_i].detach())))
            if completed:
                pool.accept_many(completed, step, steps=k_steps)
            pool.prepare_pending()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": mono_rate,
            "resets": pool.resets,
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
        }
        self._last_stats = stats
        if not bool(episode_ok.all()):
            return None, stats
        return total_loss, stats


# ---------------------------------------------------------------------------
# Family 1B: Procedural Multi-Layer & Stitched Cloth Adapter (Rung 4)
# ---------------------------------------------------------------------------


@dataclass
class _ProcClothEpisode:
    sample: object
    energy: Energy
    empty_pairs: ContactPairs
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    inertia_diag: torch.Tensor
    frame: int
    iteration: int
    budget: int
    horizon: int


class ProcClothFamilyAdapter:
    """Multi-layer, pleated, cylindrical, and stitched cloth with 4-decade material sweeps."""

    name = "proc_cloth"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.unroll_steps = unroll_steps
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)
        self.sampler = ClothCurriculumSampler(seed=seed, vert_range=(150, 700), max_verts=800)
        self._sample_counter = 0
        self.resets = 0
        self.solver_cfg = SolverConfig(cuda_graph=False)
        self.empty_pairs = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4)))
        self.episodes = [self._make_episode(0) for _ in range(pool_size)]

    @torch.no_grad()
    def _make_episode(self, step: int) -> _ProcClothEpisode:
        idx = self._sample_counter
        self._sample_counter += 1
        s = self.sampler.sample(idx).to(self.device)
        m = s.model
        energy = Energy(m, self.solver_cfg)
        pos = s.x0.clone()
        vel = s.v0.clone()
        inert = pos + float(s.dt) * vel
        if s.pin_targets is not None and bool(s.pins.any()):
            inert[s.pins] = s.pin_targets
        elif bool(s.pins.any()):
            inert[s.pins] = pos[s.pins]

        h0, inertia_diag = cloth_block_hessian6(m, pos)
        if len(s.stitch_edges) > 0 and s.stitch_stiffness > 0.0:
            _, _, hs = stitch_energy_grad_hess6(pos, s.stitch_edges, s.stitch_stiffness)
            h0 = h0 + hs
        v_stiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)

        edge_parts = [m.edges.T]
        if len(s.stitch_edges) > 0:
            edge_parts.append(s.stitch_edges.T)
        undir = torch.cat(edge_parts, dim=1)
        loops = torch.arange(len(pos), device=self.device).expand(2, -1)
        adj = torch.cat((undir, undir.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj, len(pos),
            multigrid=self.network.multigrid,
            coarse_levels=self.network.coarse_levels,
            coarsen_mode=self.network.coarsen_mode,
            target_coarsen_ratio=self.network.target_coarsen_ratio,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=self.network.amg_ratio_threshold,
        )
        hist = self.network.initial_history(pos[None])
        horizons = [1, 2, 4, 8, 16]
        cnt = min(1 + step // 2000, len(horizons))
        horizon = horizons[int(self.rng.integers(0, cnt))]
        budget = (10, 15, 25)[int(self.rng.integers(0, 3))]
        return _ProcClothEpisode(
            sample=s, energy=energy, empty_pairs=self.empty_pairs, graph=graph,
            positions=pos, velocity=vel, candidate=inert.clone(), inertial=inert,
            history=hist, inertia_diag=inertia_diag,
            frame=0, iteration=0, budget=budget, horizon=horizon,
        )

    def _reset(self, slot: int, step: int):
        self.episodes[slot] = self._make_episode(step)
        self.resets += 1

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        net = self.network
        selected = self.rng.choice(len(self.episodes), size=self.batch_size, replace=False).tolist()
        group = [self.episodes[i] for i in selected]
        sizes = [len(e.positions) for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        cand = torch.cat([e.candidate for e in group], dim=0).detach()
        pinned = torch.cat([e.sample.pins for e in group], dim=0)
        pin_mask = pinned[:, None]
        inertia_diag = torch.cat([e.inertia_diag for e in group], dim=0)
        graph = join_graphs([e.graph for e in group])

        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = torch.cat([e.history.latent[0] for e in group]).detach() if has_latent else None
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"

        k_steps = min(self.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")

        def eval_group(x_cat: torch.Tensor, need_h: bool):
            es, gs, hs = [], [], []
            off = 0
            for ep, sz in zip(group, sizes):
                x_i = x_cat[off:off + sz]
                off += sz
                e_i, _ = ep.energy.evaluate(x_i, ep.inertial, ep.positions, None, cloth_pairs=ep.empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0)
                g_i = ep.energy.gradient(x_i, ep.inertial, ep.positions, None, cloth_pairs=ep.empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0)
                h_i = cloth_block_hessian6(ep.sample.model, x_i)[0] if need_h else None
                if len(ep.sample.stitch_edges) > 0 and ep.sample.stitch_stiffness > 0.0:
                    es_i, gs_i, hs_i = stitch_energy_grad_hess6(x_i, ep.sample.stitch_edges, ep.sample.stitch_stiffness)
                    e_i = e_i + es_i
                    g_i = g_i + gs_i
                    if need_h:
                        h_i = h_i + hs_i
                es.append(e_i)
                gs.append(g_i)
                if need_h:
                    hs.append(h_i)
            return torch.stack(es), torch.cat(gs, dim=0), (torch.cat(hs, dim=0) if need_h else None)

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(cand, need_hess)

        e_prev = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            updates, next_log_scale, next_latent, raw_grad = _net_step_packed(
                net, grad, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(proposal.detach(), need_hess and (k + 1 < k_steps))
                monotone_hits += int((after <= e_prev + 1e-5 * e_prev.abs()).sum().item())
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal, after, proposal_grad, node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None,
            )
            w_loss = weights[k] * e_term.mean()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            actual_step = updates_free.detach()
            cand = proposal.detach()
            grad = proposal_grad.detach()
            hess6 = next_hess6
            last_grad = raw_grad.detach()
            last_upd = actual_step
            log_scale = next_log_scale.detach()
            latent = next_latent.detach() if next_latent is not None else None
            episode_ok = episode_ok & torch.isfinite(after) & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            mono_rate = monotone_hits / max(1, monotone_total)

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand[sl].detach()
                if not bool(episode_ok[idx_i]) or not bool(torch.isfinite(c_i).all()) or float(c_i.abs().max()) > 50.0:
                    self._reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ep.history = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    dt = float(ep.sample.dt)
                    ep.velocity = (ep.candidate - ep.positions) / dt
                    ep.positions = ep.candidate.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if ep.frame >= ep.horizon:
                        self._reset(slot, step)
                    else:
                        ep.inertial = ep.positions + dt * ep.velocity
                        if ep.sample.pin_targets is not None and bool(ep.sample.pins.any()):
                            ep.inertial[ep.sample.pins] = ep.sample.pin_targets
                        elif bool(ep.sample.pins.any()):
                            ep.inertial[ep.sample.pins] = ep.positions[ep.sample.pins]
                        ep.candidate = ep.inertial.clone()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": mono_rate,
            "resets": self.resets,
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
        }
        if not bool(episode_ok.all()):
            return None, stats
        return total_loss, stats


# ---------------------------------------------------------------------------
# Family 2: Tet Adapter (TetEpisodePool + eval_batched_tet_packed)
# ---------------------------------------------------------------------------


class TetFamilyAdapter:
    name = "tet"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
        max_hetero_ratio: float = 10000.0,
        max_nu: float = 0.499,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.unroll_steps = unroll_steps
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)

        sampler = TetCurriculumSampler(
            seed=seed,
            nu_range=(0.30, max_nu),
            stiffness_ratio_range=(1.0, max_hetero_ratio),
        )
        self.pool = TetEpisodePool(sampler, network, device, pool_size=pool_size)

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        pool = self.pool
        net = self.network
        selected = self.rng.choice(len(pool.episodes), size=self.batch_size, replace=False).tolist()
        group = [pool.episodes[i] for i in selected]
        sizes = [len(e.sample.rest) for e in group]
        t_sizes = [len(e.sample.tets) for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        t_lens = torch.tensor(t_sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        v_off = 0
        tets_list = []
        for ep, nv in zip(group, sizes):
            tets_list.append(ep.tets_i32 + v_off)
            v_off += nv
        tets_p = torch.cat(tets_list, dim=0)
        dm_p = torch.cat([e.dm_inv for e in group], dim=0)
        vol_p = torch.cat([e.volume for e in group], dim=0)
        mu_p = torch.cat([e.sample.tet_mu for e in group], dim=0)
        lam_p = torch.cat([e.sample.tet_lam for e in group], dim=0)
        mass_p = torch.cat([e.vertex_mass for e in group], dim=0)
        inertia_diag = torch.cat([e.inertia_diag for e in group], dim=0)

        dt_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.dt) for e in group])
        grav_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.gravity) for e in group])
        has_g_v = torch.cat([torch.full((len(e.sample.rest),), 1 if e.sample.has_ground else 0, dtype=torch.int32, device=self.device) for e in group])
        gy_v = torch.cat([e.sample.rest.new_full((len(e.sample.rest),), e.sample.ground_y) for e in group])

        cand = torch.cat([e.candidate for e in group], dim=0).detach()
        inert = torch.cat([e.inertial for e in group], dim=0).detach()
        cur = torch.cat([e.positions for e in group], dim=0).detach()
        pinned = torch.cat([e.sample.pinned for e in group], dim=0)
        pin_mask = pinned[:, None]
        graph = join_graphs([e.graph for e in group])

        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = torch.cat([e.history.latent[0] for e in group]).detach() if has_latent else None
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"

        k_steps = min(
            self.unroll_steps,
            min(max(1, e.budget - e.iteration) for e in group),
        )
        weights = _unroll_weights(k_steps, "linear")

        with torch.no_grad():
            e_start, grad, hess6 = eval_batched_tet_packed(
                cand, inert, cur, mass_p, dt_v, grav_v, has_g_v, gy_v,
                tets_p, dm_p, vol_p, mu_p, lam_p, lengths, t_lens,
                need_energy=True, need_grad=True, need_hess=need_hess,
            )

        e_prev = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            updates, next_log_scale, next_latent, raw_grad = _net_step_packed(
                net, grad, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_batched_tet_packed(
                    proposal.detach(), inert, cur, mass_p, dt_v, grav_v, has_g_v, gy_v,
                    tets_p, dm_p, vol_p, mu_p, lam_p, lengths, t_lens,
                    need_energy=True, need_grad=True, need_hess=need_hess and (k + 1 < k_steps),
                )
                monotone_hits += int((after <= e_prev + 1e-5 * e_prev.abs()).sum().item())
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal, after, proposal_grad, node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None,
            )
            w_loss = weights[k] * e_term.mean()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            actual_step = updates_free.detach()
            cand = proposal.detach()
            grad = proposal_grad.detach()
            hess6 = next_hess6
            last_grad = raw_grad.detach()
            last_upd = actual_step
            log_scale = next_log_scale.detach()
            latent = next_latent.detach() if next_latent is not None else None
            episode_ok = episode_ok & torch.isfinite(after) & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            mono_rate = monotone_hits / max(1, monotone_total)

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand[sl].detach()
                if not bool(episode_ok[idx_i]) or not bool(torch.isfinite(c_i).all()) or float(c_i.abs().max()) > 50.0:
                    pool.reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ep.history = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    dt = float(ep.sample.dt)
                    ep.velocity = (ep.candidate - ep.positions) / dt
                    ep.positions = ep.candidate.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if ep.frame >= ep.horizon:
                        pool.reset(slot, step)
                    else:
                        ep.inertial = ep.positions + dt * ep.velocity
                        if bool(ep.sample.pinned.any()):
                            ep.inertial[ep.sample.pinned] = ep.positions[ep.sample.pinned]
                        ep.candidate = ep.inertial.clone()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": mono_rate,
            "resets": pool.resets,
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
        }
        if not bool(episode_ok.all()):
            return None, stats
        return total_loss, stats


# ---------------------------------------------------------------------------
# Family 3: Rod Adapter (RodCurriculumSampler + Packed RodSystem)
# ---------------------------------------------------------------------------


@dataclass
class _RodEpisode:
    sys: RodSystem
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    pin_targets: torch.Tensor | None
    frame: int
    iteration: int
    budget: int
    horizon: int


class RodFamilyAdapter:
    name = "rod"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.unroll_steps = unroll_steps
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)
        self.sampler = RodCurriculumSampler(seed=seed)
        self.regimes = ("hanging_cable", "catenary_chain", "braid", "net")
        self.resets = 0
        self.episodes = [self._make_episode(0) for _ in range(pool_size)]

    @torch.no_grad()
    def _make_episode(self, step: int) -> _RodEpisode:
        reg = self.regimes[int(self.rng.integers(0, len(self.regimes)))]
        s = self.sampler.sample(self.device, regime=reg)
        sys = RodSystem.from_sample(s)
        pos = s.initial_positions.to(self.device).clone()
        vel = s.initial_velocity.to(self.device).clone()
        inert = pos + sys.dt * vel
        pin_targets = s.pin_targets.to(self.device) if s.pin_targets is not None else None
        if pin_targets is not None and bool(sys.pinned.any()):
            inert[sys.pinned] = pin_targets
        elif bool(sys.pinned.any()):
            inert[sys.pinned] = pos[sys.pinned]
        _, _, h0 = sys.eval_all(pos, inert, pos, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)
        graph = _rod_graph(sys.edges, len(pos), self.network, v_stiff=v_stiff)
        hist = self.network.initial_history(pos[None])
        horizons = [1, 2, 4, 8, 16]
        cnt = min(1 + step // 2000, len(horizons))
        horizon = horizons[int(self.rng.integers(0, cnt))]
        budget = (12, 20, 30)[int(self.rng.integers(0, 3))]
        return _RodEpisode(
            sys=sys, graph=graph, positions=pos, velocity=vel, candidate=inert.clone(),
            inertial=inert, history=hist, pin_targets=pin_targets,
            frame=0, iteration=0, budget=budget, horizon=horizon,
        )

    def _reset(self, slot: int, step: int):
        self.episodes[slot] = self._make_episode(step)
        self.resets += 1

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        net = self.network
        selected = self.rng.choice(len(self.episodes), size=self.batch_size, replace=False).tolist()
        group = [self.episodes[i] for i in selected]
        sizes = [len(e.positions) for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        cand = torch.cat([e.candidate for e in group], dim=0).detach()
        pinned = torch.cat([e.sys.pinned for e in group], dim=0)
        pin_mask = pinned[:, None]
        inertia_diag = torch.cat([e.sys.vertex_mass / (e.sys.dt ** 2) for e in group], dim=0)
        graph = join_graphs([e.graph for e in group])

        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = torch.cat([e.history.latent[0] for e in group]).detach() if has_latent else None
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"

        k_steps = min(self.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")

        def eval_group(x_cat: torch.Tensor, need_h: bool):
            es, gs, hs = [], [], []
            off = 0
            for ep, sz in zip(group, sizes):
                x_i = x_cat[off:off + sz]
                off += sz
                e_i, g_i, h_i = ep.sys.eval_all(
                    x_i, ep.inertial, ep.positions,
                    need_energy=True, need_grad=True, need_hess=need_h,
                )
                es.append(e_i)
                gs.append(g_i)
                if need_h:
                    hs.append(h_i)
            return torch.stack(es), torch.cat(gs, dim=0), (torch.cat(hs, dim=0) if need_h else None)

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(cand, need_hess)

        e_prev = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            updates, next_log_scale, next_latent, raw_grad = _net_step_packed(
                net, grad, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(proposal.detach(), need_hess and (k + 1 < k_steps))
                monotone_hits += int((after <= e_prev + 1e-5 * e_prev.abs()).sum().item())
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal, after, proposal_grad, node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None,
            )
            w_loss = weights[k] * e_term.mean()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            actual_step = updates_free.detach()
            cand = proposal.detach()
            grad = proposal_grad.detach()
            hess6 = next_hess6
            last_grad = raw_grad.detach()
            last_upd = actual_step
            log_scale = next_log_scale.detach()
            latent = next_latent.detach() if next_latent is not None else None
            episode_ok = episode_ok & torch.isfinite(after) & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            mono_rate = monotone_hits / max(1, monotone_total)

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand[sl].detach()
                if not bool(episode_ok[idx_i]) or not bool(torch.isfinite(c_i).all()) or float(c_i.abs().max()) > 50.0:
                    self._reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ep.history = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    dt = float(ep.sys.dt)
                    ep.velocity = (ep.candidate - ep.positions) / dt
                    ep.positions = ep.candidate.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if ep.frame >= ep.horizon:
                        self._reset(slot, step)
                    else:
                        ep.inertial = ep.positions + dt * ep.velocity
                        if ep.pin_targets is not None and bool(ep.sys.pinned.any()):
                            ep.inertial[ep.sys.pinned] = ep.pin_targets
                        elif bool(ep.sys.pinned.any()):
                            ep.inertial[ep.sys.pinned] = ep.positions[ep.sys.pinned]
                        ep.candidate = ep.inertial.clone()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": mono_rate,
            "resets": self.resets,
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
        }
        if not bool(episode_ok.all()):
            return None, stats
        return total_loss, stats


# ---------------------------------------------------------------------------
# Family 4: ABD + Coupled Rigid-Soft Adapter
# ---------------------------------------------------------------------------


class ABDFamilyAdapter:
    name = "abd"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.unroll_steps = unroll_steps
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)

        sampler = ABDCurriculumSampler(seed=seed, device=device)
        self.pool = ABDEpisodePool(sampler, network, device, pool_size=pool_size)

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        pool = self.pool
        net = self.network
        selected = self.rng.choice(len(pool.episodes), size=self.batch_size, replace=False).tolist()
        group = [pool.episodes[i] for i in selected]
        sizes = [e.problem.num_nodes for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        packed = ABDPackedBatch([e.problem for e in group], dtype=torch.float32, device=self.device)
        cand = torch.cat([e.candidate for e in group], dim=0).detach()
        inert = torch.cat([e.inertial for e in group], dim=0).detach()
        cur = torch.cat([e.positions for e in group], dim=0).detach()
        pinned = torch.cat([e.problem.pinned() for e in group], dim=0)
        pin_mask = pinned[:, None]
        inertia_diag = torch.cat([e.inertia_diag for e in group], dim=0)
        graph = join_graphs([e.graph for e in group])

        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = torch.cat([e.history.latent[0] for e in group]).detach() if has_latent else None
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"

        k_steps = min(self.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")

        with torch.no_grad():
            e_start, grad, hess6 = packed.eval(cand, inert, cur, need_energy=True, need_grad=True, need_hess=need_hess)

        e_prev = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            updates, next_log_scale, next_latent, raw_grad = _net_step_packed(
                net, grad, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = packed.eval(
                    proposal.detach(), inert, cur,
                    need_energy=True, need_grad=True, need_hess=need_hess and (k + 1 < k_steps),
                )
                monotone_hits += int((after <= e_prev + 1e-5 * e_prev.abs()).sum().item())
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal, after, proposal_grad, node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None,
            )
            w_loss = weights[k] * e_term.mean()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            actual_step = updates_free.detach()
            cand = proposal.detach()
            grad = proposal_grad.detach()
            hess6 = next_hess6
            last_grad = raw_grad.detach()
            last_upd = actual_step
            log_scale = next_log_scale.detach()
            latent = next_latent.detach() if next_latent is not None else None
            episode_ok = episode_ok & torch.isfinite(after) & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            mono_rate = monotone_hits / max(1, monotone_total)

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand[sl].detach()
                if not bool(episode_ok[idx_i]) or not bool(torch.isfinite(c_i).all()) or float(c_i.abs().max()) > 50.0:
                    pool.reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ep.history = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    dt = float(ep.problem.dt)
                    ep.velocity = (ep.candidate - ep.positions) / dt
                    ep.positions = ep.candidate.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if ep.frame >= ep.horizon:
                        pool.reset(slot, step)
                    else:
                        ep.inertial = ep.positions + dt * ep.velocity
                        pin_i = ep.problem.pinned()
                        if bool(pin_i.any()):
                            ep.inertial[pin_i] = ep.positions[pin_i]
                        ep.candidate = ep.inertial.clone()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": mono_rate,
            "resets": pool.resets,
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
        }
        if not bool(episode_ok.all()):
            return None, stats
        return total_loss, stats


# ---------------------------------------------------------------------------
# Cross-family gradient cosine matrix & DDP sync
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_conflict_record(
    step: int,
    family_grads: dict[str, list[torch.Tensor]],
    groups: dict[str, list[int]],
) -> dict:
    fams = list(family_grads.keys())
    norms = {}
    for f in fams:
        s = sum(float(g.float().square().sum().item()) for g in family_grads[f])
        norms[f] = math.sqrt(max(0.0, s))

    cos_by_group: dict[str, dict[str, float]] = {}
    all_groups = dict(groups)
    all_groups["all"] = sorted({idx for idxs in groups.values() for idx in idxs})

    for gname, idxs in all_groups.items():
        if not idxs:
            continue
        pair_map: dict[str, float] = {}
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                fa, fb = fams[i], fams[j]
                dot = 0.0
                na2 = 0.0
                nb2 = 0.0
                for idx in idxs:
                    ga = family_grads[fa][idx].float()
                    gb = family_grads[fb][idx].float()
                    dot += float((ga * gb).sum().item())
                    na2 += float(ga.square().sum().item())
                    nb2 += float(gb.square().sum().item())
                denom = math.sqrt(na2 * nb2)
                pair_map[f"{fa}_vs_{fb}"] = dot / denom if denom > 1e-18 else 0.0
        cos_by_group[gname] = pair_map

    return {"step": step, "grad_norms": norms, "cosine": cos_by_group}


@torch.no_grad()
def _allreduce_grads(params: list[torch.Tensor], world_size: int):
    if world_size <= 1:
        return
    flat = torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for p in params
    ])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = flat[off:off + n].view_as(p).clone()
        else:
            p.grad.copy_(flat[off:off + n].view_as(p))
        off += n


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def _parse_kv_int(spec: str, defaults: dict[str, int]) -> dict[str, int]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = int(v.strip())
    return out


def _parse_kv_float(spec: str, defaults: dict[str, float]) -> dict[str, float]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = float(v.strip())
    return out


def main():
    p = argparse.ArgumentParser(description="Rung 3 & Rung 4 Unified Multi-Physics Foundation Trainer")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--families", type=str, default="cloth,tet,rod,abd")
    p.add_argument("--batch-spec", type=str, default="cloth=4,tet=4,rod=2,abd=2")
    p.add_argument("--pool-spec", type=str, default="cloth=16,tet=24,rod=16,abd=16")
    p.add_argument("--weight-spec", type=str, default="cloth=1.0,tet=1.0,rod=1.0,abd=1.0")
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--wide-cloth-material", action="store_true", default=True)
    p.add_argument("--no-wide-cloth-material", dest="wide_cloth_material", action="store_false")
    p.add_argument("--multi-dt-cloth", action="store_true", default=True)
    p.add_argument("--dat-ipc", action="store_true", help="Enable Stage 4B DAT-in-the-loop + IPC cloth barrier")
    p.add_argument("--contact-ramp-steps", type=int, default=10000)

    # Architecture knobs (Foundation V2 defaults)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--coarse-depth", type=int, default=4)
    p.add_argument("--coarse-levels", type=int, default=2)
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--hessian-features", type=str, default="diag3x3", choices=["none", "scalar", "diag3x3"])
    p.add_argument("--step-anchor", type=str, default="none", choices=["none", "newton_scale", "newton_hybrid"])
    p.add_argument("--coarsen-mode", type=str, default="stiffness_amg", choices=["fixed", "adaptive_ratio", "stiffness_amg"])
    p.add_argument("--target-coarsen-ratio", type=float, default=10.0)
    p.add_argument("--amg-ratio-threshold", type=float, default=10.0)
    p.add_argument("--offset-min", type=float, default=-9.0)
    p.add_argument("--offset-max", type=float, default=2.0)
    p.add_argument("--coarse-skip", action="store_true")
    p.add_argument("--no-coarse-skip", dest="coarse_skip", action="store_false")
    p.set_defaults(coarse_skip=True)

    # Optimization & logging knobs
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--unroll-steps", type=int, default=4)
    p.add_argument("--grad-norm-mode", type=str, default="l2", choices=["l2", "asinh"])
    p.add_argument("--grad-asinh-scale", type=float, default=1.0)
    p.add_argument("--eq-family-grad", action="store_true", help="Equalize L2 norm of per-family gradients before sum")
    p.add_argument("--lr-max", type=float, default=1e-4)
    p.add_argument("--lr-min", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--init-weights", type=str, default="")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--conflict-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # DDP setup
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + 1000 * rank)
    out_dir = Path(args.out)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in families:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown family {f!r}, expected subset of {ALL_FAMILIES}")

    batch_spec = _parse_kv_int(args.batch_spec, {"cloth": 4, "proc_cloth": 4, "tet": 4, "rod": 2, "abd": 2})
    pool_spec = _parse_kv_int(args.pool_spec, {"cloth": 16, "proc_cloth": 16, "tet": 24, "rod": 16, "abd": 16})
    weight_spec = _parse_kv_float(args.weight_spec, {"cloth": 1.0, "proc_cloth": 1.0, "tet": 1.0, "rod": 1.0, "abd": 1.0})
    w_sum = sum(weight_spec[f] for f in families)
    fam_weights = {f: weight_spec[f] / max(1e-8, w_sum) for f in families}

    net_cfg = NetworkConfig(
        width=args.width,
        depth=args.depth,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=args.coarse_levels,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=args.latent_dim,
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

    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd = ckpt.get("network", ckpt.get("model", ckpt))
        missing, unexpected = network.load_state_dict(sd, strict=False)
        if rank == 0:
            print(f"[init] loaded {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    # Broadcast initial weights across DDP ranks so all ranks start bit-identical
    if world_size > 1:
        for p_tensor in network.parameters():
            dist.broadcast(p_tensor.data, src=0)

    params = [p_t for p_t in network.parameters() if p_t.requires_grad]
    n_params = sum(p_t.numel() for p_t in params)
    layer_groups = _parameter_groups(network)

    data_root = Path(args.data_root) if args.data_root else (Path(__file__).resolve().parents[3] / "datasets")

    adapters = {}
    for f in families:
        f_seed = args.seed + 1000 * rank + 97 * ALL_FAMILIES.index(f)
        if f == "cloth":
            adapters[f] = ClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["cloth"], batch_size=batch_spec["cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=args.grad_norm_mode,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                data_root=data_root, wide_material=args.wide_cloth_material,
                multi_dt=args.multi_dt_cloth, dat_ipc=args.dat_ipc,
                contact_ramp_steps=args.contact_ramp_steps,
            )
        elif f == "proc_cloth":
            adapters[f] = ProcClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["proc_cloth"], batch_size=batch_spec["proc_cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=args.grad_norm_mode,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
            )
        elif f == "tet":
            adapters[f] = TetFamilyAdapter(
                network, device,
                pool_size=pool_spec["tet"], batch_size=batch_spec["tet"],
                unroll_steps=args.unroll_steps, grad_norm_mode=args.grad_norm_mode,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
            )
        elif f == "rod":
            adapters[f] = RodFamilyAdapter(
                network, device,
                pool_size=pool_spec["rod"], batch_size=batch_spec["rod"],
                unroll_steps=args.unroll_steps, grad_norm_mode=args.grad_norm_mode,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
            )
        elif f == "abd":
            adapters[f] = ABDFamilyAdapter(
                network, device,
                pool_size=pool_spec["abd"], batch_size=batch_spec["abd"],
                unroll_steps=args.unroll_steps, grad_norm_mode=args.grad_norm_mode,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
            )

    optimizers = _build_optimizers(network, lr=args.lr_max)

    if rank == 0:
        cfg_meta = {
            "args": vars(args),
            "network_config": net_cfg.__dict__,
            "n_params": n_params,
            "world_size": world_size,
            "families": families,
            "fam_weights": fam_weights,
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n")
        print(
            f"[start] families={families} world_size={world_size} params={n_params:,} "
            f"width={args.width} cd={args.coarse_depth} hess={args.hessian_features} "
            f"amg={args.coarsen_mode} cskip={args.coarse_skip} eqgrad={args.eq_family_grad} dat_ipc={args.dat_ipc}",
            flush=True,
        )

    def _save_ckpt(step_idx: int):
        if rank != 0:
            return
        payload = {
            "step": step_idx,
            "network": network.state_dict(),
            "model": network.state_dict(),
            "config": {"network": net_cfg.__dict__},
            "args": vars(args),
        }
        torch.save(payload, out_dir / f"weights_{step_idx:06d}.pt")
        torch.save(payload, out_dir / "weights_latest.pt")

    t0 = time.perf_counter()
    log_path = out_dir / "train.jsonl"
    conflict_path = out_dir / "grad_conflict.jsonl"
    running = {f: {"rho_K": [], "monotone_rate": [], "loss": [], "resets": 0} for f in families}
    skipped_steps = 0

    for step in range(1, args.steps + 1):
        lr = _lr_at(step - 1, args.steps, args.lr_max, args.lr_min, warmup=args.warmup)
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)

        measure_conflict = (len(families) > 1) and (args.conflict_every > 0) and (step % args.conflict_every == 0)
        need_separate_grads = (len(families) > 1) and (args.eq_family_grad or measure_conflict)

        fam_grads: dict[str, list[torch.Tensor]] = {}
        any_valid = False

        for f in families:
            loss_f, st = adapters[f].forward_loss(step)
            running[f]["rho_K"].append(st["rho_K"])
            running[f]["monotone_rate"].append(st["monotone_rate"])
            running[f]["loss"].append(st["loss"])
            running[f]["resets"] = st["resets"]

            if loss_f is None or not bool(torch.isfinite(loss_f)):
                if need_separate_grads:
                    fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                continue

            if need_separate_grads:
                for pt in params:
                    pt.grad = None
                loss_f.backward()
                g_list = [
                    (pt.grad.detach().clone() if (pt.grad is not None and bool(torch.isfinite(pt.grad).all())) else torch.zeros_like(pt))
                    for pt in params
                ]
                fam_grads[f] = g_list
                any_valid = True
            else:
                (fam_weights[f] * loss_f).backward()
                any_valid = True

        if need_separate_grads and any_valid:
            if measure_conflict and rank == 0:
                rec = _compute_conflict_record(step, fam_grads, layer_groups)
                with open(conflict_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")

            # Recombine per-family gradients into p.grad
            if args.eq_family_grad:
                norms = {}
                for f in families:
                    s = sum(float(g.float().square().sum().item()) for g in fam_grads[f])
                    norms[f] = math.sqrt(max(0.0, s))
                active_norms = [v for v in norms.values() if v > 1e-12]
                mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
                scales = {
                    f: (fam_weights[f] * (mean_norm / norms[f]) if norms[f] > 1e-12 else 0.0)
                    for f in families
                }
            else:
                scales = fam_weights

            for idx_p, pt in enumerate(params):
                acc = torch.zeros_like(pt)
                for f in families:
                    sc = scales[f]
                    if sc > 0.0:
                        acc.add_(fam_grads[f][idx_p], alpha=sc)
                pt.grad = acc

        # Check local finiteness & sync across DDP
        local_ok = any_valid and all(
            (pt.grad is None or bool(torch.isfinite(pt.grad).all())) for pt in params
        )
        if world_size > 1:
            ok_t = torch.tensor(1 if local_ok else 0, dtype=torch.int32, device=device)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            global_ok = int(ok_t.item()) == 1
        else:
            global_ok = local_ok

        if global_ok:
            _allreduce_grads(params, world_size)
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            for opt in optimizers:
                opt.step()
        else:
            skipped_steps += 1
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            if rank == 0:
                rec = {
                    "step": step,
                    "lr": lr,
                    "seconds": elapsed,
                    "world_size": world_size,
                    "skipped": skipped_steps,
                    "families": {},
                }
                parts = []
                for f in families:
                    r = running[f]
                    rho_m = float(np.mean(r["rho_K"])) if r["rho_K"] else 0.0
                    mono_m = float(np.mean(r["monotone_rate"])) if r["monotone_rate"] else 0.0
                    loss_m = float(np.mean(r["loss"])) if r["loss"] else 0.0
                    rec["families"][f] = {
                        "loss": loss_m,
                        "rho_K": rho_m,
                        "monotone_rate": mono_m,
                        "resets": r["resets"],
                    }
                    parts.append(f"{f}:rho={rho_m:.3f},m={mono_m:.2f},rst={r['resets']}")
                    r["rho_K"].clear()
                    r["monotone_rate"].clear()
                    r["loss"].clear()
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:6d}/{args.steps}] lr={lr:.2e} t={elapsed:6.1f}s skip={skipped_steps} | "
                    + " | ".join(parts),
                    flush=True,
                )

        if step % args.save_every == 0 or step == args.steps:
            _save_ckpt(step)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
