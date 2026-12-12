"""Per-physics-family training adapters (Cloth, Procedural Cloth, Tet, Rod, ABD) for multi-physics training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.data.cloth import ClothCurriculumSampler, stitch_energy_grad_hess6
from nedo.data.tet import TetCurriculumSampler
from nedo.energy import Energy
from nedo.energy.cloth_hessian import cloth_block_hessian6
from nedo.energy.tet_hessian import eval_batched_tet_packed
from nedo.eval.rod_benchmarks import _rod_graph
from nedo.nn import (
    MeshGraph,
)
from nedo.nn import (
    OptimizerNetwork as LearnedOptimizer,
)
from nedo.nn import (
    build_graph as build_foundation_graph,
)
from nedo.nn import (
    join_multigrid_graphs as join_graphs,
)
from nedo.physics.rod import RodCurriculumSampler, RodSystem
from nedo.solver.solver import StepResult
from nedo.state import ContactPairs, History
from nedo.train.batch import (
    BatchedEnergy,
    _pack_episode_inputs,
    _TotalEnergyNormalized,
    cache_episode_trajectory,
)
from nedo.train.config import DataConfig, TrainConfig, TrainingConfig
from nedo.train.pool import EpisodePool
from nedo.train.unroll import _unroll_weights

from .abd import ABDCurriculumSampler, ABDEpisodePool
from .abd import PackedBatch as ABDPackedBatch
from .coupled import CoupledFamilyAdapter as CoupledFamilyAdapter
from .optim import net_step_packed as _net_step_packed
from .optim import select_episode_indices as _select_episodes
from .optim import sync_ddp_k_steps as _sync_ddp_k_steps
from .packed_eval import PackedClothNoContactBatch, PackedRodBatch
from .tet import TetEpisodePool


def _safe_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask & torch.isfinite(values)
    zero = torch.zeros_like(values)
    denom = valid.to(values.dtype).sum().clamp_min(1.0)
    return torch.where(valid, values, zero).sum() / denom


def _sanitize_episode_grad(grad: torch.Tensor, ep_ok: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    node_ok = ep_ok[node_ids, None] & torch.isfinite(grad)
    return torch.where(node_ok, grad, torch.zeros_like(grad))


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
        contact_model: str | None = None,
        cloth_dat: bool | None = None,
        dat_ste_mode: str | None = None,
        dat_unproj_weight: float | None = None,
        cloth_contact_stiffness: float | None = None,
        contact_ramp_steps: int = 10000,
        clean_cloth_init: bool = False,
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = unroll_steps
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.contact_model = contact_model if contact_model else ("ipc_cloth" if dat_ipc else "cubic")
        self.cloth_dat = bool(dat_ipc if cloth_dat is None else cloth_dat)
        self.dat_ipc = self.cloth_dat
        self.dat_ste_mode = dat_ste_mode if dat_ste_mode else ("tangent" if self.cloth_dat else "ste")
        if self.dat_ste_mode not in ("tangent", "detach", "ste"):
            raise ValueError(f"Unknown dat_ste_mode: {self.dat_ste_mode!r}")
        if dat_unproj_weight is None:
            self.dat_unproj_weight = 0.1 if (self.cloth_dat and self.dat_ste_mode == "tangent") else 0.0
        else:
            self.dat_unproj_weight = float(dat_unproj_weight)
        self.contact_ramp_steps = contact_ramp_steps
        self.clean_cloth_init = bool(clean_cloth_init)
        self.rng = np.random.default_rng(seed)

        data_cfg = DataConfig(
            smpl_root=str(data_root / "SMPL_python_v.1.1.0"),
            hood_root=str(data_root / "hood_data"),
            ccraft_root=str(data_root / "ccraft_data"),
            vto_root=str(data_root / "vto-dataset" / "dress"),
            motion_root=str(data_root / "vto-dataset" / "motions_dress_shape01_30hz"),
            body_shape_range=[-1.5, 1.5] if self.clean_cloth_init else [-3.0, 3.0],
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

        default_cloth_k = 10000.0 if self.contact_model in ("ipc_cloth", "ipc") else 1000.0
        cloth_k_val = default_cloth_k if cloth_contact_stiffness is None else float(cloth_contact_stiffness)
        physics = PhysicsConfig(
            contact_model=self.contact_model,
            cloth_contact_stiffness=cloth_k_val,
        )
        solver_cfg = SolverConfig(
            iterations=15,
            dat=self.cloth_dat,
            dat_gamma=0.5,
            dat_clamp_log_scale=True,
            cuda_graph=False,
        )
        train_cfg = TrainConfig(
            pool_size=pool_size,
            batch_size=self.batch_size,
            dt_subdivisions=[1, 2, 5, 10] if multi_dt else [10],
            iteration_budgets=list(iteration_budgets),
            unroll_steps=unroll_steps,
            grad_norm_mode=grad_norm_mode,
            grad_asinh_scale=grad_asinh_scale,
            dat_ste_mode="tangent" if self.dat_ste_mode == "tangent" else "ste",
            dat_unproj_weight=self.dat_unproj_weight,
            horizons=[1, 2, 4, 8, 16, 32, 64],
            horizon_caps={32: max(2, pool_size // 4), 64: max(2, pool_size // 4)},
            horizon_unlock_steps=2000,
            contact_scale_start=1.0 if (self.cloth_dat or self.contact_model in ("ipc_cloth", "ipc") or self.contact_ramp_steps <= 0) else 1.0 / 300.0,
            contact_ramp_steps=contact_ramp_steps,
            cloth_contact_prob=1.0,
            clean_cloth_init=self.clean_cloth_init,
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
        selected = _select_episodes(
            self.rng,
            [len(e.state.positions) for e in pool.episodes],
            self.batch_size,
            self.max_verts,
        )
        group = [pool.episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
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
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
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
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
        monotone_total = 0
        clip_frac_sum_t = torch.zeros((), dtype=torch.float32, device=self.device)
        clip_frac_cnt = 0
        dat_refresh_cnt = 0
        total_loss = None
        after = e_start
        proposal = cand
        proposal_grad = grad
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)
        free_cnt_f = (~pinned).sum().clamp_min(1).float()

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
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
            )
            if dat_max_ls is not None:
                next_log_scale = next_log_scale.clamp_max(dat_max_ls)
            updates_free = updates.masked_fill(pin_mask, 0.0) if pin_mask is not None else updates
            if pins is not None:
                pin_base = cand.clone()
                pin_base[pins] = targets
                proposed = pin_base + updates_free
            else:
                proposed = cand + updates_free

            wall_dir = None
            unproj_loss = None
            if has_dat:
                with torch.no_grad():
                    prop_det = proposed.detach()
                    cand_det_k = cand.detach()
                    proj_slices = []
                    refresh_tensors = []
                    dat_rows = []
                    off = 0
                    for row_i, (ep, sz) in enumerate(zip(group, sizes)):
                        p_sl = prop_det[off:off + sz]
                        c_sl = cand_det_k[off:off + sz]
                        off += sz
                        if ep.solver.dat is not None:
                            pr = ep.solver.dat.project(ep.state.collision_snapshot, p_sl, c_sl)
                            proj_slices.append(pr.positions.detach())
                            refresh_tensors.append(pr.needs_refresh[:1])
                            dat_rows.append(row_i)
                        else:
                            proj_slices.append(p_sl)
                    any_refreshed = False
                    if refresh_tensors:
                        for row_i, need_ref in zip(dat_rows, torch.cat(refresh_tensors, dim=0).cpu().tolist()):
                            if need_ref:
                                ep = group[row_i]
                                ep.state.collision_snapshot = ep.solver.detect(proj_slices[row_i])
                                cache_episode_trajectory(ep)
                                dat_refresh_cnt += 1
                                any_refreshed = True
                    proj_det = torch.cat(proj_slices, dim=0)
                    diff = prop_det - proj_det
                    dnorm = diff.norm(dim=-1, keepdim=True)
                    trunc_mask = (dnorm.squeeze(-1) > 1e-7) & (~pinned)
                    clip_frac_sum_t = clip_frac_sum_t + trunc_mask.sum().float() / free_cnt_f
                    clip_frac_cnt += 1
                    if self.dat_ste_mode == "tangent":
                        wall_dir = torch.where(dnorm > 1e-9, diff / dnorm.clamp_min(1e-9), torch.zeros_like(diff))
                    if any_refreshed:
                        energy = BatchedEnergy(group, body_k, cloth_k)
                if self.dat_unproj_weight > 0.0:
                    with torch.no_grad():
                        u_after, u_grad = energy.total_and_gradient(proposed.detach(), inertial, current)
                    unproj_loss = _TotalEnergyNormalized.apply(
                        proposed, u_after, u_grad, node_ids, lengths, tuple(sizes),
                        self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned if pins is not None else None,
                    )
                if self.dat_ste_mode == "detach":
                    proposal = torch.where(trunc_mask[:, None], proj_det, proposed)
                else:
                    proposal = proposed + (proj_det - proposed.detach())
            else:
                proposal = proposed

            with torch.no_grad():
                after, proposal_grad = energy.total_and_gradient(proposal.detach(), inertial, current)
                prop_ok = torch.segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = torch.segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = torch.isfinite(after) & prop_ok & grad_ok
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = after

            e_term = _TotalEnergyNormalized.apply(
                proposal,
                torch.where(step_ok, after, torch.zeros_like(after)),
                _sanitize_episode_grad(proposal_grad, step_ok, node_ids),
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, wall_dir, pinned if pins is not None else None,
            )
            if unproj_loss is None:
                step_loss = e_term
            else:
                step_loss = (1.0 - self.dat_unproj_weight) * e_term + self.dat_unproj_weight * unproj_loss
            w_k = weights[k]
            w_loss = w_k * _safe_masked_mean(step_loss, episode_ok & step_ok)
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(ok_nodes & torch.isfinite(proposal - cand), (proposal - cand).detach(), torch.zeros_like(cand))
            cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            if next_latent is not None:
                latent = torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
            else:
                latent = None

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            ep_ok_list = episode_ok.cpu().tolist()
            any_ep_ok = any(ep_ok_list)

            # Advance episodes in pool
            completed = []
            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                if not ep_ok_list[idx_i]:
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
                completed.append((slot, StepResult(cand[sl].detach(), hist, after[idx_i].detach(), steps=k_steps)))
            if completed:
                pool.accept_many(completed, step)
            pool.prepare_pending()

            pen_parts = [
                (bc.clearance < float(ep.solver.model.config.body_contact_radius)).sum()
                for ep in group
                if (bc := ep.state.body_contact) is not None and getattr(bc, "clearance", None) is not None
            ]
            body_pen_t = torch.stack(pen_parts).sum() if pen_parts else torch.zeros((), dtype=torch.int64, device=self.device)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                clip_frac_sum_t.float(),
                body_pen_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
            )).cpu().tolist()

        stats = {
            "rho_K": float(scalars[0]),
            "monotone_rate": int(scalars[1]) / max(1, monotone_total),
            "resets": pool.resets,
            "valid_frac": float(scalars[4]),
            "loss": float(scalars[5]) if total_loss is not None else 0.0,
            "clip_frac": (float(scalars[2]) / clip_frac_cnt) if clip_frac_cnt > 0 else 0.0,
            "dat_refreshes": float(dat_refresh_cnt),
            "body_pen_verts": float(scalars[3]),
        }
        self._last_stats = stats
        if not any_ep_ok:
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
        vert_range: tuple[int, int] = (150, 1800),
        max_verts_mesh: int = 2000,
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = unroll_steps
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)
        self.iteration_budgets = tuple(iteration_budgets)
        self.sampler = ClothCurriculumSampler(
            seed=seed,
            vert_range=vert_range,
            max_verts=max(max_verts_mesh, vert_range[1]),
        )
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
        budget = self.iteration_budgets[int(self.rng.integers(0, len(self.iteration_budgets)))]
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
        selected = _select_episodes(
            self.rng,
            [len(e.positions) for e in self.episodes],
            self.batch_size,
            self.max_verts,
        )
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
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        packed_cloth = PackedClothNoContactBatch(
            [ep.sample.model for ep in group],
            stitch_edges=[ep.sample.stitch_edges for ep in group],
            stitch_stiffness=[float(ep.sample.stitch_stiffness) for ep in group],
            device=self.device,
        )
        inertial_packed = torch.cat([ep.inertial for ep in group], dim=0).detach()

        def eval_group(x_cat: torch.Tensor, need_h: bool):
            return packed_cloth.eval(
                x_cat, inertial_packed, need_energy=True, need_grad=True, need_hess=need_h,
            )

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(cand, need_hess)
            assert e_start is not None and grad is not None

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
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
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(proposal.detach(), need_hess and (k + 1 < k_steps))
                assert after is not None and proposal_grad is not None
                prop_ok = torch.segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = torch.segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = torch.isfinite(after) & prop_ok & grad_ok & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = torch.where(step_ok, after, e_prev)

            e_term = _TotalEnergyNormalized.apply(
                proposal,
                torch.where(step_ok, after, torch.zeros_like(after)),
                _sanitize_episode_grad(proposal_grad, step_ok, node_ids),
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
            )
            w_loss = weights[k] * _safe_masked_mean(e_term, episode_ok & step_ok)
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(ok_nodes & torch.isfinite(updates_free), updates_free.detach(), torch.zeros_like(cand))
            cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
            else:
                hess6 = None
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None
                else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            cand_det = cand.detach()
            row_ok_list = (
                episode_ok
                & torch.segment_reduce(
                    (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                    "min", lengths=lengths, unsafe=True,
                ).bool()
            ).cpu().tolist()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
                episode_ok.any().float(),
            )).cpu().tolist()

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand_det[sl]
                if not row_ok_list[idx_i]:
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
            "rho_K": float(scalars[0]),
            "monotone_rate": int(scalars[1]) / max(1, monotone_total),
            "resets": self.resets,
            "valid_frac": float(scalars[2]),
            "loss": float(scalars[3]) if total_loss is not None else 0.0,
        }
        if scalars[4] <= 0.5:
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
        loss_mode: str = "global",
        bptt_unroll: bool = False,
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = unroll_steps
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        if loss_mode not in ("global", "precond_h025", "precond_h050"):
            raise ValueError(f"Unknown tet loss_mode: {loss_mode!r}")
        self.loss_mode = loss_mode
        self.bptt_unroll = bool(bptt_unroll)
        self.rng = np.random.default_rng(seed)

        sampler = TetCurriculumSampler(
            seed=seed,
            nu_range=(0.30, max_nu),
            stiffness_ratio_range=(1.0, max_hetero_ratio),
            device=str(device),
        )
        self.pool = TetEpisodePool(
            sampler, network, device, pool_size=pool_size, budgets=iteration_budgets,
            loss_mode=loss_mode,
        )

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        pool = self.pool
        net = self.network
        selected = _select_episodes(
            self.rng,
            [len(e.sample.rest) for e in pool.episodes],
            self.batch_size,
            self.max_verts,
        )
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
        mu_p = torch.cat([e.tet_mu for e in group], dim=0)
        lam_p = torch.cat([e.tet_lam for e in group], dim=0)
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
        preconditioner: torch.Tensor | None = None
        if self.loss_mode in ("precond_h025", "precond_h050"):
            preconditioner = torch.cat([
                val for e in group if (val := e.frozen_preconditioner) is not None
            ]).detach()[:, None]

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
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        with torch.no_grad():
            e_start, grad, hess6 = eval_batched_tet_packed(
                cand, inert, cur, mass_p, dt_v, grav_v, has_g_v, gy_v,
                tets_p, dm_p, vol_p, mu_p, lam_p, lengths, t_lens,
                need_energy=True, need_grad=True, need_hess=need_hess,
            )

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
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
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_batched_tet_packed(
                    proposal.detach(), inert, cur, mass_p, dt_v, grav_v, has_g_v, gy_v,
                    tets_p, dm_p, vol_p, mu_p, lam_p, lengths, t_lens,
                    need_energy=True, need_grad=True, need_hess=need_hess and (k + 1 < k_steps),
                )
                prop_ok = torch.segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = torch.segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = torch.isfinite(after) & prop_ok & grad_ok & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = torch.where(step_ok, after, e_prev)

            sanitized_grad = _sanitize_episode_grad(proposal_grad, step_ok, node_ids)
            if preconditioner is not None:
                sanitized_grad = sanitized_grad * preconditioner
            after_clean = torch.where(step_ok, after, torch.zeros_like(after))
            local_proposal = cand.detach() + updates_free if self.bptt_unroll else proposal
            e_local = _TotalEnergyNormalized.apply(
                local_proposal,
                after_clean,
                sanitized_grad,
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
            )
            e_loss_k = _safe_masked_mean(e_local, episode_ok & step_ok)
            if self.bptt_unroll and k == k_steps - 1:
                e_term = _TotalEnergyNormalized.apply(
                    proposal,
                    after_clean,
                    sanitized_grad,
                    node_ids, lengths, tuple(sizes),
                    self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
                )
                w_loss = 0.5 * weights[k] * e_loss_k + 0.5 * _safe_masked_mean(e_term, episode_ok & step_ok)
            else:
                w_loss = (0.5 if self.bptt_unroll else 1.0) * weights[k] * e_loss_k
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(ok_nodes & torch.isfinite(updates_free), updates_free.detach(), torch.zeros_like(cand))
            if self.bptt_unroll:
                cand = torch.where(ok_nodes & torch.isfinite(proposal.detach()), proposal, cand.detach())
            else:
                cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
            else:
                hess6 = None
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None
                else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            cand_det = cand.detach()
            row_ok_list = (
                episode_ok
                & torch.segment_reduce(
                    (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                    "min", lengths=lengths, unsafe=True,
                ).bool()
            ).cpu().tolist()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
                episode_ok.any().float(),
            )).cpu().tolist()

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand_det[sl]
                if not row_ok_list[idx_i]:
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
            "rho_K": float(scalars[0]),
            "monotone_rate": int(scalars[1]) / max(1, monotone_total),
            "resets": pool.resets,
            "valid_frac": float(scalars[2]),
            "loss": float(scalars[3]) if total_loss is not None else 0.0,
        }
        if scalars[4] <= 0.5:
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
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = unroll_steps
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)
        self.iteration_budgets = tuple(iteration_budgets)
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
        budget = self.iteration_budgets[int(self.rng.integers(0, len(self.iteration_budgets)))]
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
        selected = _select_episodes(
            self.rng,
            [len(e.positions) for e in self.episodes],
            self.batch_size,
            self.max_verts,
        )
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
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        packed_rod = PackedRodBatch([ep.sys for ep in group], device=self.device)
        inertial_packed = torch.cat([ep.inertial for ep in group], dim=0).detach()

        def eval_group(x_cat: torch.Tensor, need_h: bool):
            return packed_rod.eval(
                x_cat, inertial_packed, need_energy=True, need_grad=True, need_hess=need_h,
            )

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(cand, need_hess)
            assert e_start is not None and grad is not None

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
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
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(proposal.detach(), need_hess and (k + 1 < k_steps))
                assert after is not None and proposal_grad is not None
                prop_ok = torch.segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = torch.segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = torch.isfinite(after) & prop_ok & grad_ok & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = torch.where(step_ok, after, e_prev)

            e_term = _TotalEnergyNormalized.apply(
                proposal,
                torch.where(step_ok, after, torch.zeros_like(after)),
                _sanitize_episode_grad(proposal_grad, step_ok, node_ids),
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
            )
            w_loss = weights[k] * _safe_masked_mean(e_term, episode_ok & step_ok)
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(ok_nodes & torch.isfinite(updates_free), updates_free.detach(), torch.zeros_like(cand))
            cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
            else:
                hess6 = None
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None
                else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            cand_det = cand.detach()
            row_ok_list = (
                episode_ok
                & torch.segment_reduce(
                    (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                    "min", lengths=lengths, unsafe=True,
                ).bool()
            ).cpu().tolist()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
                episode_ok.any().float(),
            )).cpu().tolist()

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand_det[sl]
                if not row_ok_list[idx_i]:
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
            "rho_K": float(scalars[0]),
            "monotone_rate": int(scalars[1]) / max(1, monotone_total),
            "resets": self.resets,
            "valid_frac": float(scalars[2]),
            "loss": float(scalars[3]) if total_loss is not None else 0.0,
        }
        if scalars[4] <= 0.5:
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
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ):
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = unroll_steps
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = grad_asinh_scale
        self.rng = np.random.default_rng(seed)

        sampler = ABDCurriculumSampler(seed=seed, device=device)
        self.pool = ABDEpisodePool(
            sampler, network, device, pool_size=pool_size, budgets=iteration_budgets,
        )

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        pool = self.pool
        net = self.network
        selected = _select_episodes(
            self.rng,
            [e.problem.num_nodes for e in pool.episodes],
            self.batch_size,
            self.max_verts,
        )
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
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        with torch.no_grad():
            e_start, grad, hess6 = packed.eval(cand, inert, cur, need_energy=True, need_grad=True, need_hess=need_hess)

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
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
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
            )
            updates_free = updates.masked_fill(pin_mask, 0.0)
            proposal = cand + updates_free

            with torch.no_grad():
                after, proposal_grad, next_hess6 = packed.eval(
                    proposal.detach(), inert, cur,
                    need_energy=True, need_grad=True, need_hess=need_hess and (k + 1 < k_steps),
                )
                prop_ok = torch.segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = torch.segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = torch.isfinite(after) & prop_ok & grad_ok & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = torch.where(step_ok, after, e_prev)

            e_term = _TotalEnergyNormalized.apply(
                proposal,
                torch.where(step_ok, after, torch.zeros_like(after)),
                _sanitize_episode_grad(proposal_grad, step_ok, node_ids),
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
            )
            w_loss = weights[k] * _safe_masked_mean(e_term, episode_ok & step_ok)
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(ok_nodes & torch.isfinite(updates_free), updates_free.detach(), torch.zeros_like(cand))
            cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
            else:
                hess6 = None
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None
                else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            cand_det = cand.detach()
            row_ok_list = (
                episode_ok
                & torch.segment_reduce(
                    (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                    "min", lengths=lengths, unsafe=True,
                ).bool()
            ).cpu().tolist()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
                episode_ok.any().float(),
            )).cpu().tolist()

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand_det[sl]
                if not row_ok_list[idx_i]:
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
            "rho_K": float(scalars[0]),
            "monotone_rate": int(scalars[1]) / max(1, monotone_total),
            "resets": pool.resets,
            "valid_frac": float(scalars[2]),
            "loss": float(scalars[3]) if total_loss is not None else 0.0,
        }
        if scalars[4] <= 0.5:
            return None, stats
        return total_loss, stats
