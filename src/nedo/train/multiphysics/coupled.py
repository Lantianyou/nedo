"""Packed same-graph multi-physics coupled training adapter (Rung 1).

Only unified positions, topology, gradients, inertia, and optional ``hess6``
features reach the optimizer.  Subdomain slices are used exclusively to shape
training gradients; they are never network inputs or inference-time features.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch

from nedo import profile as _prof
from nedo.data.coupled import CoupledCurriculumSampler
from nedo.nn import MeshGraph
from nedo.nn import OptimizerNetwork as LearnedOptimizer
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.nn.network import segment_reduce
from nedo.physics.coupled import CoupledSystem
from nedo.state import History
from nedo.train.batch import _robust_compress_grad
from nedo.train.unroll import _unroll_weights

from .optim import net_step_packed as _net_step_packed
from .optim import select_episode_indices as _select_episodes
from .optim import sync_ddp_k_steps as _sync_ddp_k_steps

CoupledLossMode = Literal["global", "subdomain", "precond_h025", "precond_h050"]
COUPLED_LOSS_MODES = ("global", "subdomain", "precond_h025", "precond_h050")


def _safe_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask & torch.isfinite(values)
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.to(values.dtype).sum().clamp_min(1.0)


def _sanitize_episode_grad(grad: torch.Tensor, ep_ok: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    return torch.where(ep_ok[node_ids, None] & torch.isfinite(grad), grad, torch.zeros_like(grad))


def _normalized_coupled_backward(
    summed_gradient: torch.Tensor,
    node_ids: torch.Tensor,
    lengths: torch.Tensor,
    subdomain_ids: torch.Tensor,
    subdomain_lengths: torch.Tensor,
    sizes: tuple[int, ...],
    subdomain_sizes: tuple[int, ...],
    grad_norm_mode: str,
    grad_asinh_scale: float,
    preconditioner: torch.Tensor | None,
    pinned: torch.Tensor | None,
    mode: str,
) -> torch.Tensor:
    """Frozen-gradient backward transform shared by autograd and gradient tests.

    The returned vector is the derivative of an explicit linear surrogate in the
    candidate positions.  Hessian diagonal preconditioners and normalization
    denominators are detached constants, so no HVP or second derivative is taken.
    """
    grad = summed_gradient if preconditioner is None else summed_gradient * preconditioner
    if pinned is not None:
        grad = grad.masked_fill(pinned[:, None], 0.0)
    by_subdomain = mode == "subdomain"
    norm_ids = subdomain_ids if by_subdomain else node_ids
    norm_lengths = subdomain_lengths if by_subdomain else lengths
    norm_sizes = subdomain_sizes if by_subdomain else sizes
    if grad_norm_mode == "asinh":
        grad = _robust_compress_grad(grad, norm_ids, norm_sizes, grad_asinh_scale, pinned=pinned)
    peak = segment_reduce(grad.abs().amax(-1), "max", lengths=norm_lengths, unsafe=True)
    scaled = grad / torch.where(peak > 0.0, peak, torch.ones_like(peak))[norm_ids, None]
    norm = segment_reduce(scaled.square().sum(-1), "sum", lengths=norm_lengths, unsafe=True).sqrt()
    unit = scaled / torch.where(norm > 0.0, norm, torch.ones_like(norm))[norm_ids, None]
    if pinned is not None:
        unit = unit.masked_fill(pinned[:, None], 0.0)
    return unit


class _CoupledEnergyNormalized(torch.autograd.Function):
    """Energy-valued forward with global, per-subdomain, or H-diag-preconditioned backward."""

    @staticmethod
    def forward(
        ctx,
        candidate,
        total,
        summed_gradient,
        node_ids,
        lengths,
        subdomain_ids,
        subdomain_lengths,
        sizes,
        subdomain_sizes,
        grad_norm_mode,
        grad_asinh_scale,
        preconditioner,
        pinned,
        mode,
    ):
        ctx.save_for_backward(
            summed_gradient, node_ids, lengths, subdomain_ids, subdomain_lengths,
            preconditioner, pinned,
        )
        ctx.sizes = sizes
        ctx.subdomain_sizes = subdomain_sizes
        ctx.grad_norm_mode = grad_norm_mode
        ctx.grad_asinh_scale = grad_asinh_scale
        ctx.mode = mode
        return total

    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_output = grad_outputs[0]
        (
            summed_gradient, node_ids, lengths, subdomain_ids, subdomain_lengths,
            preconditioner, pinned,
        ) = ctx.saved_tensors
        unit = _normalized_coupled_backward(
            summed_gradient, node_ids, lengths, subdomain_ids, subdomain_lengths,
            ctx.sizes, ctx.subdomain_sizes, ctx.grad_norm_mode, ctx.grad_asinh_scale,
            preconditioner, pinned, ctx.mode,
        )
        return (
            grad_output[node_ids, None] * unit,
            None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


@dataclass
class _CoupledEpisode:
    system: CoupledSystem
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    frozen_preconditioner: torch.Tensor | None
    frame: int
    iteration: int
    budget: int
    horizon: int
    ref_x_traj: torch.Tensor | None = None
    ref_v_traj: torch.Tensor | None = None


class CoupledFamilyAdapter:
    """Episode pool and packed unrolled trainer for all five coupling regimes."""

    name = "coupled"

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
        loss_mode: CoupledLossMode = "global",
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        ref_cache_dir: str | Path | None = None,
        disp_weight: float = 0.0,
        bptt_unroll: bool = False,
        stiffness_max: float = 1e5,
        coupling_max: float = 1e6,
        mag_weight: bool = False,
        sync_k_steps: bool = True,
    ) -> None:
        if pool_size < 1 or batch_size < 1 or unroll_steps < 1:
            raise ValueError("pool_size, batch_size, and unroll_steps must be positive")
        if loss_mode not in COUPLED_LOSS_MODES:
            raise ValueError(f"unknown coupled loss mode {loss_mode!r}")
        if grad_norm_mode not in ("l2", "asinh"):
            raise ValueError(f"unknown grad_norm_mode {grad_norm_mode!r}")
        if not 0.0 <= disp_weight <= 1.0:
            raise ValueError("disp_weight must lie in [0, 1]")
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = int(unroll_steps)
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = float(grad_asinh_scale)
        self.loss_mode: CoupledLossMode = loss_mode
        self.disp_weight = float(disp_weight)
        self.bptt_unroll = bool(bptt_unroll)
        self.mag_weight = bool(mag_weight)
        self.rng = np.random.default_rng(seed)
        self.iteration_budgets = tuple(iteration_budgets)
        self.sampler = CoupledCurriculumSampler(
            seed=seed,
            device=device,
            stiffness_span_range=(1e2, float(stiffness_max)),
            coupling_stiffness_range=(1e2, float(coupling_max)),
        )
        self._ref_entries: list[dict] = []
        self._ref_sampler: CoupledCurriculumSampler | None = None
        if ref_cache_dir:
            cache_paths = sorted(Path(ref_cache_dir).glob("scene_*.pt"))
            if not cache_paths:
                raise FileNotFoundError(f"no scene_*.pt files found in {ref_cache_dir}")
            for cp in cache_paths:
                self._ref_entries.append(torch.load(cp, map_location="cpu", weights_only=False))
            first = self._ref_entries[0]
            self._ref_sampler = CoupledCurriculumSampler(
                seed=int(first["seed"]),
                device=device,
                stiffness_span_range=(1e2, float(first.get("stiffness_max", 1e5))),
                mass_ratio_range=(1.0, 1e3),
                coupling_stiffness_range=(1e2, float(first.get("coupling_max", 1e6))),
            )
            self.rng.shuffle(self._ref_entries)
        self._sample_counter = 0
        self.resets = 0
        self.episodes = [self._make_episode(0) for _ in range(pool_size)]

    @torch.no_grad()
    def _make_episode(self, step: int) -> _CoupledEpisode:
        index = self._sample_counter
        self._sample_counter += 1
        ref_x_traj: torch.Tensor | None = None
        ref_v_traj: torch.Tensor | None = None
        if self._ref_entries and self._ref_sampler is not None:
            entry = self._ref_entries[index % len(self._ref_entries)]
            system = self._ref_sampler.sample(int(entry["index"]))
            ref_x_traj = entry["x_traj"].to(self.device, dtype=torch.float32)
            ref_v_traj = entry["v_traj"].to(self.device, dtype=torch.float32)
            start_frame = int(self.rng.integers(0, max(1, len(ref_x_traj) - 1)))
            positions = ref_x_traj[start_frame].clone()
            velocity = ref_v_traj[start_frame].clone()
        else:
            system = self.sampler.sample(index)
            start_frame = 0
            positions = system.initial_positions.clone()
            velocity = system.initial_velocity.clone()
        inertial = positions + system.dt * velocity
        if bool(system.pinned.any()):
            inertial[system.pinned] = positions[system.pinned]
        _, _, h0 = system.eval_all(
            positions, positions, positions, need_energy=False, need_grad=False, need_hess=True,
        )
        assert h0 is not None
        if not bool(torch.isfinite(h0).all()) or not bool((h0[:, :3] > 0.0).all()):
            raise RuntimeError(f"non-finite or non-SPD initial coupled Hessian in {system.name}")
        vertex_stiffness = h0[:, :3].sum(dim=-1).clamp_min(1e-6)
        graph = build_foundation_graph(
            system.adjacency,
            system.num_nodes,
            multigrid=self.network.multigrid,
            coarse_levels=cast(int, self.network.coarse_levels),
            coarsen_mode=str(getattr(self.network, "coarsen_mode", "stiffness_amg")),
            target_coarsen_ratio=cast(float, self.network.target_coarsen_ratio),
            vertex_stiffness=vertex_stiffness,
            amg_ratio_threshold=cast(float, self.network.amg_ratio_threshold),
        )
        alpha = 0.25 if self.loss_mode == "precond_h025" else 0.5
        preconditioner = None
        if self.loss_mode in ("precond_h025", "precond_h050"):
            # Frozen diagonal approximation to (H + eps I)^(-alpha).  The trace
            # comes only from rest hess6 and never introduces a family feature.
            h_diag = h0[:, :3].mean(dim=-1).clamp_min(1e-6)
            preconditioner = (h_diag + 1e-6).pow(-alpha).detach()
        if ref_x_traj is not None:
            horizon = len(ref_x_traj) - 1
        else:
            horizons = (1, 2, 4, 8, 16)
            count = min(1 + step // 2000, len(horizons))
            horizon = horizons[int(self.rng.integers(0, count))]
        budget = self.iteration_budgets[int(self.rng.integers(0, len(self.iteration_budgets)))]
        return _CoupledEpisode(
            system=system,
            graph=graph,
            positions=positions,
            velocity=velocity,
            candidate=inertial.clone(),
            inertial=inertial,
            history=self.network.initial_history(positions[None]),
            frozen_preconditioner=preconditioner,
            frame=start_frame,
            iteration=0,
            budget=budget,
            horizon=horizon,
            ref_x_traj=ref_x_traj,
            ref_v_traj=ref_v_traj,
        )

    def _reset(self, slot: int, step: int) -> None:
        self.episodes[slot] = self._make_episode(step)
        self.resets += 1

    def _sanitize_episodes(self, step: int) -> None:
        """Reset poisoned/exploded episodes before their values can enter a packed network call."""
        for slot, ep in enumerate(self.episodes):
            tensors = (
                ep.positions, ep.velocity, ep.candidate, ep.inertial,
                ep.history.last_gradient, ep.history.last_update, ep.history.log_scale,
            )
            finite = all(bool(torch.isfinite(t).all()) for t in tensors)
            bounded = bool((ep.candidate.abs() <= 50.0).all()) and bool((ep.positions.abs() <= 50.0).all())
            if not finite or not bounded:
                self._reset(slot, step)

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, dict]:
        _cm = _prof.nvtx_range("coupled.forward_loss") if _prof.ENABLED else None
        if _cm is not None:
            _cm.__enter__()
        try:
            return self._forward_loss_impl(step)
        finally:
            if _cm is not None:
                _cm.__exit__(None, None, None)

    def _forward_loss_impl(self, step: int) -> tuple[torch.Tensor | None, dict]:
        self._sanitize_episodes(step)
        net = self.network
        selected = _select_episodes(
            self.rng,
            [ep.system.num_nodes for ep in self.episodes],
            self.batch_size,
            self.max_verts,
        )
        group = [self.episodes[i] for i in selected]
        sizes = [ep.system.num_nodes for ep in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), dtype=torch.int64, device=self.device), lengths,
            output_size=sum(sizes),
        )
        subdomain_sizes = [part.count for ep in group for part in ep.system.slices.values()]
        subdomain_lengths = torch.tensor(subdomain_sizes, dtype=torch.int64, device=self.device)
        subdomain_ids = torch.repeat_interleave(
            torch.arange(len(subdomain_sizes), dtype=torch.int64, device=self.device), subdomain_lengths,
            output_size=sum(sizes),
        )
        sub_ep_ids = torch.tensor(
            [row for row, ep in enumerate(group) for _ in ep.system.slices.values()],
            dtype=torch.int64,
            device=self.device,
        )
        has_ref_targets = (
            self.disp_weight > 0.0
            and all(ep.ref_x_traj is not None and ep.frame + 1 < len(ep.ref_x_traj) for ep in group)
        )
        x_star_packed = (
            torch.cat([ep.ref_x_traj[ep.frame + 1] for ep in group if ep.ref_x_traj is not None]).detach()
            if has_ref_targets
            else None
        )

        candidate = torch.cat([ep.candidate for ep in group]).detach()
        pinned = torch.cat([ep.system.pinned for ep in group])
        pin_mask = pinned[:, None]
        inertia_diag = torch.cat([ep.system.inertia_diag for ep in group]).detach()
        graph = join_graphs([ep.graph for ep in group])
        preconditioner = None
        if self.loss_mode in ("precond_h025", "precond_h050"):
            preconditioner = torch.cat([
                value for ep in group if (value := ep.frozen_preconditioner) is not None
            ]).detach()[:, None]

        last_grad = torch.cat([ep.history.last_gradient[0] for ep in group]).detach()
        last_update = torch.cat([ep.history.last_update[0] for ep in group]).detach()
        log_scale = torch.cat([ep.history.log_scale for ep in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = None
        if has_latent:
            latent = torch.cat([
                value[0] for ep in group if (value := ep.history.latent) is not None
            ]).detach()
        need_hess = getattr(net, "hessian_features", "none") != "none" or getattr(net, "step_anchor", "none") != "none"
        krylov_dim = int(getattr(net, "krylov_dim", 0))
        krylov_pre_res = bool(getattr(net, "krylov_pre_residual", False))
        krylov_res_enc = bool(getattr(net, "krylov_res_encoder", False))
        krylov_bufs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] | None = None
        if krylov_dim > 0:
            krylov_bufs = []
            for ep, size in zip(group, sizes):
                if (
                    ep.iteration > 0
                    and ep.history.krylov_s is not None
                    and ep.history.krylov_y is not None
                    and ep.history.krylov_valid is not None
                    and ep.history.krylov_ptr is not None
                    and int(ep.history.krylov_s.shape[0]) == krylov_dim
                ):
                    krylov_bufs.append((
                        ep.history.krylov_s.detach().clone(),
                        ep.history.krylov_y.detach().clone(),
                        ep.history.krylov_valid.detach().clone(),
                        int(ep.history.krylov_ptr.item()),
                    ))
                else:
                    krylov_bufs.append((
                        torch.zeros((krylov_dim, size, 3), dtype=torch.float64, device=self.device),
                        torch.zeros((krylov_dim, size, 3), dtype=torch.float64, device=self.device),
                        torch.zeros((krylov_dim,), dtype=torch.bool, device=self.device),
                        0,
                    ))
        k_steps = min(self.unroll_steps, min(max(1, ep.budget - ep.iteration) for ep in group))
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        def eval_group(x_packed: torch.Tensor, need_h: bool):
            _eg_cm = _prof.nvtx_range("coupled.eval_group") if _prof.ENABLED else None
            if _eg_cm is not None:
                _eg_cm.__enter__()
            try:
                energies, gradients, hessians = [], [], []
                offset = 0
                for ep, size in zip(group, sizes):
                    x = x_packed[offset:offset + size]
                    offset += size
                    energy, gradient, hess6 = ep.system.eval_all(
                        x, ep.inertial, ep.positions,
                        need_energy=True, need_grad=True, need_hess=need_h,
                    )
                    assert energy is not None and gradient is not None
                    energies.append(energy)
                    gradients.append(gradient)
                    if need_h:
                        assert hess6 is not None
                        hessians.append(hess6)
                return (
                    torch.stack(energies), torch.cat(gradients),
                    torch.cat(hessians) if need_h else None,
                )
            finally:
                if _eg_cm is not None:
                    _eg_cm.__exit__(None, None, None)

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(candidate, need_hess)
            g0_pre = (grad if preconditioner is None else grad * preconditioner).masked_fill(pin_mask, 0.0)
            g0_ep_norm = segment_reduce(g0_pre.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True).sqrt().clamp_min(1e-8)
        equiv_vec = bool(getattr(net, "equivariant_vec", False))
        e_previous = e_start
        monotone_hits = 0
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_update
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(group), dtype=torch.bool, device=self.device)

        for k in range(k_steps):
            true_raw_grad = grad.masked_fill(pin_mask, 0.0)
            # Pre-prepare H-energy-norm Galerkin Krylov subspace so train and eval match 100%.
            ep_krylov_prep: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None
            ] | None = None
            grad_for_net = grad
            krylov_g_rem_packed: torch.Tensor | None = None
            if krylov_bufs is not None:
                _kp_cm = _prof.nvtx_range("coupled.krylov_prep") if _prof.ENABLED else None
                if _kp_cm is not None:
                    _kp_cm.__enter__()
                try:
                    ep_krylov_prep = []
                    g_rem_parts: list[torch.Tensor] = []
                    g_rem_zero_parts: list[torch.Tensor] = []
                    offset = 0
                    for row, (ep, size) in enumerate(zip(group, sizes)):
                        sl = slice(offset, offset + size)
                        offset += size
                        S_m, Y_m, valid_m, ptr_m = krylov_bufs[row]
                        pin_i = pin_mask[sl]
                        g_i = true_raw_grad[sl].detach().double()
                        if hess6 is not None:
                            h6_i = hess6[sl].detach().double()
                            d_i = ((h6_i[:, 0].abs() + h6_i[:, 1].abs() + h6_i[:, 2].abs()) / 3.0).clamp_min(1e-6)
                        else:
                            d_i = torch.ones((size,), dtype=torch.float64, device=self.device)
                        d_sqrt = d_i.sqrt()[:, None]
                        d_inv_sqrt = 1.0 / d_sqrt
                        if k > 0 or ep.iteration > 0:
                            s_prev_i = last_update[sl].detach().double().masked_fill(pin_i, 0.0)
                            y_k_i = g_i - last_grad[sl].detach().double().masked_fill(pin_i, 0.0)
                            sn_d = float((d_sqrt * s_prev_i).square().sum().sqrt().item())
                            yn_d = float((d_inv_sqrt * y_k_i).square().sum().sqrt().item())
                            sy_i = float((s_prev_i * y_k_i).sum().item())
                            if sn_d > 1e-12 and yn_d > 1e-12 and sy_i > 1e-4 * sn_d * yn_d and sy_i > 1e-20:
                                inv_h = sy_i ** -0.5
                                S_m[ptr_m] = s_prev_i * inv_h
                                Y_m[ptr_m] = y_k_i * inv_h
                                valid_m[ptr_m] = True
                                ptr_m = (ptr_m + 1) % krylov_dim
                                krylov_bufs[row] = (S_m, Y_m, valid_m, ptr_m)
                        if bool(valid_m.any()):
                            v_mask = valid_m.to(torch.float64)
                            S_v = S_m.reshape(krylov_dim, -1) * v_mask[:, None]
                            Y_v = Y_m.reshape(krylov_dim, -1) * v_mask[:, None]
                            G_sy = S_v @ Y_v.T
                            H_sub = 0.5 * (G_sy + G_sy.T)
                            g_sy_asym = float(((G_sy - G_sy.T).norm() / G_sy.norm().clamp_min(1e-18)).item())
                            evals, evecs = torch.linalg.eigh(H_sub)
                            ev_max = float(evals.amax().clamp_min(1e-12).item())
                            ev_neg = max(0.0, -float(evals.amin().item()))
                            ev_floor = max(1e-3 * ev_max, ev_neg, 1e-12)
                            inv_ev = torch.where(evals > ev_floor, 1.0 / evals.clamp_min(ev_floor), torch.zeros_like(evals))
                            H_inv = (evecs * inv_ev[None, :]) @ evecs.T
                            g_flat = g_i.reshape(-1)
                            c_newt = H_inv @ (S_v @ g_flat)
                            u_sub = -(c_newt @ S_v).reshape_as(g_i)
                            y_step = (c_newt @ Y_v).reshape_as(g_i).masked_fill(pin_i, 0.0)
                            r0_d = d_inv_sqrt * g_i
                            w_d = d_inv_sqrt * y_step
                            gw_d = float((r0_d * w_d).sum().item())
                            ww_d = float(w_d.square().sum().item())
                            alpha_mr = min(1.0, max(0.0, gw_d / ww_d)) if ww_d > 1e-24 else 1.0
                            u_max = float((u_sub.norm(dim=-1).amax() if equiv_vec else u_sub.abs().amax()).item())
                            scale_cap = 0.04 / u_max if u_max > 0.04 else 1.0
                            scale_mr = min(scale_cap, alpha_mr)
                            if g_sy_asym > 0.65:
                                scale_u = 0.0
                                scale_grem = 0.0
                            elif g_sy_asym <= 0.35 and ev_neg <= 0.05 * ev_max:
                                scale_u = scale_cap
                                scale_grem = scale_mr
                            else:
                                scale_u = scale_mr
                                scale_grem = scale_mr
                            u_sub = u_sub * scale_u
                            g_rem = (g_i - scale_grem * y_step).masked_fill(pin_i, 0.0)
                            g_sq_d = float((d_inv_sqrt * g_i).square().sum().item())
                            g_rem_sq_d = float((d_inv_sqrt * g_rem).square().sum().item())
                            pure_polish = g_rem_sq_d < 0.25 * g_sq_d
                            ep_krylov_prep.append((S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt, pure_polish))
                            g_rem_f = g_rem.to(grad.dtype)
                            g_rem_parts.append(g_rem_f)
                            g_rem_zero_parts.append(g_rem_f)
                        else:
                            ep_krylov_prep.append(None)
                            g_rem_parts.append(grad[sl])
                            g_rem_zero_parts.append(torch.zeros_like(grad[sl]))
                    if krylov_pre_res:
                        grad_for_net = torch.cat(g_rem_parts, dim=0)
                    if krylov_res_enc:
                        krylov_g_rem_packed = torch.cat(g_rem_zero_parts, dim=0)
                finally:
                    if _kp_cm is not None:
                        _kp_cm.__exit__(None, None, None)

            updates, next_log_scale, next_latent, _ = _net_step_packed(
                net, grad_for_net, last_grad, last_update, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
                grad_scale=candidate.new_tensor(weights[k] / max(1, len(group))),
                positions=candidate.detach(),
                krylov_g_rem=krylov_g_rem_packed,
            )
            raw_grad = true_raw_grad
            updates_free = updates.masked_fill(pin_mask, 0.0)
            if ep_krylov_prep is not None:
                _kj_cm = _prof.nvtx_range("coupled.krylov_proj") if _prof.ENABLED else None
                if _kj_cm is not None:
                    _kj_cm.__enter__()
                try:
                    # Differentiable O(m^2 N) Galerkin Neural Krylov projection per coupled episode:
                    # gradients flow through z_orth = z - S H_sub^{-1} (Y^T z), training the network to
                    # generate diverse H-orthogonal global transport basis vectors.
                    proj_parts: list[torch.Tensor] = []
                    offset = 0
                    for row, size in enumerate(sizes):
                        sl = slice(offset, offset + size)
                        offset += size
                        pin_i = pin_mask[sl]
                        z_i = updates_free[sl]
                        prep = ep_krylov_prep[row]
                        if prep is not None:
                            S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt_i, pure_polish = prep
                            z_d = z_i.double().reshape(-1)
                            c_z = H_inv @ (Y_v @ z_d)
                            z_orth = (z_d - (c_z @ S_v)).reshape_as(z_i).to(z_i.dtype)
                            d_sqrt_i = 1.0 / d_inv_sqrt_i
                            zn_d = float((d_sqrt_i * z_i.detach().double()).square().sum().sqrt().item())
                            zon_d = float((d_sqrt_i * z_orth.detach().double()).square().sum().sqrt().item())
                            if zon_d > 1.5 * max(zn_d, 1e-18):
                                z_orth = z_orth * ((1.5 * max(zn_d, 1e-18)) / max(zon_d, 1e-18))
                            zg = float((z_orth.detach().double() * g_rem).sum().item())
                            if zg > 0.0:
                                z_orth = -z_orth
                            zo_max = float((z_orth.detach().norm(dim=-1).amax() if equiv_vec else z_orth.detach().abs().amax()).item())
                            if zo_max > 0.04:
                                z_orth = z_orth * (0.04 / zo_max)
                            if pure_polish:
                                p_i = u_sub.to(z_i.dtype) + 0.0 * z_orth
                            else:
                                p_i = u_sub.to(z_i.dtype) + z_orth
                        else:
                            p_i = z_i
                        p_max = float((p_i.detach().norm(dim=-1).amax() if equiv_vec else p_i.detach().abs().amax()).item())
                        if p_max > 0.08:
                            p_i = p_i * (0.08 / p_max)
                        proj_parts.append(p_i.masked_fill(pin_i, 0.0))
                    updates_free = torch.cat(proj_parts, dim=0)
                finally:
                    if _kj_cm is not None:
                        _kj_cm.__exit__(None, None, None)
            proposal = candidate + updates_free
            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(
                    proposal.detach(), need_hess and k + 1 < k_steps,
                )
                prop_ok = segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = (
                    torch.isfinite(after) & prop_ok & grad_ok
                    & torch.isfinite(next_log_scale).reshape(len(group), -1).all(dim=-1)
                )
                monotone_hits += int((after <= e_previous + 1e-5 * e_previous.abs()).sum().item())
                monotone_total += len(group)
                e_previous = torch.where(step_ok, after, e_previous)

            # Invalid proposals never enter the backward graph, preventing 0 * NaN
            # from contaminating otherwise valid packed episodes.
            valid_nodes = step_ok[node_ids, None] & torch.isfinite(proposal)
            sanitized_grad = _sanitize_episode_grad(proposal_grad, step_ok, node_ids)
            after_clean = torch.where(step_ok, after, torch.zeros_like(after))
            local_proposal = candidate.detach() + updates_free
            local_proposal_safe = torch.where(valid_nodes, local_proposal, candidate.detach())
            e_local = _CoupledEnergyNormalized.apply(
                local_proposal_safe,
                after_clean,
                sanitized_grad,
                node_ids, lengths, subdomain_ids, subdomain_lengths,
                tuple(sizes), tuple(subdomain_sizes),
                self.grad_norm_mode, self.grad_asinh_scale,
                preconditioner, pinned, self.loss_mode,
            )
            if self.mag_weight:
                with torch.no_grad():
                    gk_pre = (sanitized_grad if preconditioner is None else sanitized_grad * preconditioner).masked_fill(pin_mask, 0.0)
                    gk_ep_norm = segment_reduce(gk_pre.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True).sqrt()
                    # Smooth detached magnitude weight: penalizes k=0 blowups & terminal gradient spikes proportionally
                    # while keeping exact frozen-gradient surrogate linearity.
                    ep_mag_w = torch.log1p((gk_ep_norm / g0_ep_norm).clamp(0.0, 1e4)).clamp(0.25, 8.0).to(e_local.dtype)
                e_loss_k = _safe_masked_mean(e_local * ep_mag_w, episode_ok & step_ok)
            else:
                ep_mag_w = None
                e_loss_k = _safe_masked_mean(e_local, episode_ok & step_ok)
            if self.bptt_unroll and k == k_steps - 1:
                # Balanced local + terminal telescoping BPTT: every step k receives local
                # manifold-preserving gradient (keeping H_ortho<=0.01), while the final state x_M
                # passes exactly 1x telescoping multi-step gradient through u_0..u_{M-1} (zero
                # 8x imbalance on u_0 and zero extra Warp evaluations).
                term_proposal = torch.where(valid_nodes, proposal, candidate.detach())
                e_term = _CoupledEnergyNormalized.apply(
                    term_proposal,
                    after_clean,
                    sanitized_grad,
                    node_ids, lengths, subdomain_ids, subdomain_lengths,
                    tuple(sizes), tuple(subdomain_sizes),
                    self.grad_norm_mode, self.grad_asinh_scale,
                    preconditioner, pinned, self.loss_mode,
                )
                e_term_loss = _safe_masked_mean(e_term * ep_mag_w if ep_mag_w is not None else e_term, episode_ok & step_ok)
                step_loss_k = 0.5 * weights[k] * e_loss_k + 0.5 * e_term_loss
            else:
                step_loss_k = (0.5 if self.bptt_unroll else 1.0) * weights[k] * e_loss_k
            if x_star_packed is not None and self.disp_weight > 0.0:
                loss_proposal = torch.where(valid_nodes, proposal, candidate.detach())
                diff = (loss_proposal - x_star_packed).masked_fill(pin_mask, 0.0)
                disp_sub = segment_reduce(
                    diff.square().sum(dim=-1), "sum", lengths=subdomain_lengths, unsafe=True,
                ).add(1e-10).sqrt()
                disp_loss_k = _safe_masked_mean(disp_sub, (episode_ok & step_ok)[sub_ep_ids])
                weighted_loss = (1.0 - self.disp_weight) * step_loss_k + self.disp_weight * weights[k] * disp_loss_k
            else:
                weighted_loss = step_loss_k
            total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(
                ok_nodes & torch.isfinite(updates_free), updates_free.detach(), torch.zeros_like(candidate),
            )
            next_cand = proposal if self.bptt_unroll else proposal.detach()
            candidate = torch.where(ok_nodes & torch.isfinite(proposal), next_cand, candidate.detach())
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                assert hess6 is not None
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
            else:
                hess6 = None
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_update = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            rho_mean = float(rho[episode_ok].mean().item()) if bool(episode_ok.any()) else 0.0
            offset = 0
            for row, (slot, ep, size) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + size)
                offset += size
                c_i = candidate[sl].detach()
                if (
                    not bool(episode_ok[row]) or not bool(torch.isfinite(c_i).all())
                    or float(c_i.abs().max()) > 50.0
                ):
                    self._reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ks_i = ky_i = kv_i = kp_i = None
                if krylov_bufs is not None:
                    S_m, Y_m, valid_m, ptr_m = krylov_bufs[row]
                    ks_i = S_m.detach()
                    ky_i = Y_m.detach()
                    kv_i = valid_m.detach()
                    kp_i = torch.tensor([ptr_m], dtype=torch.long, device=self.device)
                ep.history = History(
                    last_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[row:row + 1].detach(),
                    lat_i,
                    positions=c_i[None].detach(),
                    krylov_s=ks_i,
                    krylov_y=ky_i,
                    krylov_valid=kv_i,
                    krylov_ptr=kp_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    ep.frame += 1
                    ep.iteration = 0
                    if (
                        ep.history.krylov_valid is not None
                        and ep.history.krylov_ptr is not None
                        and ep.history.krylov_s is not None
                        and ep.history.krylov_y is not None
                    ):
                        ep.history.krylov_valid.zero_()
                        ep.history.krylov_ptr.zero_()
                        ep.history.krylov_s.zero_()
                        ep.history.krylov_y.zero_()
                    if ep.frame >= ep.horizon:
                        self._reset(slot, step)
                    elif ep.ref_x_traj is not None and ep.ref_v_traj is not None:
                        ep.positions = ep.ref_x_traj[ep.frame].clone()
                        ep.velocity = ep.ref_v_traj[ep.frame].clone()
                        ep.inertial = ep.positions + ep.system.dt * ep.velocity
                        if bool(ep.system.pinned.any()):
                            ep.inertial[ep.system.pinned] = ep.positions[ep.system.pinned]
                        ep.candidate = ep.inertial.clone()
                    else:
                        ep.velocity = (ep.candidate - ep.positions) / ep.system.dt
                        ep.positions = ep.candidate.clone()
                        ep.inertial = ep.positions + ep.system.dt * ep.velocity
                        if bool(ep.system.pinned.any()):
                            ep.inertial[ep.system.pinned] = ep.positions[ep.system.pinned]
                        ep.candidate = ep.inertial.clone()

        stats = {
            "rho_K": rho_mean,
            "monotone_rate": monotone_hits / max(1, monotone_total),
            "resets": self.resets,
            "valid_frac": float(episode_ok.float().mean().item()),
            "loss": float(total_loss.detach().item()) if total_loss is not None else 0.0,
            "loss_mode": self.loss_mode,
        }
        if not bool(episode_ok.any()):
            return None, stats
        return total_loss, stats


__all__ = ["COUPLED_LOSS_MODES", "CoupledFamilyAdapter", "CoupledLossMode"]
