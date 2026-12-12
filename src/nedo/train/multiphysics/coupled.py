"""Packed same-graph multi-physics coupled training adapter (Rung 1).

Only unified positions, topology, gradients, inertia, and optional ``hess6``
features reach the optimizer.  Subdomain slices are used exclusively to shape
training gradients; they are never network inputs or inference-time features.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch

from nedo import profile as _prof
from nedo.data.coupled import CoupledCurriculumSampler
from nedo.data.coupled_manifold import BUILDER_ID as MANIFOLD_BUILDER_ID
from nedo.data.coupled_manifold import build_manifold_system
from nedo.nn import MeshGraph
from nedo.nn import OptimizerNetwork as LearnedOptimizer
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.nn.network import segment_reduce
from nedo.nn.sa_amg import ResidualActivity, SAAMGStateCache, sa_amg_cotrain_step
from nedo.physics.coupled import CoupledSystem
from nedo.state import History
from nedo.train.batch import _robust_compress_grad
from nedo.train.unroll import _unroll_weights

from .optim import net_step_packed as _net_step_packed
from .optim import select_episode_indices as _select_episodes
from .optim import sync_ddp_k_steps as _sync_ddp_k_steps
from .packed_eval import PackedCoupledBatch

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
    sa_cache: SAAMGStateCache = field(default_factory=lambda: SAAMGStateCache(max_entries=2))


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
        sa_amg_cotrain: bool = False,
        sa_amg_nn_residual: float = 0.0,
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
        self.sa_amg_cotrain = bool(sa_amg_cotrain)
        self.sa_amg_nn_residual = float(sa_amg_nn_residual)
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
            legacy_entries = [e for e in self._ref_entries if e.get("builder") != MANIFOLD_BUILDER_ID]
            if legacy_entries:
                first = legacy_entries[0]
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
        if self._ref_entries:
            entry = self._ref_entries[index % len(self._ref_entries)]
            if entry.get("builder") == MANIFOLD_BUILDER_ID:
                system = build_manifold_system(entry["spec"], device=self.device)
            else:
                assert self._ref_sampler is not None
                system = self._ref_sampler.sample(int(entry["index"]))
            ref_x_traj = entry["x_traj"].to(self.device, dtype=torch.float32)
            ref_v_traj = entry["v_traj"].to(self.device, dtype=torch.float32)
            if int(ref_x_traj.shape[1]) != system.num_nodes:
                raise RuntimeError(
                    f"ref cache vertex mismatch for {system.name}: "
                    f"traj has {int(ref_x_traj.shape[1])}, system has {system.num_nodes}"
                )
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
        if not self.episodes:
            return
        all_tensors = [
            t
            for ep in self.episodes
            for t in (
                ep.positions,
                ep.velocity,
                ep.candidate,
                ep.inertial,
                ep.history.last_gradient,
                ep.history.last_update,
                ep.history.log_scale,
            )
        ]
        norms = torch.stack(torch._foreach_norm(all_tensors, float("inf"))).reshape(len(self.episodes), 7)
        ep_ok = torch.isfinite(norms).all(dim=1) & (norms[:, 0] <= 50.0) & (norms[:, 2] <= 50.0)
        if not bool(ep_ok.all()):
            for slot in (~ep_ok).nonzero(as_tuple=False).flatten().tolist():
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
        inertial_packed = torch.cat([ep.inertial for ep in group]).detach()
        current_packed = torch.cat([ep.positions for ep in group]).detach()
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
        need_hess = (
            getattr(net, "hessian_features", "none") != "none"
            or getattr(net, "step_anchor", "none") != "none"
            or self.sa_amg_cotrain
        )
        krylov_dim = int(getattr(net, "krylov_dim", 0))
        krylov_pre_res = bool(getattr(net, "krylov_pre_residual", False))
        krylov_res_enc = bool(getattr(net, "krylov_res_encoder", False))
        num_eps = len(group)
        max_size = max(sizes)
        krylov_enabled = krylov_dim > 0
        S_pad: torch.Tensor | None = None
        Y_pad: torch.Tensor | None = None
        valid_pad: torch.Tensor | None = None
        ptr_pad: torch.Tensor | None = None
        pad_flat_idx: torch.Tensor | None = None
        ep_has_hist: torch.Tensor | None = None
        batch_arange: torch.Tensor | None = None
        krylov_slots: torch.Tensor | None = None
        if krylov_enabled:
            S_pad = torch.zeros((num_eps, krylov_dim, max_size, 3), dtype=torch.float64, device=self.device)
            Y_pad = torch.zeros((num_eps, krylov_dim, max_size, 3), dtype=torch.float64, device=self.device)
            valid_pad = torch.zeros((num_eps, krylov_dim), dtype=torch.bool, device=self.device)
            ptr_pad = torch.zeros((num_eps,), dtype=torch.long, device=self.device)
            ep_has_hist = torch.tensor([ep.iteration > 0 for ep in group], dtype=torch.bool, device=self.device)
            batch_arange = torch.arange(num_eps, dtype=torch.long, device=self.device)
            krylov_slots = torch.arange(krylov_dim, dtype=torch.long, device=self.device)
            idx_parts: list[torch.Tensor] = []
            for row, (ep, size) in enumerate(zip(group, sizes)):
                idx_parts.append(torch.arange(size, dtype=torch.long, device=self.device) + row * max_size)
                if (
                    ep.iteration > 0
                    and ep.history.krylov_s is not None
                    and ep.history.krylov_y is not None
                    and ep.history.krylov_valid is not None
                    and ep.history.krylov_ptr is not None
                    and int(ep.history.krylov_s.shape[0]) == krylov_dim
                ):
                    S_pad[row, :, :size] = ep.history.krylov_s.detach()
                    Y_pad[row, :, :size] = ep.history.krylov_y.detach()
                    valid_pad[row] = ep.history.krylov_valid.detach()
                    ptr_pad[row] = ep.history.krylov_ptr.detach().reshape(())
            pad_flat_idx = torch.cat(idx_parts, dim=0)

        k_steps = min(self.unroll_steps, min(max(1, ep.budget - ep.iteration) for ep in group))
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")

        packed_physics = PackedCoupledBatch([ep.system for ep in group], device=self.device)

        def eval_group(x_packed: torch.Tensor, need_h: bool):
            with _prof.nvtx_range("coupled.eval_group"):
                return packed_physics.eval(
                    x_packed, inertial_packed, current_packed,
                    need_energy=True, need_grad=True, need_hess=need_h,
                )

        with torch.no_grad():
            e_start, grad, hess6 = eval_group(candidate, need_hess)
            assert e_start is not None and grad is not None
            g0_pre = (grad if preconditioner is None else grad * preconditioner).masked_fill(pin_mask, 0.0)
            g0_ep_norm = segment_reduce(g0_pre.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True).sqrt().clamp_min(1e-8)
        equiv_vec = bool(getattr(net, "equivariant_vec", False))
        e_previous = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
        monotone_total = 0
        total_loss = None
        after = e_start
        raw_grad = last_grad
        actual_step = last_update
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(num_eps, dtype=torch.bool, device=self.device)

        activity = ResidualActivity()
        for k in range(k_steps):
            true_raw_grad = grad.masked_fill(pin_mask, 0.0)
            # Batched zero-sync O(m^2 N) Galerkin Krylov subspace preparation (exact parity with eval).
            grad_for_net = grad
            krylov_g_rem_packed: torch.Tensor | None = None
            k_S_v: torch.Tensor | None = None
            k_Y_v: torch.Tensor | None = None
            k_H_inv: torch.Tensor | None = None
            k_u_sub: torch.Tensor | None = None
            k_g_rem: torch.Tensor | None = None
            k_d_sqrt: torch.Tensor | None = None
            k_pure_polish: torch.Tensor | None = None
            k_has_valid: torch.Tensor | None = None
            if krylov_enabled:
                with _prof.nvtx_range("coupled.krylov_prep"):
                    assert (
                        S_pad is not None and Y_pad is not None and valid_pad is not None
                        and ptr_pad is not None and pad_flat_idx is not None
                        and ep_has_hist is not None and batch_arange is not None and krylov_slots is not None
                    )
                    with torch.no_grad():
                        g_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=self.device)
                        g_pad[pad_flat_idx] = true_raw_grad.detach().double()
                        g_pad = g_pad.reshape(num_eps, max_size, 3)

                        d_pad = torch.ones((num_eps * max_size,), dtype=torch.float64, device=self.device)
                        if hess6 is not None:
                            h6_d = hess6.detach().double()
                            d_active = ((h6_d[:, 0].abs() + h6_d[:, 1].abs() + h6_d[:, 2].abs()) / 3.0).clamp_min(1e-6)
                            d_pad[pad_flat_idx] = d_active
                        d_pad = d_pad.reshape(num_eps, max_size)
                        k_d_sqrt = d_pad.sqrt().unsqueeze(-1)
                        d_inv_sqrt = 1.0 / k_d_sqrt

                        can_push = torch.ones((num_eps,), dtype=torch.bool, device=self.device) if k > 0 else ep_has_hist
                        s_prev_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=self.device)
                        s_prev_pad[pad_flat_idx] = last_update.detach().double().masked_fill(pin_mask, 0.0)
                        s_prev_pad = s_prev_pad.reshape(num_eps, max_size, 3)

                        g_prev_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=self.device)
                        g_prev_pad[pad_flat_idx] = last_grad.detach().double().masked_fill(pin_mask, 0.0)
                        g_prev_pad = g_prev_pad.reshape(num_eps, max_size, 3)

                        y_k = g_pad - g_prev_pad
                        sn_d = (k_d_sqrt * s_prev_pad).square().sum(dim=(1, 2)).sqrt()
                        yn_d = (d_inv_sqrt * y_k).square().sum(dim=(1, 2)).sqrt()
                        sy = (s_prev_pad * y_k).sum(dim=(1, 2))
                        push_ok = can_push & (sn_d > 1e-12) & (yn_d > 1e-12) & (sy > 1e-4 * sn_d * yn_d) & (sy > 1e-20)
                        inv_h = torch.where(push_ok, sy.clamp_min(1e-24).rsqrt(), torch.zeros_like(sy))
                        S_pad[batch_arange, ptr_pad] = torch.where(
                            push_ok[:, None, None], s_prev_pad * inv_h[:, None, None], S_pad[batch_arange, ptr_pad],
                        )
                        Y_pad[batch_arange, ptr_pad] = torch.where(
                            push_ok[:, None, None], y_k * inv_h[:, None, None], Y_pad[batch_arange, ptr_pad],
                        )
                        valid_pad = valid_pad | (push_ok[:, None] & (krylov_slots[None, :] == ptr_pad[:, None]))
                        ptr_pad = torch.where(push_ok, (ptr_pad + 1) % krylov_dim, ptr_pad)

                        k_has_valid = valid_pad.any(dim=1)
                        v_mask = valid_pad.to(torch.float64)
                        k_S_v = S_pad.reshape(num_eps, krylov_dim, -1) * v_mask[:, :, None]
                        k_Y_v = Y_pad.reshape(num_eps, krylov_dim, -1) * v_mask[:, :, None]
                        G_sy = torch.bmm(k_S_v, k_Y_v.transpose(1, 2))
                        g_sy_asym = (G_sy - G_sy.transpose(1, 2)).flatten(1).norm(dim=1) / G_sy.flatten(1).norm(dim=1).clamp_min(1e-18)
                        win_w = min(8, krylov_dim)
                        if win_w < krylov_dim:
                            need_evict = (g_sy_asym > 0.65) & (valid_pad.sum(dim=1) > win_w)
                            age = (ptr_pad[:, None] - krylov_slots[None, :] - 1) % krylov_dim + 1
                            valid_evict = valid_pad & (age <= win_w)
                            valid_pad = torch.where(need_evict[:, None], valid_evict, valid_pad)
                            v_mask = valid_pad.to(torch.float64)
                            k_S_v = S_pad.reshape(num_eps, krylov_dim, -1) * v_mask[:, :, None]
                            k_Y_v = Y_pad.reshape(num_eps, krylov_dim, -1) * v_mask[:, :, None]
                            G_sy = torch.bmm(k_S_v, k_Y_v.transpose(1, 2))
                            g_sy_asym = (G_sy - G_sy.transpose(1, 2)).flatten(1).norm(dim=1) / G_sy.flatten(1).norm(dim=1).clamp_min(1e-18)
                        H_sub = 0.5 * (G_sy + G_sy.transpose(1, 2))
                        evals, evecs = torch.linalg.eigh(H_sub)
                        ev_max = evals.amax(dim=1).clamp_min(1e-12)
                        ev_neg = (-evals.amin(dim=1)).clamp_min(0.0)
                        ev_floor = torch.maximum((1e-3 * ev_max).clamp_min(1e-12), ev_neg)
                        inv_ev = torch.where(
                            evals > ev_floor[:, None], 1.0 / evals.clamp_min(ev_floor[:, None]), torch.zeros_like(evals),
                        )
                        k_H_inv = torch.bmm(evecs * inv_ev[:, None, :], evecs.transpose(1, 2))
                        g_flat = g_pad.reshape(num_eps, -1, 1)
                        c_newt = torch.bmm(k_H_inv, torch.bmm(k_S_v, g_flat)).squeeze(-1)
                        u_sub = -torch.bmm(c_newt[:, None, :], k_S_v).reshape(num_eps, max_size, 3)
                        y_step = torch.bmm(c_newt[:, None, :], k_Y_v).reshape(num_eps, max_size, 3)
                        r0_d = d_inv_sqrt * g_pad
                        w_d = d_inv_sqrt * y_step
                        gw_d = (r0_d * w_d).sum(dim=(1, 2))
                        ww_d = w_d.square().sum(dim=(1, 2))
                        alpha_mr = torch.where(ww_d > 1e-24, (gw_d / ww_d.clamp_min(1e-24)).clamp(0.0, 1.0), torch.ones_like(ww_d))
                        u_max = u_sub.norm(dim=-1).amax(dim=1) if equiv_vec else u_sub.abs().amax(dim=(1, 2))
                        scale_cap = torch.where(u_max > 0.04, 0.04 / u_max.clamp_min(1e-18), torch.ones_like(u_max))
                        scale_mr = torch.minimum(scale_cap, alpha_mr)
                        sub_clean = (g_sy_asym <= 0.35) & (ev_neg <= 0.05 * ev_max)
                        sub_bad = g_sy_asym > 0.65
                        scale_u = torch.where(sub_bad, torch.zeros_like(scale_cap), torch.where(sub_clean, scale_cap, scale_mr))
                        scale_grem = torch.where(sub_bad, torch.zeros_like(scale_mr), scale_mr)
                        k_u_sub = u_sub * scale_u[:, None, None]
                        k_g_rem = g_pad - scale_grem[:, None, None] * y_step
                        g_sq_d = (d_inv_sqrt * g_pad).square().sum(dim=(1, 2))
                        g_rem_sq_d = (d_inv_sqrt * k_g_rem).square().sum(dim=(1, 2))
                        k_pure_polish = g_rem_sq_d < 0.25 * g_sq_d

                        if krylov_pre_res or krylov_res_enc:
                            g_rem_packed = k_g_rem.reshape(-1, 3)[pad_flat_idx].to(grad.dtype).masked_fill(pin_mask, 0.0)
                            hv_nodes = k_has_valid[node_ids, None]
                            if krylov_pre_res:
                                grad_for_net = torch.where(hv_nodes, g_rem_packed, grad)
                            if krylov_res_enc:
                                krylov_g_rem_packed = torch.where(hv_nodes, g_rem_packed, torch.zeros_like(g_rem_packed))

            updates, next_log_scale, next_latent, _ = _net_step_packed(
                net, grad_for_net, last_grad, last_update, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
                grad_scale=candidate.new_tensor(weights[k] / max(1, num_eps)),
                positions=candidate.detach(),
                krylov_g_rem=krylov_g_rem_packed,
            )
            raw_grad = true_raw_grad
            updates_free = updates.masked_fill(pin_mask, 0.0)
            if (
                self.sa_amg_cotrain
                and self.sa_amg_nn_residual > 0.0
                and krylov_enabled
                and hess6 is not None
            ):
                assert (
                    S_pad is not None and Y_pad is not None
                    and valid_pad is not None and ptr_pad is not None
                )
                p_parts: list[torch.Tensor] = []
                off_sa = 0
                for row, (ep, size) in enumerate(zip(group, sizes)):
                    sl_sa = slice(off_sa, off_sa + size)
                    off_sa += size
                    p_ep, _p_amg, _ca = sa_amg_cotrain_step(
                        raw_gradient=true_raw_grad[sl_sa],
                        hessian6=hess6[sl_sa],
                        inertia_diag=inertia_diag[sl_sa],
                        pinned=pinned[sl_sa],
                        graph=ep.graph,
                        x_rest=ep.system.initial_positions,
                        S_m=S_pad[row, :, :size],
                        Y_m=Y_pad[row, :, :size],
                        valid=valid_pad[row],
                        ptr=ptr_pad[row],
                        step_in_frame=ep.iteration + k,
                        cache=ep.sa_cache,
                        activity=activity,
                        u_nn=updates_free[sl_sa],
                        nn_residual_scale=self.sa_amg_nn_residual,
                        live_positions=None,
                        n_cg=8,
                        is_cold_start=(ep.frame == 0 and ep.iteration + k == 0),
                    )
                    p_parts.append(p_ep)
                updates_free = torch.cat(p_parts, dim=0).masked_fill(pin_mask, 0.0)
            elif krylov_enabled:
                with _prof.nvtx_range("coupled.krylov_proj"):
                    assert (
                        pad_flat_idx is not None and k_S_v is not None and k_Y_v is not None
                        and k_H_inv is not None and k_u_sub is not None and k_g_rem is not None
                        and k_d_sqrt is not None and k_pure_polish is not None and k_has_valid is not None
                    )
                    # Batched differentiable O(m^2 N) Galerkin Neural Krylov projection (zero host syncs):
                    # gradients flow through z_orth = z - S H_sub^{-1} (Y^T z).
                    z_pad = updates_free.new_zeros((num_eps * max_size, 3)).index_copy(0, pad_flat_idx, updates_free).reshape(num_eps, max_size, 3)
                    z_d = z_pad.double().reshape(num_eps, -1, 1)
                    c_z = torch.bmm(k_H_inv, torch.bmm(k_Y_v, z_d)).squeeze(-1)
                    z_orth = (z_d.squeeze(-1) - torch.bmm(c_z[:, None, :], k_S_v).squeeze(1)).reshape(num_eps, max_size, 3).to(updates_free.dtype)
                    with torch.no_grad():
                        zn_d = (k_d_sqrt * z_pad.detach().double()).square().sum(dim=(1, 2)).sqrt().clamp_min(1e-18)
                        zon_d = (k_d_sqrt * z_orth.detach().double()).square().sum(dim=(1, 2)).sqrt()
                        amp_s = torch.where(zon_d > 1.5 * zn_d, (1.5 * zn_d) / zon_d.clamp_min(1e-18), torch.ones_like(zon_d)).to(z_orth.dtype)
                    z_orth = z_orth * amp_s[:, None, None]
                    with torch.no_grad():
                        zg = (z_orth.detach().double() * k_g_rem).sum(dim=(1, 2))
                        sign_z = torch.where(zg > 0.0, -torch.ones_like(zg), torch.ones_like(zg)).to(z_orth.dtype)
                    z_orth = z_orth * sign_z[:, None, None]
                    with torch.no_grad():
                        zo_max = z_orth.detach().norm(dim=-1).amax(dim=1) if equiv_vec else z_orth.detach().abs().amax(dim=(1, 2))
                        sz_cap = torch.where(zo_max > 0.04, 0.04 / zo_max.clamp_min(1e-18), torch.ones_like(zo_max)).to(z_orth.dtype)
                    z_orth = z_orth * sz_cap[:, None, None]
                    z_w = torch.where(k_pure_polish, torch.zeros_like(sz_cap), torch.ones_like(sz_cap))
                    p_k = k_u_sub.to(z_orth.dtype) + z_w[:, None, None] * z_orth
                    p_pad = torch.where(k_has_valid[:, None, None], p_k, z_pad)
                    with torch.no_grad():
                        p_max = p_pad.detach().norm(dim=-1).amax(dim=1) if equiv_vec else p_pad.detach().abs().amax(dim=(1, 2))
                        sp_cap = torch.where(p_max > 0.08, 0.08 / p_max.clamp_min(1e-18), torch.ones_like(p_max)).to(z_orth.dtype)
                    p_pad = p_pad * sp_cap[:, None, None]
                    updates_free = p_pad.reshape(-1, 3)[pad_flat_idx].masked_fill(pin_mask, 0.0)
            proposal = candidate + updates_free
            with torch.no_grad():
                after, proposal_grad, next_hess6 = eval_group(
                    proposal.detach(), need_hess and k + 1 < k_steps,
                )
                assert after is not None and proposal_grad is not None
                prop_ok = segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = (
                    torch.isfinite(after) & prop_ok & grad_ok
                    & torch.isfinite(next_log_scale).reshape(num_eps, -1).all(dim=-1)
                )
                monotone_hits_t = monotone_hits_t + (after <= e_previous + 1e-5 * e_previous.abs()).sum()
                monotone_total += num_eps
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
            cand_det = candidate.detach()
            cand_finite_bounded = segment_reduce(
                (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                "min",
                lengths=lengths,
                unsafe=True,
            ).bool()
            row_ok = episode_ok & cand_finite_bounded
            any_ok_t = episode_ok.any()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            valid_frac_t = episode_ok.float().mean()
            loss_val_t = total_loss.detach() if total_loss is not None else rho.new_zeros(())
            if x_star_packed is not None:
                diff_end = (cand_det - x_star_packed).masked_fill(pin_mask, 0.0)
                ep_disp_rms = (
                    segment_reduce(diff_end.square().sum(dim=-1), "sum", lengths=lengths, unsafe=True)
                    / lengths.to(diff_end.dtype).clamp_min(1.0)
                ).sqrt()
                disp_err_mm_t = (
                    torch.where(episode_ok, ep_disp_rms, torch.zeros_like(ep_disp_rms)).sum()
                    / episode_ok.float().sum().clamp_min(1.0)
                ) * 1000.0
            else:
                disp_err_mm_t = rho.new_zeros(())
            row_ok_list = row_ok.cpu().tolist()
            scalar_host = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                valid_frac_t.float(),
                loss_val_t.float(),
                any_ok_t.float(),
                disp_err_mm_t.float(),
                *activity.totals(),
            )).cpu().tolist()
            rho_mean = float(scalar_host[0])
            monotone_hits = int(scalar_host[1])
            valid_frac = float(scalar_host[2])
            loss_val = float(scalar_host[3]) if total_loss is not None else 0.0
            any_ep_ok = scalar_host[4] > 0.5
            disp_err_mm = float(scalar_host[5])

            offset = 0
            for row, (slot, ep, size) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + size)
                offset += size
                c_i = cand_det[sl]
                if not row_ok_list[row]:
                    self._reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ks_i = ky_i = kv_i = kp_i = None
                if krylov_enabled:
                    assert S_pad is not None and Y_pad is not None and valid_pad is not None and ptr_pad is not None
                    ks_i = S_pad[row, :, :size].detach().clone()
                    ky_i = Y_pad[row, :, :size].detach().clone()
                    kv_i = valid_pad[row].detach().clone()
                    kp_i = ptr_pad[row:row + 1].detach().clone()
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

        stats: dict[str, object] = {
            **activity.report(scalar_host[6:]),
            "rho_K": rho_mean,
            "monotone_rate": monotone_hits / max(1, monotone_total),
            "resets": self.resets,
            "valid_frac": valid_frac,
            "loss": loss_val,
            "loss_mode": self.loss_mode,
        }
        if x_star_packed is not None:
            stats["disp_err_mm"] = disp_err_mm
        if not any_ep_ok:
            return None, stats
        return total_loss, stats


__all__ = ["COUPLED_LOSS_MODES", "CoupledFamilyAdapter", "CoupledLossMode"]
