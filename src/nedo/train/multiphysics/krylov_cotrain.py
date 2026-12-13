"""Differentiable batched Galerkin Neural Krylov co-training and anisotropic 3x3 Hessian preconditioning.

Shared by multi-physics training adapters (``ClothFamilyAdapter``, procedural contact-manipulation
curriculum, etc.) so training matches the exact inference-time Neural Krylov + contact trust-cap
dynamics in :mod:`nedo.nn.multigrid` without modifying locked or Track-1-owned inference modules.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from nedo.nn.network import segment_reduce
from nedo.physics.abd.math import solve_sym3x3_blocks


def _eigh3x3_jacobi_batched(mat: torch.Tensor, sweeps: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """cuSOLVER-free batched symmetric 3x3 eigendecomposition via cyclic Jacobi.

    Handles arbitrarily large vertex batches (N > 65535 where cuSOLVER batched syev can fail)
    and never raises CUDA linear-algebra exceptions on degenerate blocks.
    """
    a = 0.5 * (mat + mat.transpose(-1, -2)).clone()
    n = a.shape[0]
    v = torch.eye(3, dtype=a.dtype, device=a.device).unsqueeze(0).expand(n, 3, 3).clone()
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[:, p, q]
            app = a[:, p, p]
            aqq = a[:, q, q]
            rot = apq.abs() > 1e-30 * (app.abs() + aqq.abs() + 1e-30)
            tau = (aqq - app) / (2.0 * torch.where(rot, apq, torch.ones_like(apq)))
            sign_t = torch.where(tau >= 0.0, 1.0, -1.0)
            t = torch.where(rot, sign_t / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c

            r = 3 - p - q
            arp = a[:, r, p].clone()
            arq = a[:, r, q].clone()
            new_app = c * c * app - 2.0 * s * c * apq + s * s * aqq
            new_aqq = s * s * app + 2.0 * s * c * apq + c * c * aqq
            new_arp = c * arp - s * arq
            new_arq = s * arp + c * arq
            a[:, p, p] = new_app
            a[:, q, q] = new_aqq
            a[:, p, q] = 0.0
            a[:, q, p] = 0.0
            a[:, r, p] = new_arp
            a[:, p, r] = new_arp
            a[:, r, q] = new_arq
            a[:, q, r] = new_arq

            vp = v[:, :, p].clone()
            vq = v[:, :, q].clone()
            v[:, :, p] = c[:, None] * vp - s[:, None] * vq
            v[:, :, q] = s[:, None] * vp + c[:, None] * vq
    evals = torch.diagonal(a, dim1=-2, dim2=-1)
    return evals, v


@torch.no_grad()
def precond_grad_sym3x3(
    grad: torch.Tensor,
    hess6: torch.Tensor,
    alpha: float,
    *,
    pinned: torch.Tensor | None = None,
    eig_floor: float = 1e-6,
) -> torch.Tensor:
    """Apply detached O(3)-equivariant anisotropic 3x3 block-diagonal preconditioner ``H_i^{-alpha} g_i``.

    Unlike scalar trace preconditioning ``(tr(H_i)/3)^{-alpha}``, which crushes tangential friction
    and bending gradients by 100x-1000x whenever an IPC normal barrier spike (``lambda_n ~ 1e6``)
    engages on a contact vertex, anisotropic 3x3 eigenspace preconditioning damps only the stiff
    contact-normal eigenvalue while preserving tangential stick-slip supervision in the exact
    local energy metric ``||H_i^{-1/2} g_i||_2^2 = g_i^T H_i^{-1} g_i``.
    """
    if alpha <= 0.0:
        return grad.masked_fill(pinned[:, None], 0.0) if pinned is not None else grad
    g_d = grad.detach().double()
    if pinned is not None:
        g_d = g_d.masked_fill(pinned[:, None], 0.0)
    h6 = hess6.detach().double()
    h6_ok = torch.isfinite(h6).all(dim=-1)
    n = h6.shape[0]
    h_mat = torch.zeros((n, 3, 3), dtype=torch.float64, device=h6.device)
    h_mat[:, 0, 0] = torch.where(h6_ok, h6[:, 0], torch.ones_like(h6[:, 0]))
    h_mat[:, 1, 1] = torch.where(h6_ok, h6[:, 1], torch.ones_like(h6[:, 1]))
    h_mat[:, 2, 2] = torch.where(h6_ok, h6[:, 2], torch.ones_like(h6[:, 2]))
    h_mat[:, 0, 1] = torch.where(h6_ok, h6[:, 3], torch.zeros_like(h6[:, 3]))
    h_mat[:, 1, 0] = h_mat[:, 0, 1]
    h_mat[:, 0, 2] = torch.where(h6_ok, h6[:, 4], torch.zeros_like(h6[:, 4]))
    h_mat[:, 2, 0] = h_mat[:, 0, 2]
    h_mat[:, 1, 2] = torch.where(h6_ok, h6[:, 5], torch.zeros_like(h6[:, 5]))
    h_mat[:, 2, 1] = h_mat[:, 1, 2]

    evals, evecs = _eigh3x3_jacobi_batched(h_mat, sweeps=5)
    ev_safe = evals.clamp_min(float(eig_floor))
    scale = ev_safe.pow(-float(alpha))
    g_eig = torch.bmm(evecs.transpose(1, 2), g_d.unsqueeze(-1)).squeeze(-1)
    out = torch.bmm(evecs, (g_eig * scale).unsqueeze(-1)).squeeze(-1)
    out = torch.where(torch.isfinite(out) & h6_ok[:, None], out, g_d)
    if pinned is not None:
        out = out.masked_fill(pinned[:, None], 0.0)
    return out.to(grad.dtype)


@torch.no_grad()
def precond_grad_scalar(
    grad: torch.Tensor,
    hess6: torch.Tensor,
    alpha: float,
    *,
    pinned: torch.Tensor | None = None,
    diag_floor: float = 1e-6,
) -> torch.Tensor:
    """Apply detached isotropic scalar diagonal Hessian preconditioner ``(tr(H_i)/3)^{-alpha} g_i``."""
    if alpha <= 0.0:
        return grad.masked_fill(pinned[:, None], 0.0) if pinned is not None else grad
    h_diag = ((hess6[:, 0].abs() + hess6[:, 1].abs() + hess6[:, 2].abs()) / 3.0).clamp_min(float(diag_floor))
    scale = (h_diag + float(diag_floor)).pow(-float(alpha))
    out = grad.detach() * scale[:, None]
    out = torch.where(torch.isfinite(out), out, grad.detach())
    if pinned is not None:
        out = out.masked_fill(pinned[:, None], 0.0)
    return out.to(grad.dtype)


@torch.no_grad()
def precond_grad_for_mode(
    grad: torch.Tensor,
    hess6: torch.Tensor | None,
    loss_mode: str,
    *,
    pinned: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch gradient preconditioning for ``global`` / scalar / 3x3 ``loss_mode`` values."""
    if loss_mode == "global" or hess6 is None:
        return grad
    if loss_mode == "precond_h025":
        return precond_grad_scalar(grad, hess6, 0.25, pinned=pinned)
    if loss_mode == "precond_h050":
        return precond_grad_scalar(grad, hess6, 0.50, pinned=pinned)
    if loss_mode == "precond_3x3_h025":
        return precond_grad_sym3x3(grad, hess6, 0.25, pinned=pinned)
    return precond_grad_sym3x3(grad, hess6, 0.50, pinned=pinned)


@dataclass
class KrylovStepState:
    """Detached per-step Galerkin subspace quantities passed from ``prepare_step`` to ``combine_step``."""

    S_v: torch.Tensor
    Y_v: torch.Tensor
    H_inv: torch.Tensor
    u_sub: torch.Tensor
    g_rem: torch.Tensor
    d_sqrt: torch.Tensor
    pure_polish: torch.Tensor
    has_valid: torch.Tensor


class KrylovRingBatch:
    """Zero-sync batched differentiable O(m^2 N) Galerkin Neural Krylov ring buffer for training."""

    def __init__(
        self,
        sizes: list[int],
        krylov_dim: int,
        device: torch.device,
        *,
        histories: list[object] | None = None,
        has_hist_flags: list[bool] | None = None,
    ) -> None:
        self.sizes = list(sizes)
        self.num_eps = len(sizes)
        self.max_size = max(sizes)
        self.krylov_dim = int(krylov_dim)
        self.device = device

        self.S_pad = torch.zeros((self.num_eps, self.krylov_dim, self.max_size, 3), dtype=torch.float64, device=device)
        self.Y_pad = torch.zeros((self.num_eps, self.krylov_dim, self.max_size, 3), dtype=torch.float64, device=device)
        self.valid_pad = torch.zeros((self.num_eps, self.krylov_dim), dtype=torch.bool, device=device)
        self.ptr_pad = torch.zeros((self.num_eps,), dtype=torch.long, device=device)
        flags = [False] * self.num_eps if has_hist_flags is None else list(has_hist_flags)
        self.ep_has_hist = torch.tensor(flags, dtype=torch.bool, device=device)
        self.batch_arange = torch.arange(self.num_eps, dtype=torch.long, device=device)
        self.krylov_slots = torch.arange(self.krylov_dim, dtype=torch.long, device=device)

        idx_parts: list[torch.Tensor] = []
        for row, size in enumerate(self.sizes):
            idx_parts.append(torch.arange(size, dtype=torch.long, device=device) + row * self.max_size)
            if histories is not None and flags[row]:
                hist = histories[row]
                ks = getattr(hist, "krylov_s", None)
                ky = getattr(hist, "krylov_y", None)
                kv = getattr(hist, "krylov_valid", None)
                kp = getattr(hist, "krylov_ptr", None)
                if (
                    ks is not None
                    and ky is not None
                    and kv is not None
                    and kp is not None
                    and int(ks.shape[0]) == self.krylov_dim
                    and int(ks.shape[1]) == size
                ):
                    self.S_pad[row, :, :size] = ks.detach().to(device=device, dtype=torch.float64)
                    self.Y_pad[row, :, :size] = ky.detach().to(device=device, dtype=torch.float64)
                    self.valid_pad[row] = kv.detach().to(device=device, dtype=torch.bool)
                    self.ptr_pad[row] = kp.detach().to(device=device, dtype=torch.long).reshape(())
        self.pad_flat_idx = torch.cat(idx_parts, dim=0)

    @torch.no_grad()
    def prepare_step(
        self,
        k: int,
        true_raw_grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_update: torch.Tensor,
        hess6: torch.Tensor | None,
        pin_mask: torch.Tensor | None,
        node_ids: torch.Tensor,
        *,
        krylov_pre_res: bool,
        krylov_res_enc: bool,
        pure_polish_thresh: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor | None, KrylovStepState]:
        """Push previous secant pair, solve subspace Galerkin system, and build ``g_rem`` inputs."""
        num_eps = self.num_eps
        max_size = self.max_size
        m = self.krylov_dim
        dev = self.device

        g_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=dev)
        g_pad[self.pad_flat_idx] = true_raw_grad.detach().double()
        g_pad = g_pad.reshape(num_eps, max_size, 3)

        d_pad = torch.ones((num_eps * max_size,), dtype=torch.float64, device=dev)
        if hess6 is not None:
            h6_d = hess6.detach().double()
            d_active = ((h6_d[:, 0].abs() + h6_d[:, 1].abs() + h6_d[:, 2].abs()) / 3.0).clamp_min(1e-6)
            d_pad[self.pad_flat_idx] = d_active
        d_pad = d_pad.reshape(num_eps, max_size)
        d_sqrt = d_pad.sqrt().unsqueeze(-1)
        d_inv_sqrt = 1.0 / d_sqrt

        can_push = torch.ones((num_eps,), dtype=torch.bool, device=dev) if k > 0 else self.ep_has_hist
        s_src = last_update.detach().double()
        g_prev_src = last_grad.detach().double()
        if pin_mask is not None:
            s_src = s_src.masked_fill(pin_mask, 0.0)
            g_prev_src = g_prev_src.masked_fill(pin_mask, 0.0)

        s_prev_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=dev)
        s_prev_pad[self.pad_flat_idx] = s_src
        s_prev_pad = s_prev_pad.reshape(num_eps, max_size, 3)

        g_prev_pad = torch.zeros((num_eps * max_size, 3), dtype=torch.float64, device=dev)
        g_prev_pad[self.pad_flat_idx] = g_prev_src
        g_prev_pad = g_prev_pad.reshape(num_eps, max_size, 3)

        y_k = g_pad - g_prev_pad
        sn_d = (d_sqrt * s_prev_pad).square().sum(dim=(1, 2)).sqrt()
        yn_d = (d_inv_sqrt * y_k).square().sum(dim=(1, 2)).sqrt()
        sy = (s_prev_pad * y_k).sum(dim=(1, 2))
        push_ok = can_push & (sn_d > 1e-12) & (yn_d > 1e-12) & (sy > 1e-4 * sn_d * yn_d) & (sy > 1e-20)
        inv_h = torch.where(push_ok, sy.clamp_min(1e-24).rsqrt(), torch.zeros_like(sy))
        self.S_pad[self.batch_arange, self.ptr_pad] = torch.where(
            push_ok[:, None, None], s_prev_pad * inv_h[:, None, None], self.S_pad[self.batch_arange, self.ptr_pad],
        )
        self.Y_pad[self.batch_arange, self.ptr_pad] = torch.where(
            push_ok[:, None, None], y_k * inv_h[:, None, None], self.Y_pad[self.batch_arange, self.ptr_pad],
        )
        self.valid_pad = self.valid_pad | (push_ok[:, None] & (self.krylov_slots[None, :] == self.ptr_pad[:, None]))
        self.ptr_pad = torch.where(push_ok, (self.ptr_pad + 1) % m, self.ptr_pad)

        has_valid = self.valid_pad.any(dim=1)
        v_mask = self.valid_pad.to(torch.float64)
        S_v = self.S_pad.reshape(num_eps, m, -1) * v_mask[:, :, None]
        Y_v = self.Y_pad.reshape(num_eps, m, -1) * v_mask[:, :, None]
        G_sy = torch.bmm(S_v, Y_v.transpose(1, 2))
        g_sy_asym = (G_sy - G_sy.transpose(1, 2)).flatten(1).norm(dim=1) / G_sy.flatten(1).norm(dim=1).clamp_min(1e-18)

        win_w = min(8, m)
        if win_w < m:
            need_evict = (g_sy_asym > 0.65) & (self.valid_pad.sum(dim=1) > win_w)
            age = (self.ptr_pad[:, None] - self.krylov_slots[None, :] - 1) % m + 1
            valid_evict = self.valid_pad & (age <= win_w)
            self.valid_pad = torch.where(need_evict[:, None], valid_evict, self.valid_pad)
            v_mask = self.valid_pad.to(torch.float64)
            S_v = self.S_pad.reshape(num_eps, m, -1) * v_mask[:, :, None]
            Y_v = self.Y_pad.reshape(num_eps, m, -1) * v_mask[:, :, None]
            G_sy = torch.bmm(S_v, Y_v.transpose(1, 2))
            g_sy_asym = (G_sy - G_sy.transpose(1, 2)).flatten(1).norm(dim=1) / G_sy.flatten(1).norm(dim=1).clamp_min(1e-18)

        H_sub = 0.5 * (G_sy + G_sy.transpose(1, 2))
        H_sub = torch.where(torch.isfinite(H_sub), H_sub, torch.zeros_like(H_sub))
        evals, evecs = torch.linalg.eigh(H_sub)
        ev_max = evals.amax(dim=1).clamp_min(1e-12)
        ev_neg = (-evals.amin(dim=1)).clamp_min(0.0)
        ev_floor = torch.maximum((1e-3 * ev_max).clamp_min(1e-12), ev_neg)
        inv_ev = torch.where(
            evals > ev_floor[:, None], 1.0 / evals.clamp_min(ev_floor[:, None]), torch.zeros_like(evals),
        )
        H_inv = torch.bmm(evecs * inv_ev[:, None, :], evecs.transpose(1, 2))
        g_flat = g_pad.reshape(num_eps, -1, 1)
        c_newt = torch.bmm(H_inv, torch.bmm(S_v, g_flat)).squeeze(-1)
        u_sub = -torch.bmm(c_newt[:, None, :], S_v).reshape(num_eps, max_size, 3)
        y_step = torch.bmm(c_newt[:, None, :], Y_v).reshape(num_eps, max_size, 3)

        r0_d = d_inv_sqrt * g_pad
        w_d = d_inv_sqrt * y_step
        gw_d = (r0_d * w_d).sum(dim=(1, 2))
        ww_d = w_d.square().sum(dim=(1, 2))
        alpha_mr = torch.where(ww_d > 1e-24, (gw_d / ww_d.clamp_min(1e-24)).clamp(0.0, 1.0), torch.ones_like(ww_d))
        u_max = u_sub.abs().amax(dim=(1, 2))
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
        pure_polish = (g_rem_sq_d < float(pure_polish_thresh) * g_sq_d) if pure_polish_thresh > 0.0 else torch.zeros_like(has_valid)

        grad_for_net = true_raw_grad
        krylov_g_rem_packed: torch.Tensor | None = None
        if krylov_pre_res or krylov_res_enc:
            g_rem_packed = k_g_rem.reshape(-1, 3)[self.pad_flat_idx].to(true_raw_grad.dtype)
            if pin_mask is not None:
                g_rem_packed = g_rem_packed.masked_fill(pin_mask, 0.0)
            hv_nodes = has_valid[node_ids, None]
            if krylov_pre_res:
                grad_for_net = torch.where(hv_nodes, g_rem_packed, true_raw_grad)
            if krylov_res_enc:
                krylov_g_rem_packed = torch.where(hv_nodes, g_rem_packed, torch.zeros_like(g_rem_packed))

        step_state = KrylovStepState(
            S_v=S_v,
            Y_v=Y_v,
            H_inv=H_inv,
            u_sub=k_u_sub,
            g_rem=k_g_rem,
            d_sqrt=d_sqrt,
            pure_polish=pure_polish,
            has_valid=has_valid,
        )
        return grad_for_net, krylov_g_rem_packed, step_state

    def combine_step(
        self,
        updates_free: torch.Tensor,
        true_raw_grad: torch.Tensor,
        hess6: torch.Tensor | None,
        lengths: torch.Tensor,
        pin_mask: torch.Tensor | None,
        step_state: KrylovStepState,
        *,
        contact_trust_cap: bool = True,
        flip_uphill: bool = False,
    ) -> torch.Tensor:
        """Differentiable H-orthogonal projection ``u_sub + z_orth`` with inference-parity contact trust cap."""
        num_eps = self.num_eps
        max_size = self.max_size

        z_pad = (
            updates_free.new_zeros((num_eps * max_size, 3))
            .index_copy(0, self.pad_flat_idx, updates_free)
            .reshape(num_eps, max_size, 3)
        )
        z_d = z_pad.double().reshape(num_eps, -1, 1)
        c_z = torch.bmm(step_state.H_inv, torch.bmm(step_state.Y_v, z_d)).squeeze(-1)
        z_orth = (
            (z_d.squeeze(-1) - torch.bmm(c_z[:, None, :], step_state.S_v).squeeze(1))
            .reshape(num_eps, max_size, 3)
            .to(updates_free.dtype)
        )
        with torch.no_grad():
            zn_d = (step_state.d_sqrt * z_pad.detach().double()).square().sum(dim=(1, 2)).sqrt().clamp_min(1e-18)
            zon_d = (step_state.d_sqrt * z_orth.detach().double()).square().sum(dim=(1, 2)).sqrt()
            amp_s = torch.where(
                zon_d > 1.5 * zn_d, (1.5 * zn_d) / zon_d.clamp_min(1e-18), torch.ones_like(zon_d),
            ).to(z_orth.dtype)
        z_orth = z_orth * amp_s[:, None, None]
        if flip_uphill:
            with torch.no_grad():
                zg = (z_orth.detach().double() * step_state.g_rem).sum(dim=(1, 2))
                sign_z = torch.where(zg > 0.0, -torch.ones_like(zg), torch.ones_like(zg)).to(z_orth.dtype)
            z_orth = z_orth * sign_z[:, None, None]
        with torch.no_grad():
            zo_max = z_orth.detach().abs().amax(dim=(1, 2))
            sz_cap = torch.where(zo_max > 0.04, 0.04 / zo_max.clamp_min(1e-18), torch.ones_like(zo_max)).to(z_orth.dtype)
        z_orth = z_orth * sz_cap[:, None, None]

        z_w = torch.where(step_state.pure_polish, torch.zeros_like(sz_cap), torch.ones_like(sz_cap))
        p_k = step_state.u_sub.to(z_orth.dtype) + z_w[:, None, None] * z_orth
        p_pad = torch.where(step_state.has_valid[:, None, None], p_k, z_pad)

        with torch.no_grad():
            p_max = p_pad.detach().abs().amax(dim=(1, 2))
            sp_cap = torch.where(p_max > 0.08, 0.08 / p_max.clamp_min(1e-18), torch.ones_like(p_max)).to(z_orth.dtype)
            if contact_trust_cap and hess6 is not None:
                # Match MultigridOptimizer contact-gated trust cap: (1.0 cold, 4.0 warm) * ||H_{3x3}^{-1} g||_max
                p_newt = solve_sym3x3_blocks(
                    hess6.detach().float(), true_raw_grad.detach().float(), eps=1e-9, reg_rel=1e-4,
                )
                if pin_mask is not None:
                    p_newt = p_newt.masked_fill(pin_mask, 0.0)
                p_newt_max = segment_reduce(p_newt.norm(dim=-1), "max", lengths=lengths, unsafe=True)
                p_pad_norm_max = p_pad.detach().float().norm(dim=-1).amax(dim=1)
                c_nom = torch.where(
                    step_state.has_valid,
                    p_newt_max.new_full((num_eps,), 4.0),
                    p_newt_max.new_full((num_eps,), 1.0),
                )
                cap_c = (c_nom * p_newt_max).clamp_max(0.08)
                sc_c = torch.where(
                    (p_pad_norm_max > cap_c) & (p_pad_norm_max > 1e-18),
                    cap_c / p_pad_norm_max.clamp_min(1e-18),
                    torch.ones_like(p_pad_norm_max),
                ).to(z_orth.dtype)
                sp_cap = torch.minimum(sp_cap, sc_c)
        p_pad = p_pad * sp_cap[:, None, None]
        out = p_pad.reshape(-1, 3)[self.pad_flat_idx]
        if pin_mask is not None:
            out = out.masked_fill(pin_mask, 0.0)
        return out

    @torch.no_grad()
    def extract_episode_state(self, row: int, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cloned detached ``(krylov_s, krylov_y, krylov_valid, krylov_ptr)`` for one episode."""
        return (
            self.S_pad[row, :, :size].detach().clone(),
            self.Y_pad[row, :, :size].detach().clone(),
            self.valid_pad[row].detach().clone(),
            self.ptr_pad[row : row + 1].detach().clone(),
        )
