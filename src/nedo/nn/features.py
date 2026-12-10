"""Scale-invariant local, Hessian-preconditioned, and cross-interface vertex feature extraction."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..energy.tet_hessian import solve_sym3x3
from ..state import History
from .network import (
    MeshGraph,
    _packed_gradient_rms,
    free_rms,
    node_features,
    packed_node_features,
    segment_reduce,
    soft_clip,
)

LATENT_DIM = 16
INTERFACE_DIM = 3
SECANT_DIM = 6
HESS_FRAME_DIM = 6
REGIME_DIM = 3  # f_log_h, f_inert, f_aniso: the scale-invariant regime descriptors that condition the spectral FiLM
_REL_CLAMP = 1e18
_LOG_STEP_EPS = 1e-6


def _safe_vec_norm(value: torch.Tensor) -> torch.Tensor:
    """Overflow/underflow-safe L2 norm along the last dimension."""
    peak = value.abs().amax(dim=-1, keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    return peak * scaled.square().sum(dim=-1, keepdim=True).sqrt()


def _safe_cosine(
    a: torch.Tensor, b: torch.Tensor, a_norm: torch.Tensor, b_norm: torch.Tensor, eps_sq: float = 1e-12,
) -> torch.Tensor:
    """Overflow/underflow-safe cosine similarity matching (a·b) / (||a|| ||b|| + eps_sq) in normal range."""
    tiny = torch.finfo(a.dtype).tiny
    a_scale = a_norm.clamp_min(1.0)
    b_scale = b_norm.clamp_min(1.0)
    reg = (eps_sq / (a_scale * b_scale)).clamp_min(tiny)
    return ((a / a_scale) * (b / b_scale)).sum(dim=-1, keepdim=True) / ((a_norm / a_scale) * (b_norm / b_scale) + reg)


def _neighbor_extreme(graph: MeshGraph, values: torch.Tensor, *, high: bool) -> torch.Tensor:
    """Row-wise max (``high``) or min of ``values`` over each vertex's neighbors (``embedding_bag`` has no min mode)."""
    source = values if high else -values
    out = F.embedding_bag(
        graph.neighbors, source[:, None].float(), graph.row_ptr, mode="max", include_last_offset=True,
    )
    return (out if high else -out).to(values.dtype).flatten()


def _interface_channels(
    log_h: torch.Tensor,
    step_over_peak: torch.Tensor,
    free_mask: torch.Tensor,
    pinned_mask: torch.Tensor,
    graph: MeshGraph,
) -> torch.Tensor:
    """3 strictly scale-invariant node-level cross-interface stiffness-jump channels (Hessian + graph only).

    1. ``soft_clip(log_h - nbr_mean(log_h))``: signed log-stiffness Laplacian (positive on the stiff side of an
       interface, negative on the soft side).  Unlike ``f_log_h`` it never saturates on a far-away global mean.
    2. ``soft_clip(max - min)`` of ``log_h`` over the closed neighborhood: unsigned stiffness-jump magnitude.
    3. ``soft_clip(log_step - nbr_mean(log_step))`` with ``log_step = log(|H^-1 g| / peak + 1e-6)``: signed local
       discontinuity of the Newton step magnitude.  Pinned vertices contribute a neutral 0 to neighbor means.
    """
    log_step = torch.where(
        free_mask, torch.log(step_over_peak.norm(dim=-1) + _LOG_STEP_EPS), torch.zeros_like(log_h),
    )
    mean_log_h, mean_log_step = graph.neighbor_mean(torch.stack((log_h, log_step), dim=-1)).unbind(-1)
    high = torch.maximum(_neighbor_extreme(graph, log_h, high=True), log_h)
    low = torch.minimum(_neighbor_extreme(graph, log_h, high=False), log_h)
    feats = torch.stack(
        (soft_clip(log_h - mean_log_h), soft_clip((high - low).clamp_min(0.0)), soft_clip(log_step - mean_log_step)),
        dim=-1,
    )
    return feats.masked_fill(pinned_mask, 0.0)


def _hessian_precond_channels(
    raw_gradient: torch.Tensor,
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor | None,
    pinned_mask: torch.Tensor,
    graph: MeshGraph,
    mode: str,
    *,
    lengths: torch.Tensor | None = None,
    node_ids: torch.Tensor | None = None,
    interface_features: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 9 strictly scale-invariant physics preconditioning channels (+3 interface) + Newton step/scale."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    xx, yy, zz = hessian6[:, 0], hessian6[:, 1], hessian6[:, 2]
    xy, xz, yz = hessian6[:, 3], hessian6[:, 4], hessian6[:, 5]
    h_trace = ((xx + yy + zz) / 3.0).clamp_min(1e-12)

    if mode == "diag3x3":
        p_newton = solve_sym3x3(hessian6, raw_gradient).masked_fill(pinned_mask, 0.0)
    elif mode == "scalar":
        p_newton = (raw_gradient / h_trace[:, None]).masked_fill(pinned_mask, 0.0)
    else:
        raise ValueError(f"Unknown hessian_features mode: {mode!r}")

    free_mask = ~pinned_mask[:, 0]
    free_f = free_mask.to(raw_gradient.dtype)
    log_h = torch.log(h_trace)
    log_h_free = torch.where(free_mask, log_h, torch.zeros_like(log_h))
    if lengths is not None and node_ids is not None:
        peak = segment_reduce(p_newton.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = p_newton / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        cnt = (segment_reduce(free_f, "sum", lengths=lengths, unsafe=True) * 3.0).clamp_min(1.0)
        ms = segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / cnt
        p_rms = (peak * ms.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
        h_cnt = segment_reduce(free_f, "sum", lengths=lengths, unsafe=True).clamp_min(1.0)
        log_h_mean = (segment_reduce(log_h_free, "sum", lengths=lengths, unsafe=True) / h_cnt)[node_ids]
    else:
        peak = p_newton.abs().amax().clamp_min(0.0)
        scaled = p_newton / torch.where(peak > 0, peak, torch.ones_like(peak))
        cnt = (free_f.sum() * 3.0).clamp_min(1.0)
        p_rms = (peak * (scaled.square().sum() / cnt).clamp_min(tiny).sqrt()).clamp_min(tiny).expand(
            len(raw_gradient), 1,
        )
        log_h_mean = (log_h_free.sum() / free_f.sum().clamp_min(1.0)).expand(len(raw_gradient))

    p_rel = p_newton / p_rms
    p_sq = p_rel.square().mean(dim=-1, keepdim=True)
    p_local_rms_rel = graph.neighbor_mean(p_sq).clamp_min(0.0).sqrt().clamp_min(1e-6)

    f_p_global = soft_clip(p_rel)
    f_p_local = soft_clip(p_rel / p_local_rms_rel)
    f_log_h = soft_clip((log_h - log_h_mean)[:, None]).masked_fill(pinned_mask, 0.0)

    if inertia_diag is not None:
        inert_ratio = (inertia_diag.clamp_min(1e-12) / h_trace).clamp_min(1e-12)
        f_inert = soft_clip(torch.log(inert_ratio)[:, None]).masked_fill(pinned_mask, 0.0)
    else:
        f_inert = torch.zeros((len(raw_gradient), 1), dtype=raw_gradient.dtype, device=raw_gradient.device)

    inv_h = 1.0 / h_trace
    xx_n, yy_n, zz_n = xx * inv_h, yy * inv_h, zz * inv_h
    xy_n, xz_n, yz_n = xy * inv_h, xz * inv_h, yz * inv_h
    frob2_n = xx_n * xx_n + yy_n * yy_n + zz_n * zz_n + 2.0 * (xy_n * xy_n + xz_n * xz_n + yz_n * yz_n)
    aniso = (frob2_n / 3.0 - 1.0).clamp_min(0.0)
    f_aniso = soft_clip(torch.log(aniso + 1e-4)[:, None]).masked_fill(pinned_mask, 0.0)

    feats = torch.cat((f_p_global, f_p_local, f_log_h, f_inert, f_aniso), dim=-1)
    if interface_features:
        feats = torch.cat((feats, _interface_channels(log_h, scaled, free_mask, pinned_mask, graph)), dim=-1)
    p_norm = p_newton.norm(dim=-1, keepdim=True)
    p_scale = graph.neighbor_mean(p_norm).clamp_min(p_rms * 1e-3).clamp_min(1e-12)
    return feats, p_newton, p_scale


def _secant_channels(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    hessian6: torch.Tensor | None,
    pinned_mask: torch.Tensor,
    *,
    lengths: torch.Tensor | None = None,
    node_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build 6 strictly O(N), scale-invariant, SE(3)-equivariant world-frame secant curvature channels.

    From the exact secant pair ``(s, y) = (prev_update, g_k - g_{k-1})`` (which equals ``H(x_k) s`` in the
    current rotated world frame and never goes stale across large rotations):
      1-3. ``soft_clip(y / y_rms)``: normalized secant vector.
      4.   ``soft_clip(log((|s·y| + eps) / (|s·Hs| + eps)))``: directional off-diagonal vs diag3x3 stiffness ratio
           (strongly negative on rigid-body 6-DOF near-nullspaces, positive on stiff contact/rod walls).
      5.   ``soft_clip(log((||y|| + eps) / (||Hs|| + eps)))``: norm ratio capturing rotational/shear coupling.
      6.   ``soft_clip((s·g_k) / (|s·y| + eps))``: 1D quadratic overshoot fraction (>0 overshot, <0 undershot).

    Identically zero on pinned vertices and on steps with ``||s|| == 0``.
    """
    dtype = raw_gradient.dtype
    tiny = torch.finfo(torch.float32).tiny
    g = raw_gradient.float().masked_fill(pinned_mask, 0.0)
    s = prev_update.float().masked_fill(pinned_mask, 0.0)
    y = (raw_gradient.float() - prev_gradient.float()).masked_fill(pinned_mask, 0.0)

    s_sq = s.square().sum(dim=-1, keepdim=True)
    has_step = (s_sq > 1e-24) & (~pinned_mask)

    free_f = (~pinned_mask[:, 0]).float()
    if lengths is not None and node_ids is not None:
        y_peak = segment_reduce(y.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        y_scaled = y / torch.where(y_peak > 0, y_peak, torch.ones_like(y_peak))[node_ids, None]
        cnt = (segment_reduce(free_f, "sum", lengths=lengths, unsafe=True) * 3.0).clamp_min(1.0)
        y_ms = segment_reduce(y_scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / cnt
        y_rms = (y_peak * y_ms.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    else:
        y_peak = y.abs().amax().clamp_min(0.0)
        y_scaled = y / torch.where(y_peak > 0, y_peak, torch.ones_like(y_peak))
        cnt = (free_f.sum() * 3.0).clamp_min(1.0)
        y_rms = (y_peak * (y_scaled.square().sum() / cnt).clamp_min(tiny).sqrt()).clamp_min(tiny).expand(
            len(raw_gradient), 1,
        )

    f_y = soft_clip((y / y_rms).clamp(-_REL_CLAMP, _REL_CLAMP))

    if hessian6 is not None:
        h = hessian6.float()
        sx, sy_c, sz = s[:, 0], s[:, 1], s[:, 2]
        hs_x = h[:, 0] * sx + h[:, 3] * sy_c + h[:, 4] * sz
        hs_y = h[:, 3] * sx + h[:, 1] * sy_c + h[:, 5] * sz
        hs_z = h[:, 4] * sx + h[:, 5] * sy_c + h[:, 2] * sz
        hs = torch.stack((hs_x, hs_y, hs_z), dim=-1)
    else:
        hs = s

    s_dot_y = (s * y).sum(dim=-1, keepdim=True)
    s_dot_hs = (s * hs).sum(dim=-1, keepdim=True)
    y_norm = _safe_vec_norm(y)
    hs_norm = _safe_vec_norm(hs)
    g_norm = _safe_vec_norm(g)
    s_norm = s_sq.clamp_min(0.0).sqrt()

    eps_quad = (s_norm * hs_norm * 1e-8).clamp_min(1e-24)
    curv_ratio = torch.log((s_dot_y.abs() + eps_quad) / (s_dot_hs.abs() + eps_quad))
    eps_vec = (hs_norm * 1e-6).clamp_min(1e-18)
    ynorm_ratio = torch.log((y_norm + eps_vec) / (hs_norm + eps_vec))

    s_dot_g = (s * g).sum(dim=-1, keepdim=True)
    overshoot_denom = s_dot_y.abs() + (s_norm * g_norm * 1e-4).clamp_min(1e-24)
    overshoot = s_dot_g / overshoot_denom

    feats = torch.cat((f_y, soft_clip(curv_ratio), soft_clip(ynorm_ratio), soft_clip(overshoot)), dim=-1)
    return feats.masked_fill(~has_step, 0.0).to(dtype)


def _hessian_frame_channels(hessian6: torch.Tensor, pinned_mask: torch.Tensor) -> torch.Tensor:
    """Build 6 strictly O(N), scale-invariant unit-norm deviatoric 3x3 Hessian orientation channels.

    Encodes the exact current world-frame principal axes of ``H_ii`` (rotated ABD body axes ``a_1, a_2, a_3``,
    1D rod tangent ``t_i``, active contact normal ``n_i``, and stretch/shear frames) with zero frame-0 staleness.
    """
    dtype = hessian6.dtype
    h = hessian6.float()
    tr = ((h[:, 0] + h[:, 1] + h[:, 2]) / 3.0).clamp_min(1e-12)
    inv_tr = 1.0 / tr
    s2 = 1.4142135623730951
    dev = torch.stack(
        (
            h[:, 0] * inv_tr - 1.0,
            h[:, 1] * inv_tr - 1.0,
            h[:, 2] * inv_tr - 1.0,
            s2 * (h[:, 3] * inv_tr),
            s2 * (h[:, 4] * inv_tr),
            s2 * (h[:, 5] * inv_tr),
        ),
        dim=-1,
    )
    frob = dev.square().sum(dim=-1, keepdim=True).sqrt()
    unit = dev / (frob + 1e-4)
    return unit.masked_fill(pinned_mask, 0.0).to(dtype)


def _assemble_features(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    gradient_rms: torch.Tensor,
    update_scale: torch.Tensor,
    pinned_mask: torch.Tensor,
    latent: torch.Tensor | None,
    graph: MeshGraph,
    *,
    local_features: bool = True,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    interface_features: bool = False,
    secant_momentum: bool = False,
    hessian_frame: bool = False,
    lengths: torch.Tensor | None = None,
    node_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Build per-vertex features: 9 base + optional 12 local + optional 9 Hessian + optional 3 interface + latent."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    g_rms = gradient_rms.clamp_min(tiny)
    u_mean = update_scale.mean(dim=-1, keepdim=True).clamp_min(tiny)

    g_rel = raw_gradient / g_rms
    pg_rel = (prev_gradient / g_rms).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_rel = (prev_update / u_mean).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_scaled = (prev_update / update_scale).clamp(-_REL_CLAMP, _REL_CLAMP)

    parts = [torch.cat((soft_clip(g_rel), soft_clip(pg_rel), soft_clip(u_scaled)), dim=-1)]

    if local_features:
        g_sq = g_rel.square().mean(dim=-1, keepdim=True)
        local_rms_rel = graph.neighbor_mean(g_sq).clamp_min(0.0).sqrt().clamp_min(1e-6)

        g_norm = _safe_vec_norm(g_rel)
        pg_norm = _safe_vec_norm(pg_rel)
        u_norm = _safe_vec_norm(u_rel)
        dg_norm = _safe_vec_norm(g_rel - pg_rel)

        parts.append(
            torch.cat(
                (
                    soft_clip(g_rel / local_rms_rel),
                    soft_clip((pg_rel / local_rms_rel).clamp(-1e4, 1e4)),
                    soft_clip(torch.log(local_rms_rel)).masked_fill(pinned_mask, 0.0),
                    _safe_cosine(g_rel, pg_rel, g_norm, pg_norm),
                    _safe_cosine(g_rel, u_rel, g_norm, u_norm),
                    soft_clip(torch.log(dg_norm + 1e-6) - torch.log(g_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
                    soft_clip(torch.log(g_norm + 1e-6) - torch.log(pg_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
                    pinned_mask.to(raw_gradient.dtype),
                ),
                dim=-1,
            ),
        )

    p_newton, p_scale = None, None
    if interface_features and hessian_features == "none":
        raise ValueError("interface_features=True requires hessian_features in ('scalar', 'diag3x3')")
    if hessian_features != "none":
        if hessian6 is None:
            raise ValueError(f"hessian_features={hessian_features!r} requires hessian6")
        h_feats, p_newton, p_scale = _hessian_precond_channels(
            raw_gradient, hessian6, inertia_diag, pinned_mask, graph, hessian_features,
            lengths=lengths, node_ids=node_ids, interface_features=interface_features,
        )
        parts.append(h_feats)

    if secant_momentum:
        parts.append(
            _secant_channels(
                raw_gradient, prev_gradient, prev_update, hessian6, pinned_mask,
                lengths=lengths, node_ids=node_ids,
            ),
        )

    if hessian_frame:
        if hessian6 is None:
            raise ValueError("hessian_frame=True requires hessian6")
        parts.append(_hessian_frame_channels(hessian6, pinned_mask))

    if latent is not None:
        parts.append(latent.masked_fill(pinned_mask, 0.0))

    return torch.cat(parts, dim=-1), p_newton, p_scale


def multigrid_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    graph: MeshGraph,
    local_features: bool = True,
    latent_dim: int = LATENT_DIM,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    interface_features: bool = False,
    secant_momentum: bool = False,
    hessian_frame: bool = False,
    return_newton: bool = False,
):
    if gradient.shape[0] != 1:
        raise ValueError(f"multigrid_node_features requires batch size 1, got {gradient.shape[0]}")
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.detach().exp().clamp_min(tiny)
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    if latent_dim > 0:
        latent = (
            raw_gradient.new_zeros((raw_gradient.shape[1], latent_dim))
            if history.latent is None
            else history.latent[0]
        )
    else:
        latent = None
    features, p_newton, p_scale = _assemble_features(
        raw_gradient[0],
        prev_g[0],
        prev_u[0],
        gradient_rms[0],
        update_scale[0],
        pinned[:, None],
        latent,
        graph,
        local_features=local_features,
        hessian6=None if hessian6 is None else (hessian6[0] if hessian6.ndim == 3 else hessian6),
        inertia_diag=None if inertia_diag is None else (inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag),
        hessian_features=hessian_features,
        interface_features=interface_features,
        secant_momentum=secant_momentum,
        hessian_frame=hessian_frame,
    )
    if return_newton:
        return features[None], raw_gradient, p_newton, p_scale
    return features[None], raw_gradient


def packed_multigrid_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    local_features: bool = True,
    latent_dim: int = LATENT_DIM,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    interface_features: bool = False,
    secant_momentum: bool = False,
    hessian_frame: bool = False,
    return_newton: bool = False,
):
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    gradient_rms = _packed_gradient_rms(raw_gradient, pinned, lengths, node_ids)
    update_scale = history.log_scale.detach().exp().clamp_min(tiny).squeeze(1)[node_ids]
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    if latent_dim > 0:
        latent = (
            raw_gradient.new_zeros((raw_gradient.shape[0], latent_dim))
            if history.latent is None
            else history.latent
        )
    else:
        latent = None
    features, p_newton, p_scale = _assemble_features(
        raw_gradient,
        prev_g,
        prev_u,
        gradient_rms,
        update_scale,
        mask,
        latent,
        graph,
        local_features=local_features,
        hessian6=hessian6,
        inertia_diag=inertia_diag,
        hessian_features=hessian_features,
        interface_features=interface_features,
        secant_momentum=secant_momentum,
        hessian_frame=hessian_frame,
        lengths=lengths,
        node_ids=node_ids,
    )
    if return_newton:
        return features, raw_gradient, p_newton, p_scale
    return features, raw_gradient


def extract_features(
    network,
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    graph: MeshGraph,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Polymorphic single-graph feature extraction for flat and multigrid optimizers."""
    if getattr(network, "multigrid", False):
        return multigrid_node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            local_features=network.local_features,
            latent_dim=network.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=network.hessian_features,
            interface_features=getattr(network, "interface_features", False),
            secant_momentum=getattr(network, "secant_momentum", False),
            hessian_frame=getattr(network, "hessian_frame", False),
        )
    return node_features(gradient=gradient, history=history, pinned=pinned)


def extract_packed_features(
    network,
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    return_newton: bool = False,
):
    """Polymorphic packed-batch feature extraction for flat and multigrid optimizers."""
    if getattr(network, "multigrid", False):
        return packed_multigrid_node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            local_features=network.local_features,
            latent_dim=network.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=network.hessian_features,
            interface_features=getattr(network, "interface_features", False),
            secant_momentum=getattr(network, "secant_momentum", False),
            hessian_frame=getattr(network, "hessian_frame", False),
            return_newton=return_newton,
        )
    feats, raw = packed_node_features(
        gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids,
    )
    if return_newton:
        return feats, raw, None, None
    return feats, raw


__all__ = [
    "HESS_FRAME_DIM",
    "INTERFACE_DIM",
    "LATENT_DIM",
    "REGIME_DIM",
    "SECANT_DIM",
    "extract_features",
    "extract_packed_features",
    "multigrid_node_features",
    "packed_multigrid_node_features",
]
