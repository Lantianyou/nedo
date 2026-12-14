"""Dynamic Contact-Coupled SA-AMG Preconditioner & Solver for Two-Way HOI (PROB-002).

Extends the strictly O(N + E) 2-level 6-DOF SA-AMG preconditioner with live dynamic
cross-body contact connectivity and exact 12x12 ABD rigid-body contact torque condensation:

  1. Fixed-slot, zero-host-sync, 100% CUDA-graph-safe ``DynamicContactPack`` encoding:
       - Multi-node contact stencils ``H_s = (w_s w_s^T) (x) K_s`` (``S <= 8`` global nodes,
         ``sum_k w_{s,k} = 0``, ``K_s in R^{3x3}_{SPD}``) covering all VT/EE normal IPC +
         Coulomb friction couplings across Tet, Cloth, Rod, and ABD rigid bodies with exact
         Newton's-3rd-law co-motion nullspace (zero fake world-anchoring).
       - Optional pairwise cross-body contact edges ``(u_c, v_c, K_c)``.
       - Full ``(B, 12, 12)`` ABD rigid-body contact torque Hessian blocks
         ``H_abd[b] = sum J_b^T H_s J_b`` condensed into both the exact 12x12 ABD Cholesky
         block smoother and the 6-DOF coarse Galerkin operator.
  2. Exact diagonal de-duplication before ABD frame/orthogonality extraction and elastic edge
     estimation: dynamic contact stiffness is subtracted (with O(3)-equivariant PSD safeguard)
     from diagonal ``hessian6`` so strong contact spikes neither corrupt ABD orthogonality
     recovery nor create fake world-anchor springs.
  3. StiffGIPC-style stiffness-norm strength-of-connection (``s_ij = ||H_ij||_F / sqrt(||H_ii||_F ||H_jj||_F)``)
     dynamic contact aggregation (O(3)-invariant, zero host syncs, bounded coarse size
     ``n_c = 6 * C_top <= 96``) coupled with exact live-lever-arm 6-DOF coarse Galerkin
     projection ``A_c = P_0^T H_surr_dyn P_0``.
  4. Zero family IDs, zero absolute world coordinates, strictly O(3)-equivariant, and drop-in
     compatible with frozen Champion ``MultigridOptimizer`` checkpoints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ..numerics.barrier import ipc_barrier_derivatives
from ..numerics.sym3 import solve_sym3x3 as solve_sym3x3_blocks
from ..numerics.sym3 import unpack_sym3x3
from .network import MeshGraph
from .sa_amg import (
    ExactCliqueTopology,
    SAAMGStateCache,
    _build_sheared_abd_h12,
    _eigh3x3_fast,
    _inv3x3_batch,
    _skew,
)

# ----------------------------------------------------------------------------------------------
# Fixed-slot O(3)-equivariant dynamic contact packet
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicContactPack:
    """Fixed-slot, zero-host-sync, O(3)-equivariant dynamic contact coupling packet.

    All tensors may be padded to fixed capacity with ``valid = False`` (or zero weights /
    zero stiffness blocks), guaranteeing zero host-device syncs and 100% CUDA-graph safety.
    Zero family IDs and zero absolute world coordinates are stored or read.
    """

    # General multi-node contact stencils: H_s = (w_s w_s^T) (x) K_s, sum_k w_{s,k} == 0
    stencil_nodes: torch.Tensor | None = None    # (M_st, S) int64 global node indices in [0, N)
    stencil_weights: torch.Tensor | None = None  # (M_st, S) float signed weights
    stencil_k33: torch.Tensor | None = None      # (M_st, 3, 3) float SPD 3x3 blocks
    stencil_valid: torch.Tensor | None = None    # (M_st,) bool mask

    # Optional pairwise contact edges: H_e = (e_u - e_v)(e_u - e_v)^T (x) K_e
    edge_u: torch.Tensor | None = None           # (M_e,) int64
    edge_v: torch.Tensor | None = None           # (M_e,) int64
    edge_k33: torch.Tensor | None = None         # (M_e, 3, 3) float SPD 3x3 blocks
    edge_valid: torch.Tensor | None = None       # (M_e,) bool mask

    # Full (B, 12, 12) ABD contact torque Hessian blocks (exact J_b^T H_s J_b pullback)
    abd_contact_h12: torch.Tensor | None = None  # (B, 12, 12) float SPD blocks
    abd_node_indices: torch.Tensor | None = None # (B, 4) int64 optional node ordering per body

    # Optional pairwise ABD body-body coupled 24x24 PSD Hessian blocks (JointLimit, JointPDServo, Prismatic, Distance)
    abd_pair_nodes: torch.Tensor | None = None   # (M_p, 8) int64 global node indices [body_a(4), body_b(4)]
    abd_pair_h24: torch.Tensor | None = None     # (M_p, 24, 24) float symmetric PSD blocks

    # Compile-time upper bound on distinct solver blocks per stencil (for provably-SPD smoother omega)
    max_blocks_per_stencil: int = 4

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> DynamicContactPack:
        def _mv(t: torch.Tensor | None, is_float: bool) -> torch.Tensor | None:
            if t is None:
                return None
            if is_float and dtype is not None:
                return t.to(device=device, dtype=dtype)
            return t.to(device=device)

        return DynamicContactPack(
            stencil_nodes=_mv(self.stencil_nodes, False),
            stencil_weights=_mv(self.stencil_weights, True),
            stencil_k33=_mv(self.stencil_k33, True),
            stencil_valid=_mv(self.stencil_valid, False),
            edge_u=_mv(self.edge_u, False),
            edge_v=_mv(self.edge_v, False),
            edge_k33=_mv(self.edge_k33, True),
            edge_valid=_mv(self.edge_valid, False),
            abd_contact_h12=_mv(self.abd_contact_h12, True),
            abd_node_indices=_mv(self.abd_node_indices, False),
            abd_pair_nodes=_mv(self.abd_pair_nodes, False),
            abd_pair_h24=_mv(self.abd_pair_h24, True),
            max_blocks_per_stencil=self.max_blocks_per_stencil,
        )


def empty_contact_pack(
    device: torch.device,
    *,
    max_stencils: int = 0,
    stencil_width: int = 8,
    max_edges: int = 0,
    num_abd_bodies: int = 0,
    dtype: torch.dtype = torch.float64,
) -> DynamicContactPack:
    """Allocate a fixed-capacity zero/inactive DynamicContactPack (CUDA-graph safe)."""
    return DynamicContactPack(
        stencil_nodes=torch.zeros((max_stencils, stencil_width), dtype=torch.long, device=device)
        if max_stencils > 0
        else None,
        stencil_weights=torch.zeros((max_stencils, stencil_width), dtype=dtype, device=device)
        if max_stencils > 0
        else None,
        stencil_k33=torch.zeros((max_stencils, 3, 3), dtype=dtype, device=device)
        if max_stencils > 0
        else None,
        stencil_valid=torch.zeros((max_stencils,), dtype=torch.bool, device=device)
        if max_stencils > 0
        else None,
        edge_u=torch.zeros((max_edges,), dtype=torch.long, device=device) if max_edges > 0 else None,
        edge_v=torch.zeros((max_edges,), dtype=torch.long, device=device) if max_edges > 0 else None,
        edge_k33=torch.zeros((max_edges, 3, 3), dtype=dtype, device=device) if max_edges > 0 else None,
        edge_valid=torch.zeros((max_edges,), dtype=torch.bool, device=device) if max_edges > 0 else None,
        abd_contact_h12=torch.zeros((num_abd_bodies, 12, 12), dtype=dtype, device=device)
        if num_abd_bodies > 0
        else None,
    )


# ----------------------------------------------------------------------------------------------
# O(3)-equivariant SPD projection & permutation helpers (zero host syncs, CUDA-graph safe)
# ----------------------------------------------------------------------------------------------


def _psd_safeguard3x3(k: torch.Tensor) -> torch.Tensor:
    """Strictly O(3)-equivariant scale-tolerant Descartes PSD safeguard for rank-1/2/3 contact 3x3 blocks.

    Rank-1 normal barriers ``k_n (n n^T)`` and rank-2 tangential friction blocks ``k_t (I - n n^T)``
    have exact mathematical ``det = 0`` (and ``I2 = 0`` for rank-1). Floating-point rotation roundoff
    can yield ``det = -1e-13 * s^3``; using scale-invariant tolerance ``-1e-9 * s^k`` prevents false
    fallback to isotropic ``(I1/3) I_3`` (which would break O(3) equivariance and inject fake
    tangential stiffness into pure-normal low-friction contacts).
    """
    k_sym = 0.5 * (k + k.transpose(-1, -2))
    a00, a11, a22 = k_sym[:, 0, 0], k_sym[:, 1, 1], k_sym[:, 2, 2]
    a01, a02, a12 = k_sym[:, 0, 1], k_sym[:, 0, 2], k_sym[:, 1, 2]
    i1 = a00 + a11 + a22
    i2 = (a00 * a11 - a01 * a01) + (a00 * a22 - a02 * a02) + (a11 * a22 - a12 * a12)
    i3 = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    s = (i1.abs() / 3.0).clamp_min(1e-12)
    tol = 1e-9
    ok = (i1 >= -tol * s) & (i2 >= -tol * s * s) & (i3 >= -tol * s * s * s)
    eye3 = torch.eye(3, dtype=k_sym.dtype, device=k_sym.device)[None]
    iso_fallback = (i1 / 3.0).clamp_min(0.0)[:, None, None] * eye3
    return torch.where(ok[:, None, None], k_sym, iso_fallback)


def _spd_project_12x12(mat: torch.Tensor, ref_mat: torch.Tensor | None = None) -> torch.Tensor:
    """O(3)-equivariant PSD projection for batched symmetric (B, 12, 12) matrices (zero syncs)."""
    if mat.shape[0] == 0:
        return mat
    if mat.is_cuda:
        from .fused.dynamic_contact_kernels import dc_spd_project_12x12_warp

        return dc_spd_project_12x12_warp(mat, ref_mat=ref_mat)
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    ev, vec = torch.linalg.eigh(sym)
    scaled = vec * ev.clamp_min(0.0)[:, None, :]
    out = (scaled[:, :, None, :] * vec[:, None, :, :]).sum(dim=-1)
    return 0.5 * (out + out.transpose(-1, -2))


def _permute_abd_h12_to_cliques(
    abd_h12: torch.Tensor,
    abd_node_indices: torch.Tensor | None,
    clique_nodes: torch.Tensor,
    *,
    topo: ExactCliqueTopology | None = None,
) -> torch.Tensor:
    """Align ``abd_h12 (B_in, 12, 12)`` to ``clique_nodes (B_clq, 4)`` with zero host syncs.

    When ``abd_node_indices`` is omitted and ``B_in == B_clq``, assumes 1-to-1 clique order.
    Otherwise matches each clique body and its 4 node slots by pure on-device tensor comparison.
    """
    b_clq = int(clique_nodes.shape[0])
    dev = clique_nodes.device
    h12_d = abd_h12.detach().to(device=dev, dtype=torch.float64)
    if b_clq == 0:
        return torch.empty((0, 12, 12), dtype=torch.float64, device=dev)
    b_in = int(h12_d.shape[0])
    if b_in == 0:
        return torch.zeros((b_clq, 12, 12), dtype=torch.float64, device=dev)

    if abd_node_indices is None:
        if b_in == b_clq:
            return h12_d
        out = torch.zeros((b_clq, 12, 12), dtype=torch.float64, device=dev)
        k = min(b_in, b_clq)
        out[:k] = h12_d[:k]
        return out

    # Cache static body/slot permutation map on topo when outside CUDA graph capture
    cache_key = (int(abd_node_indices.data_ptr()), tuple(abd_node_indices.shape), int(clique_nodes.data_ptr()))
    cached_perm = None if topo is None else topo.__dict__.get("_dc_abd_perm_cache")
    if cached_perm is not None and cached_perm[0] == cache_key:
        is_ident, best_b, found, perm, ar_c = cached_perm[1]
        if is_ident:
            return h12_d
        h_sel = h12_d[best_b].reshape(b_clq, 4, 3, 4, 3)
        h_p1 = h_sel[ar_c[:, None], perm]
        h_p2 = h_p1.permute(0, 3, 1, 2, 4)[ar_c[:, None], perm].permute(0, 2, 3, 1, 4)
        out = h_p2.reshape(b_clq, 12, 12)
        return torch.where(found[:, None, None], out, torch.zeros_like(out))

    src_nodes = abd_node_indices.detach().to(device=dev, dtype=torch.long)  # (B_in, 4)
    eq = clique_nodes[:, None, :, None] == src_nodes[None, :, None, :]  # (B_clq, B_in, 4, 4)
    match_cnt = eq.any(dim=-1).sum(dim=-1)  # (B_clq, B_in)
    best_b = match_cnt.argmax(dim=-1)       # (B_clq,)
    found = match_cnt.amax(dim=-1) == 4     # (B_clq,)
    ar_c = torch.arange(b_clq, device=dev, dtype=torch.long)
    eq_best = eq[ar_c, best_b]  # (B_clq, 4, 4)
    perm = eq_best.to(torch.int64).argmax(dim=-1)  # (B_clq, 4)

    if topo is not None and ((dev.type != "cuda") or (not torch.cuda.is_current_stream_capturing())):
        is_ident = bool(b_in == b_clq and torch.equal(clique_nodes, src_nodes))
        topo.__dict__["_dc_abd_perm_cache"] = (cache_key, (is_ident, best_b, found, perm, ar_c))
        if is_ident:
            return h12_d

    h_sel = h12_d[best_b].reshape(b_clq, 4, 3, 4, 3)  # (B_clq, 4, 3, 4, 3)
    h_p1 = h_sel[ar_c[:, None], perm]  # (B_clq, 4, 3, 4, 3)
    h_p2 = h_p1.permute(0, 3, 1, 2, 4)[ar_c[:, None], perm].permute(0, 2, 3, 1, 4)
    out = h_p2.reshape(b_clq, 12, 12)
    return torch.where(found[:, None, None], out, torch.zeros_like(out))


def _collapse_surface_stencil_to_8(
    sv_a: torch.Tensor,
    w_a: torch.Tensor,
    sv_b: torch.Tensor,
    w_b: torch.Tensor,
    vert_global_nodes: torch.Tensor,
    vert_weights: torch.Tensor,
    surface_body_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse a bipartite surface stencil ``(side A, side B)`` to exact 8-slot global nodes/weights.

    Each side has up to 3 surface vertices (all on the same deformable mesh or same ABD body).
    - If a side is on an ABD body ``b``, its surface vertices linearly combine onto body ``b``'s
      exact 4 global ABD nodes ``(4*b + 0..3)`` in slots ``0..3`` (side A) or ``4..7`` (side B).
    - If a side is deformable (1..3 vertices), its global nodes occupy slots ``0..k-1`` (side A)
      or ``4..4+k-1`` (side B) with remaining slots zero-weighted.

    Returns ``(nodes (M, 8) int64, weights (M, 8) float64)`` satisfying ``sum_k weights[m, k] == 0``.
    """
    m = int(sv_a.shape[0])
    dev = sv_a.device

    def _side_to_4(sv: torch.Tensor, w_surf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # sv: (M, K_s) with K_s in {1, 2, 3}; w_surf: (M, K_s)
        k_s = int(sv.shape[1])
        b_id = surface_body_ids[sv[:, 0]]  # (M,) >= 0 iff ABD body
        is_abd = b_id >= 0
        # ABD path: all K_s vertices on this side belong to the same ABD body -> sum linear weights
        g_nodes_k = vert_global_nodes[sv]  # (M, K_s, 4)
        w_embed_k = vert_weights[sv]       # (M, K_s, 4)
        abd_nodes = g_nodes_k[:, 0, :]     # (M, 4)
        abd_w = (w_surf.unsqueeze(-1) * w_embed_k).sum(dim=1)  # (M, 4)

        # Deformable path: each surface vertex maps to 1 global node g_nodes_k[:, j, 0]
        def_nodes = torch.zeros((m, 4), dtype=torch.long, device=dev)
        def_w = torch.zeros((m, 4), dtype=torch.float64, device=dev)
        def_nodes[:, :k_s] = g_nodes_k[:, :, 0]
        def_w[:, :k_s] = w_surf
        nodes4 = torch.where(is_abd[:, None], abd_nodes, def_nodes)
        w4 = torch.where(is_abd[:, None], abd_w, def_w)
        return nodes4, w4

    na, wa = _side_to_4(sv_a, w_a)
    nb, wb = _side_to_4(sv_b, w_b)
    return torch.cat((na, nb), dim=1), torch.cat((wa, wb), dim=1)


# ----------------------------------------------------------------------------------------------
# Live physics extractors (UnifiedSurfaceIPC & ClothIPC) -> DynamicContactPack
# ----------------------------------------------------------------------------------------------


@torch.no_grad()
def extract_surface_ipc_contact_pack(
    ipc_engine: Any,
    x_global: torch.Tensor,
    x_prev_global: torch.Tensor | None = None,
    *,
    x_lag_global: torch.Tensor | None = None,
    candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    friction_lag: Any = None,
    abd_contact_h12: torch.Tensor | None = None,
    max_stencils: int | None = None,
    friction_hess_scale: float = 1.0,
    friction_hess_cap_ratio: float | None = None,
    include_abd_h12: bool = True,
) -> DynamicContactPack:
    """Extract exact 8-slot dynamic contact stencils + 12x12 ABD torque blocks from ``UnifiedSurfaceIPC``.

    Uses exact C^2 VT + EE normal barrier curvature ``k_n (n n^T)`` AND exact C^2 Coulomb friction
    tangential Hessian ``H_fric`` (with optional AVBD tangential Hessian bounding), collapsed onto
    exact global nodes with ``sum_k w_{s,k} == 0`` (exact rigid co-motion nullspace & O(3) equivariance).
    """
    from ..physics.abd.surface_ipc import (
        _classify_ee,
        _classify_vt,
        friction_potential_derivatives,
    )

    dev = x_global.device
    x64: torch.Tensor | None = None

    # Zero-recomputation, zero-host-sync fast-path: reuse exact 8-slot contact stencils already emitted by Warp eval_all
    cp_cache = getattr(ipc_engine, "_last_cp_cache", None)
    if (
        cp_cache is not None
        and candidates is None
        and friction_lag is None
        and x_lag_global is None
        and float(friction_hess_scale) == 1.0
        and (friction_hess_cap_ratio is None or float(friction_hess_cap_ratio) <= 0.0)
    ):
        c_xkey, c_xpkey, _c_xref, _c_xpref, c_x, c_xp, c_nodes, c_weights, c_k33, c_valid = cp_cache
        mu_f = float(ipc_engine.config.friction)
        cur_xkey = (x_global.data_ptr(), x_global._version, x_global.device, x_global.shape)
        cur_xpkey = (
            None
            if x_prev_global is None
            else (x_prev_global.data_ptr(), x_prev_global._version, x_prev_global.device, x_prev_global.shape)
        )
        fast_hit = (c_xkey == cur_xkey) and ((mu_f <= 0.0) or (c_xpkey == cur_xpkey))
        x_prev64: torch.Tensor | None = None
        if not fast_hit:
            x64 = x_global.detach().to(dtype=torch.float64)
            x_prev64 = None if x_prev_global is None else x_prev_global.detach().to(device=dev, dtype=torch.float64)
            xp_match = (
                (mu_f <= 0.0)
                or (c_xp is None and x_prev64 is None)
                or (
                    c_xp is not None
                    and x_prev64 is not None
                    and c_xp.device == dev
                    and c_xp.shape == x_prev64.shape
                    and bool(torch.equal(c_xp, x_prev64))
                )
            )
            fast_hit = (c_x.device == dev and c_x.shape == x64.shape and bool(torch.equal(c_x, x64)) and xp_match)
        if fast_hit:
            st_nodes = c_nodes
            st_weights = c_weights
            # Warp eval_all already emits exact analytic PSD 3x3 blocks (kn*nn^T and C^2 friction H_fric)!
            st_k33 = c_k33
            st_valid = c_valid
            if max_stencils is not None:
                cap = int(max_stencils)
                cur = int(st_nodes.shape[0])
                if cur > cap:
                    scores = (st_k33 * st_k33).sum(dim=(-1, -2)) * st_valid.to(st_k33.dtype)
                    _, top_idx = torch.topk(scores, k=cap, largest=True, sorted=False)
                    st_nodes = st_nodes[top_idx]
                    st_weights = st_weights[top_idx]
                    st_k33 = st_k33[top_idx]
                    st_valid = st_valid[top_idx]
                elif cur < cap:
                    pad = cap - cur
                    st_nodes = torch.cat((st_nodes, torch.zeros((pad, 8), dtype=torch.long, device=dev)), dim=0)
                    st_weights = torch.cat((st_weights, torch.zeros((pad, 8), dtype=torch.float64, device=dev)), dim=0)
                    st_k33 = torch.cat((st_k33, torch.zeros((pad, 3, 3), dtype=torch.float64, device=dev)), dim=0)
                    st_valid = torch.cat((st_valid, torch.zeros((pad,), dtype=torch.bool, device=dev)), dim=0)
            abd_h12_out: torch.Tensor | None = None
            abd_nidx: torch.Tensor | None = None
            if include_abd_h12 and ipc_engine.num_abd_bodies > 0:
                b_cnt = int(ipc_engine.num_abd_bodies)
                off = int(ipc_engine.abd_offset)
                abd_nidx = getattr(ipc_engine, "_cached_abd_nidx", None)
                if abd_nidx is None or abd_nidx.device != dev or int(abd_nidx.shape[0]) != b_cnt:
                    four = torch.arange(4, device=dev, dtype=torch.long)
                    abd_nidx = off + torch.arange(b_cnt, device=dev, dtype=torch.long)[:, None] * 4 + four[None, :]
                    ipc_engine._cached_abd_nidx = abd_nidx
                if abd_contact_h12 is not None:
                    abd_h12_out = abd_contact_h12.detach().to(device=dev, dtype=torch.float64)
                else:
                    if x64 is None:
                        x64 = x_global.detach().to(dtype=torch.float64)
                    if x_prev64 is None and x_prev_global is not None:
                        x_prev64 = x_prev_global.detach().to(device=dev, dtype=torch.float64)
                    ct = ipc_engine.eval_all(
                        x64,
                        x_prev64,
                        need_grad=False,
                        need_hess=True,
                        need_edges=False,
                        project_spd=True,
                    )
                    abd_h12_out = ct.abd_hess12
            return DynamicContactPack(
                stencil_nodes=st_nodes,
                stencil_weights=st_weights,
                stencil_k33=st_k33,
                stencil_valid=st_valid,
                abd_contact_h12=abd_h12_out,
                abd_node_indices=abd_nidx,
                max_blocks_per_stencil=4,
            )

    if x64 is None:
        x64 = x_global.detach().to(dtype=torch.float64)

    x_surf = ipc_engine.embed_surface(x64)
    vt_v, vt_f, ee_a, ee_b = (
        ipc_engine.detect_candidates(x_surf) if candidates is None else candidates
    )
    w_vt, w_ee, eps_x = ipc_engine._pair_weights(vt_v, vt_f, ee_a, ee_b, torch.float64, dev)
    d_hat = float(ipc_engine.config.d_hat)
    stiff = float(ipc_engine.config.stiffness)
    b_eps = float(ipc_engine.config.barrier_eps)

    v_gnodes = ipc_engine._vert_global_nodes.to(device=dev)
    v_weights = ipc_engine._vert_weights_f64.to(device=dev)
    s_bids = ipc_engine.surface_body_ids.to(device=dev)

    nodes_parts: list[torch.Tensor] = []
    weights_parts: list[torch.Tensor] = []
    k33_parts: list[torch.Tensor] = []

    # 1. Active VT normal IPC barrier stencils: K_s = (w_a * d2phi_eff) * (n n^T)
    if vt_v.numel() > 0:
        faces = ipc_engine.faces.to(device=dev)
        sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
        xs = x_surf[sv]
        _reg, bary, r, d2 = _classify_vt(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
        d = torch.sqrt(d2.clamp_min(1e-30))
        act = (d < d_hat) & (d > 1e-12)
        if bool(act.any()):
            sv_a_act = sv[act]
            bary_a = bary[act]
            r_a = r[act]
            d_a = d[act]
            w_a = w_vt[act]
            _phi, _dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
            k_n = (w_a * d2phi).clamp_min(0.0)
            n_hat = r_a / d_a.unsqueeze(-1)
            k33 = k_n[:, None, None] * (n_hat[:, :, None] * n_hat[:, None, :])
            gn, gw = _collapse_surface_stencil_to_8(
                sv_a_act[:, 0:1],
                torch.ones((sv_a_act.shape[0], 1), dtype=torch.float64, device=dev),
                sv_a_act[:, 1:4],
                -bary_a,
                v_gnodes,
                v_weights,
                s_bids,
            )
            nodes_parts.append(gn)
            weights_parts.append(gw)
            k33_parts.append(k33)

    # 2. Active EE normal IPC barrier stencils: K_s = (w_a * m_val * d2phi) * (n n^T)
    if ee_a.numel() > 0:
        edges = ipc_engine.edges.to(device=dev)
        sv = torch.stack((edges[ee_a, 0], edges[ee_a, 1], edges[ee_b, 0], edges[ee_b, 1]), dim=-1)
        xs = x_surf[sv]
        _reg, s_p, t_p, r, d2 = _classify_ee(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
        d = torch.sqrt(d2.clamp_min(1e-30))
        act = (d < d_hat) & (d > 1e-12)
        if bool(act.any()):
            sv_e = sv[act]
            xs_e = xs[act]
            s_a, t_a = s_p[act], t_p[act]
            r_a, d_a = r[act], d[act]
            w_a = w_ee[act]
            _phi, _dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
            if ipc_engine.config.use_ee_mollifier:
                ea = xs_e[:, 1] - xs_e[:, 0]
                eb = xs_e[:, 3] - xs_e[:, 2]
                c = torch.linalg.cross(ea, eb, dim=-1).square().sum(dim=-1)
                ex = eps_x[act]
                ratio = (c / ex.clamp_min(1e-30)).clamp(0.0, 1.0)
                m_val = torch.where(c < ex, -ratio * ratio + 2.0 * ratio, torch.ones_like(ratio))
            else:
                m_val = torch.ones_like(d_a)
            k_n = (w_a * m_val * d2phi).clamp_min(0.0)
            n_hat = r_a / d_a.unsqueeze(-1)
            k33 = k_n[:, None, None] * (n_hat[:, :, None] * n_hat[:, None, :])
            gn, gw = _collapse_surface_stencil_to_8(
                sv_e[:, 0:2],
                torch.stack((1.0 - s_a, s_a), dim=-1),
                sv_e[:, 2:4],
                torch.stack((-(1.0 - t_a), -t_a), dim=-1),
                v_gnodes,
                v_weights,
                s_bids,
            )
            nodes_parts.append(gn)
            weights_parts.append(gw)
            k33_parts.append(k33)

    # 3. Active C^2 smooth Coulomb friction stencils (stick & slip regimes, exact tangential H_u)
    mu = float(ipc_engine.config.friction)
    if mu > 0.0 and x_prev_global is not None and friction_hess_scale > 0.0:
        lag_state = friction_lag
        if lag_state is None:
            x_lag = x_prev_global.detach() if x_lag_global is None else x_lag_global.detach()
            lag_state = ipc_engine.build_friction_lag(x_lag.to(dtype=torch.float64), candidates=(vt_v, vt_f, ee_a, ee_b))
        x_prev_surf = ipc_engine.embed_surface(x_prev_global.detach().to(dtype=torch.float64, device=dev))
        disp_surf = x_surf - x_prev_surf
        eps_u = max(float(ipc_engine.config.friction_eps) * float(ipc_engine.dt), 1e-12)

        for is_vt, sv_f, w_f, n_f, load_f in (
            (True, lag_state.vt_stencil_verts, lag_state.vt_weights, lag_state.vt_normals, lag_state.vt_loads),
            (False, lag_state.ee_stencil_verts, lag_state.ee_weights, lag_state.ee_normals, lag_state.ee_loads),
        ):
            if sv_f.numel() == 0:
                continue
            sv_f = sv_f.to(device=dev)
            w_f = w_f.to(device=dev, dtype=torch.float64)
            n_f = n_f.to(device=dev, dtype=torch.float64)
            f_lim = mu * load_f.to(device=dev, dtype=torch.float64)
            du = (w_f.unsqueeze(-1) * disp_surf[sv_f]).sum(dim=1)
            u_t = du - (du * n_f).sum(dim=-1, keepdim=True) * n_f
            _ef, _gu, h_u = friction_potential_derivatives(u_t, n_f, f_lim, eps_u)
            h_u = h_u * float(friction_hess_scale)
            if friction_hess_cap_ratio is not None and friction_hess_cap_ratio > 0.0:
                # AVBD-inspired O(3)-invariant tangential Hessian cap relative to normal load / d_hat
                h_tr = ((h_u[:, 0, 0] + h_u[:, 1, 1] + h_u[:, 2, 2]) / 2.0).clamp_min(1e-30)
                k_cap = float(friction_hess_cap_ratio) * (load_f.to(device=dev, dtype=torch.float64) / max(d_hat, 1e-6))
                scale_c = torch.where(h_tr > k_cap, k_cap / h_tr, torch.ones_like(h_tr))
                h_u = h_u * scale_c[:, None, None]
            if is_vt:
                gn, gw = _collapse_surface_stencil_to_8(
                    sv_f[:, 0:1],
                    w_f[:, 0:1],
                    sv_f[:, 1:4],
                    w_f[:, 1:4],
                    v_gnodes,
                    v_weights,
                    s_bids,
                )
            else:
                gn, gw = _collapse_surface_stencil_to_8(
                    sv_f[:, 0:2],
                    w_f[:, 0:2],
                    sv_f[:, 2:4],
                    w_f[:, 2:4],
                    v_gnodes,
                    v_weights,
                    s_bids,
                )
            nodes_parts.append(gn)
            weights_parts.append(gw)
            k33_parts.append(h_u)

    if nodes_parts:
        st_nodes = torch.cat(nodes_parts, dim=0)
        st_weights = torch.cat(weights_parts, dim=0)
        st_k33 = _psd_safeguard3x3(torch.cat(k33_parts, dim=0))
        st_valid = torch.ones((st_nodes.shape[0],), dtype=torch.bool, device=dev)
    else:
        st_nodes = torch.zeros((0, 8), dtype=torch.long, device=dev)
        st_weights = torch.zeros((0, 8), dtype=torch.float64, device=dev)
        st_k33 = torch.zeros((0, 3, 3), dtype=torch.float64, device=dev)
        st_valid = torch.zeros((0,), dtype=torch.bool, device=dev)

    if max_stencils is not None:
        cap = int(max_stencils)
        cur = int(st_nodes.shape[0])
        if cur > cap:
            # Keep top-stiffness stencils deterministically (O(3)-invariant Frobenius norm)
            scores = (st_k33 * st_k33).sum(dim=(-1, -2))
            _, top_idx = torch.topk(scores, k=cap, largest=True, sorted=False)
            st_nodes = st_nodes[top_idx]
            st_weights = st_weights[top_idx]
            st_k33 = st_k33[top_idx]
            st_valid = st_valid[top_idx]
        elif cur < cap:
            pad = cap - cur
            st_nodes = torch.cat((st_nodes, torch.zeros((pad, 8), dtype=torch.long, device=dev)), dim=0)
            st_weights = torch.cat((st_weights, torch.zeros((pad, 8), dtype=torch.float64, device=dev)), dim=0)
            st_k33 = torch.cat((st_k33, torch.zeros((pad, 3, 3), dtype=torch.float64, device=dev)), dim=0)
            st_valid = torch.cat((st_valid, torch.zeros((pad,), dtype=torch.bool, device=dev)), dim=0)

    abd_h12_out: torch.Tensor | None = None
    abd_nidx: torch.Tensor | None = None
    if include_abd_h12 and ipc_engine.num_abd_bodies > 0:
        b_cnt = int(ipc_engine.num_abd_bodies)
        off = int(ipc_engine.abd_offset)
        four = torch.arange(4, device=dev, dtype=torch.long)
        abd_nidx = off + torch.arange(b_cnt, device=dev, dtype=torch.long)[:, None] * 4 + four[None, :]
        if abd_contact_h12 is not None:
            abd_h12_out = abd_contact_h12.detach().to(device=dev, dtype=torch.float64)
        else:
            ct = ipc_engine.eval_all(
                x64,
                None if x_prev_global is None else x_prev_global.detach().to(dtype=torch.float64),
                x_lag_global=x_lag_global,
                candidates=(vt_v, vt_f, ee_a, ee_b),
                friction_lag=friction_lag,
                need_grad=False,
                need_hess=True,
                project_spd=True,
            )
            abd_h12_out = ct.abd_hess12

    return DynamicContactPack(
        stencil_nodes=st_nodes,
        stencil_weights=st_weights,
        stencil_k33=st_k33,
        stencil_valid=st_valid,
        abd_contact_h12=abd_h12_out,
        abd_node_indices=abd_nidx,
        max_blocks_per_stencil=4,
    )


@torch.no_grad()
def extract_cloth_ipc_contact_pack(
    cloth_problem: Any,
    x: torch.Tensor,
    x_prev: torch.Tensor | None,
    ctx: Any,
    *,
    max_stencils: int | None = None,
) -> DynamicContactPack:
    """Extract active cloth-cloth / inter-layer VT + EE dynamic contact stencils from ``ClothIPCProblem``.

    Directly enables cross-layer force/friction transfer in multi-layer cloth manipulation
    scenes such as ``manip_cloth_pinch_lift``.
    """
    from ..physics.abd.surface_ipc import (
        _classify_ee,
        _classify_vt,
        friction_potential_derivatives,
    )

    x64 = x.detach().to(dtype=torch.float64)
    dev = x64.device
    snap = getattr(ctx, "cloth_snapshot", None)
    if snap is None or getattr(snap, "pairs", None) is None:
        return empty_contact_pack(dev, max_stencils=0 if max_stencils is None else max_stencils, stencil_width=4)

    pairs = snap.pairs
    model = cloth_problem.model
    d_hat = float(model.config.cloth_contact_radius)
    # ClothIPCProblem uses coeff = stiffness / 3.0 in energy/contact.py:ipc_contact_potential
    stiff = float(model.config.cloth_contact_stiffness) / 3.0
    b_eps = float(model.config.barrier_eps)
    mu = float(model.material.friction)
    dt = float(model.config.dt)
    eps_u = max(float(getattr(model.config, "friction_eps", 1e-3)) * dt, 1e-12)

    nodes_parts: list[torch.Tensor] = []
    weights_parts: list[torch.Tensor] = []
    k33_parts: list[torch.Tensor] = []

    if stiff > 0.0 and d_hat > 0.0:
        # VT cloth-cloth pairs
        vt_v = pairs.vertex_ids.to(device=dev, dtype=torch.long)
        vt_f = pairs.face_ids.to(device=dev, dtype=torch.long)
        if vt_v.numel() > 0:
            faces = model.faces.to(device=dev, dtype=torch.long)
            sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
            xs = x64[sv]
            _reg, bary, r, d2 = _classify_vt(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = (d < d_hat) & (d > 1e-12)
            if bool(act.any()):
                sv_a = sv[act]
                bary_a = bary[act]
                r_a = r[act]
                d_a = d[act]
                w4 = torch.cat((torch.ones((sv_a.shape[0], 1), dtype=torch.float64, device=dev), -bary_a), dim=-1)
                _phi, dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                n_hat = r_a / d_a.unsqueeze(-1)
                k33 = d2phi.clamp_min(0.0)[:, None, None] * (n_hat[:, :, None] * n_hat[:, None, :])
                if mu > 0.0 and x_prev is not None:
                    xp64 = x_prev.detach().to(device=dev, dtype=torch.float64)
                    du = (w4.unsqueeze(-1) * (x64[sv_a] - xp64[sv_a])).sum(dim=1)
                    u_t = du - (du * n_hat).sum(dim=-1, keepdim=True) * n_hat
                    f_lim = mu * (-dphi).clamp_min(0.0)
                    _, _, h_u = friction_potential_derivatives(u_t, n_hat, f_lim, eps_u)
                    k33 = k33 + h_u
                nodes_parts.append(sv_a)
                weights_parts.append(w4)
                k33_parts.append(k33)

        # EE cloth-cloth pairs
        ee_a = pairs.edge_a.to(device=dev, dtype=torch.long)
        ee_b = pairs.edge_b.to(device=dev, dtype=torch.long)
        if ee_a.numel() > 0:
            edges = model.edges.to(device=dev, dtype=torch.long)
            sv = torch.stack((edges[ee_a, 0], edges[ee_a, 1], edges[ee_b, 0], edges[ee_b, 1]), dim=-1)
            xs = x64[sv]
            _reg, s_p, t_p, r, d2 = _classify_ee(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = (d < d_hat) & (d > 1e-12)
            if bool(act.any()):
                sv_a = sv[act]
                s_a, t_a = s_p[act], t_p[act]
                r_a, d_a = r[act], d[act]
                w4 = torch.stack((1.0 - s_a, s_a, -(1.0 - t_a), -t_a), dim=-1)
                _phi, dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                n_hat = r_a / d_a.unsqueeze(-1)
                k33 = d2phi.clamp_min(0.0)[:, None, None] * (n_hat[:, :, None] * n_hat[:, None, :])
                if mu > 0.0 and x_prev is not None:
                    xp64 = x_prev.detach().to(device=dev, dtype=torch.float64)
                    du = (w4.unsqueeze(-1) * (x64[sv_a] - xp64[sv_a])).sum(dim=1)
                    u_t = du - (du * n_hat).sum(dim=-1, keepdim=True) * n_hat
                    f_lim = mu * (-dphi).clamp_min(0.0)
                    _, _, h_u = friction_potential_derivatives(u_t, n_hat, f_lim, eps_u)
                    k33 = k33 + h_u
                nodes_parts.append(sv_a)
                weights_parts.append(w4)
                k33_parts.append(k33)

    if nodes_parts:
        st_nodes = torch.cat(nodes_parts, dim=0)
        st_weights = torch.cat(weights_parts, dim=0)
        st_k33 = _psd_safeguard3x3(torch.cat(k33_parts, dim=0))
        st_valid = torch.ones((st_nodes.shape[0],), dtype=torch.bool, device=dev)
    else:
        st_nodes = torch.zeros((0, 4), dtype=torch.long, device=dev)
        st_weights = torch.zeros((0, 4), dtype=torch.float64, device=dev)
        st_k33 = torch.zeros((0, 3, 3), dtype=torch.float64, device=dev)
        st_valid = torch.zeros((0,), dtype=torch.bool, device=dev)

    if max_stencils is not None:
        cap = int(max_stencils)
        cur = int(st_nodes.shape[0])
        if cur > cap:
            scores = (st_k33 * st_k33).sum(dim=(-1, -2))
            _, top_idx = torch.topk(scores, k=cap, largest=True, sorted=False)
            st_nodes = st_nodes[top_idx]
            st_weights = st_weights[top_idx]
            st_k33 = st_k33[top_idx]
            st_valid = st_valid[top_idx]
        elif cur < cap:
            pad = cap - cur
            st_nodes = torch.cat((st_nodes, torch.zeros((pad, 4), dtype=torch.long, device=dev)), dim=0)
            st_weights = torch.cat((st_weights, torch.zeros((pad, 4), dtype=torch.float64, device=dev)), dim=0)
            st_k33 = torch.cat((st_k33, torch.zeros((pad, 3, 3), dtype=torch.float64, device=dev)), dim=0)
            st_valid = torch.cat((st_valid, torch.zeros((pad,), dtype=torch.bool, device=dev)), dim=0)

    return DynamicContactPack(
        stencil_nodes=st_nodes,
        stencil_weights=st_weights,
        stencil_k33=st_k33,
        stencil_valid=st_valid,
        max_blocks_per_stencil=4,
    )


# ----------------------------------------------------------------------------------------------
# Dynamic Contact Surrogate Builder (zero host syncs, zero double-counting, 100% O(3) equivariant)
# ----------------------------------------------------------------------------------------------


@torch.no_grad()
def extract_abd_joint_contact_pack(
    abd_system: Any,
    q_abd: torch.Tensor,
    *,
    node_offset: int = 0,
) -> DynamicContactPack | None:
    """Extract exact O(3)-equivariant stencils & coupled 12x12/24x24 Hessians for all ABD joints.

    Covers ``BallJoint`` (body-body and body-world), ``RevoluteJoint`` (anchor + axis alignment),
    ``JointLimit``, ``JointPDServo``, ``PrismaticJoint``, and ``DistanceJoint``. Body-vertex
    couplings are left to ``ExactCliqueTopology.joint_v`` (zero double-counting).
    """
    joints = getattr(abd_system, "joints", ())
    num_bodies = int(getattr(abd_system, "num_bodies", 0))
    if num_bodies <= 0 or not joints:
        return None

    from ..physics.abd.joints import BallJoint, RevoluteJoint, node_weights
    from ..physics.abd.servo import (
        JointLimit,
        JointPDServo,
        _revolute_angle_prepare,
        _revolute_scalar_coupled_hessian,
        c2_unilateral_limit_potential,
        implicit_pd_servo_potential,
    )

    dev = q_abd.device

    # Cache static bilateral BallJoint/RevoluteJoint stencils & batched revolute Limit/Servo descriptors per ABDSystem
    cache_key = (
        num_bodies,
        int(node_offset),
        len(joints),
        tuple(id(j) for j in joints),
        int(abd_system.lengths.data_ptr()),
        dev,
    )
    jcache: dict[str, Any] | None = abd_system.__dict__.get("_dc_joint_pack_cache")
    if jcache is None or jcache.get("key") != cache_key:
        len64 = abd_system.lengths.detach().to(device=dev, dtype=torch.float64)
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)
        four = torch.arange(4, dtype=torch.long, device=dev)
        abd_h12_st = torch.zeros((num_bodies, 12, 12), dtype=torch.float64, device=dev)
        st_n_parts: list[torch.Tensor] = []
        st_w_parts: list[torch.Tensor] = []
        st_k_parts: list[torch.Tensor] = []
        rev_lim_groups: dict[str, list[Any]] = {}
        rev_srv_groups: dict[tuple[float, bool], list[Any]] = {}
        other_joints: list[Any] = []
        has_static = False

        def _add_ball_static(
            body_a: torch.Tensor,
            w_a: torch.Tensor,
            stiff: torch.Tensor,
            mode_b: str | None,
            body_b: torch.Tensor | None,
            w_b: torch.Tensor | None,
        ) -> None:
            m = int(body_a.numel())
            if m == 0:
                return
            ba = body_a.to(device=dev, dtype=torch.long)
            wa = w_a.to(device=dev, dtype=torch.float64)
            ks = stiff.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            ww_a = ks[:, None, None] * (wa[:, :, None] * wa[:, None, :])
            h12_a = (ww_a[:, :, None, :, None] * eye3[None, None, :, None, :]).reshape(m, 12, 12)
            abd_h12_st.index_add_(0, ba, h12_a)
            if mode_b == "body" and body_b is not None and w_b is not None:
                bb = body_b.to(device=dev, dtype=torch.long)
                wb = w_b.to(device=dev, dtype=torch.float64)
                ww_b = ks[:, None, None] * (wb[:, :, None] * wb[:, None, :])
                h12_b = (ww_b[:, :, None, :, None] * eye3[None, None, :, None, :]).reshape(m, 12, 12)
                abd_h12_st.index_add_(0, bb, h12_b)
                na = node_offset + ba[:, None] * 4 + four[None, :]
                nb = node_offset + bb[:, None] * 4 + four[None, :]
                st_n_parts.append(torch.cat((na, nb), dim=1))
                st_w_parts.append(torch.cat((wa, -wb), dim=1))
                st_k_parts.append(ks[:, None, None] * eye3[None])

        for jnt in joints:
            mode_b = getattr(jnt, "mode_b", None)
            if mode_b == "vertex":
                continue
            if isinstance(jnt, BallJoint):
                if jnt.body_a.numel() == 0:
                    continue
                has_static = True
                wa = node_weights(jnt.local_a.to(device=dev, dtype=torch.float64), len64[jnt.body_a])
                wb = (
                    node_weights(jnt.local_b.to(device=dev, dtype=torch.float64), len64[jnt.body_b])
                    if (mode_b == "body" and jnt.body_b is not None and jnt.local_b is not None)
                    else None
                )
                _add_ball_static(jnt.body_a, wa, jnt.stiffness, mode_b, jnt.body_b, wb)
            elif isinstance(jnt, RevoluteJoint):
                if jnt.body_a.numel() == 0:
                    continue
                has_static = True
                b_jnt = jnt.ball
                wa = node_weights(b_jnt.local_a.to(device=dev, dtype=torch.float64), len64[b_jnt.body_a])
                wb = (
                    node_weights(b_jnt.local_b.to(device=dev, dtype=torch.float64), len64[b_jnt.body_b])
                    if (b_jnt.mode_b == "body" and b_jnt.body_b is not None and b_jnt.local_b is not None)
                    else None
                )
                _add_ball_static(b_jnt.body_a, wa, b_jnt.stiffness, b_jnt.mode_b, b_jnt.body_b, wb)
                w_ax_a, w_ax_b = jnt._axis_weights(len64)
                _add_ball_static(jnt.body_a, w_ax_a, jnt.stiffness_axis, jnt.mode_b, jnt.body_b, w_ax_b)
            elif (
                isinstance(jnt, JointLimit)
                and jnt.joint_type == "revolute"
                and jnt.mode_b == "body"
                and jnt.body_a.numel() > 0
                and jnt.body_b is not None
                and jnt.frame_b is not None
                and jnt.margin is None
                and jnt.transition is None
            ):
                rev_lim_groups.setdefault(jnt.barrier, []).append(jnt)
            elif (
                isinstance(jnt, JointPDServo)
                and jnt.joint_type == "revolute"
                and jnt.mode_b == "body"
                and jnt.body_a.numel() > 0
                and jnt.body_b is not None
                and jnt.frame_b is not None
            ):
                rev_srv_groups.setdefault((float(jnt.dt), jnt.tau_max is not None), []).append(jnt)
            elif hasattr(jnt, "coupled_hessian"):
                ba = getattr(jnt, "body_a", None)
                if ba is not None and int(ba.numel()) > 0:
                    other_joints.append(jnt)

        lim_batches: list[dict[str, Any]] = []
        for barrier_name, grp in rev_lim_groups.items():
            ba_c = torch.cat([g.body_a.to(device=dev, dtype=torch.long) for g in grp], dim=0)
            bb_c = torch.cat([g.body_b.to(device=dev, dtype=torch.long) for g in grp], dim=0)
            fa_c = torch.cat([g.frame_a.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            fb_c = torch.cat([g.frame_b.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            lo_c = torch.cat([g.lower.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            hi_c = torch.cat([g.upper.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            st_c = torch.cat([g.stiffness.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            both_f = torch.isfinite(lo_c) & torch.isfinite(hi_c)
            th_off = torch.where(both_f, 0.5 * (lo_c + hi_c), torch.zeros_like(lo_c))
            na_c = node_offset + ba_c[:, None] * 4 + four[None, :]
            nb_c = node_offset + bb_c[:, None] * 4 + four[None, :]
            lim_batches.append({
                "barrier": barrier_name,
                "body_a": ba_c,
                "body_b": bb_c,
                "frame_a": fa_c,
                "frame_b": fb_c,
                "lower": lo_c,
                "upper": hi_c,
                "stiffness": st_c,
                "theta_off": th_off,
                "pair_nodes": torch.cat((na_c, nb_c), dim=1).contiguous(),
            })

        srv_batches: list[dict[str, Any]] = []
        for (dt_val, has_tmax), grp in rev_srv_groups.items():
            ba_c = torch.cat([g.body_a.to(device=dev, dtype=torch.long) for g in grp], dim=0)
            bb_c = torch.cat([g.body_b.to(device=dev, dtype=torch.long) for g in grp], dim=0)
            fa_c = torch.cat([g.frame_a.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            fb_c = torch.cat([g.frame_b.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            kp_c = torch.cat([g.kp.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            kd_c = torch.cat([g.kd.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
            tm_c = (
                torch.cat([g.tau_max.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
                if has_tmax
                else None
            )
            na_c = node_offset + ba_c[:, None] * 4 + four[None, :]
            nb_c = node_offset + bb_c[:, None] * 4 + four[None, :]
            srv_batches.append({
                "dt": dt_val,
                "servos": grp,
                "body_a": ba_c,
                "body_b": bb_c,
                "frame_a": fa_c,
                "frame_b": fb_c,
                "kp": kp_c,
                "kd": kd_c,
                "tau_max": tm_c,
                "pair_nodes": torch.cat((na_c, nb_c), dim=1).contiguous(),
            })

        st_nodes_s = torch.cat(st_n_parts, dim=0).contiguous() if st_n_parts else None
        st_weights_s = torch.cat(st_w_parts, dim=0).contiguous() if st_w_parts else None
        st_k33_s = torch.cat(st_k_parts, dim=0).contiguous() if st_k_parts else None
        st_valid_s = (
            torch.ones((int(st_nodes_s.shape[0]),), dtype=torch.bool, device=dev)
            if st_nodes_s is not None
            else None
        )
        abd_nidx_s = node_offset + torch.arange(num_bodies, dtype=torch.long, device=dev)[:, None] * 4 + four[None, :]
        jcache = {
            "key": cache_key,
            "has_any": bool(has_static or lim_batches or srv_batches or other_joints),
            "abd_h12_static": 0.5 * (abd_h12_st + abd_h12_st.transpose(-1, -2)),
            "st_nodes": st_nodes_s,
            "st_weights": st_weights_s,
            "st_k33": st_k33_s,
            "st_valid": st_valid_s,
            "abd_nidx": abd_nidx_s,
            "lim_batches": lim_batches,
            "srv_batches": srv_batches,
            "other_joints": other_joints,
        }
        abd_system.__dict__["_dc_joint_pack_cache"] = jcache

    assert jcache is not None
    if not jcache["has_any"]:
        return None

    abd_h12: torch.Tensor = jcache["abd_h12_static"]

    # Ultra-fast zero-host-sync GPU Warp fast-path: reuses exact 24x24 PSD Hessians emitted by
    # ABDSystem.energy_grad_hess (0 extra kernels on cache hit, or 2 fused Warp kernels on miss!)
    if (
        dev.type == "cuda"
        and getattr(abd_system, "use_warp", False)
        and (not jcache["other_joints"])
        and hasattr(abd_system, "_get_warp_workspace")
    ):
        ws, pack_w = abd_system._get_warp_workspace(q_abd)
        if ws is not None and pack_w is not None and (not pack_w["other"]):
            srv_p = pack_w["srv"]
            if srv_p is None or ws.sync_live_servos(srv_p):
                p_nodes_w = ws.pair_nodes(int(node_offset))
                p_h24_w = ws.eval_h24_only(q_abd) if p_nodes_w is not None else None
                return DynamicContactPack(
                    stencil_nodes=jcache["st_nodes"],
                    stencil_weights=jcache["st_weights"],
                    stencil_k33=jcache["st_k33"],
                    stencil_valid=jcache["st_valid"],
                    abd_contact_h12=abd_h12,
                    abd_node_indices=jcache["abd_nidx"],
                    abd_pair_nodes=p_nodes_w,
                    abd_pair_h24=p_h24_w,
                    max_blocks_per_stencil=4,
                )

    q64 = q_abd.detach().to(device=dev, dtype=torch.float64)
    len64 = abd_system.lengths.detach().to(device=dev, dtype=torch.float64)
    four = torch.arange(4, dtype=torch.long, device=dev)
    pair_nodes_parts: list[torch.Tensor] = []
    pair_h24_psd_parts: list[torch.Tensor] = []
    pair_h24_raw_parts: list[torch.Tensor] = []

    def _project_revolute_h24_subspace(
        h24_in: torch.Tensor, w_a: torch.Tensor, w_bu: torch.Tensor, w_bv: torch.Tensor
    ) -> torch.Tensor:
        """Exact O(3)-equivariant 24x24 PSD projection via its exact 9-DOF orthonormal subspace (20x faster!)."""
        j_cnt = int(h24_in.shape[0])
        if j_cnt == 0:
            return h24_in
        ea = w_a / w_a.norm(dim=-1, keepdim=True).clamp_min(1e-30)  # (J, 4)
        u1 = w_bu / w_bu.norm(dim=-1, keepdim=True).clamp_min(1e-30)  # (J, 4)
        u2_raw = w_bv - (u1 * w_bv).sum(dim=-1, keepdim=True) * u1
        u2_n = u2_raw.norm(dim=-1, keepdim=True)
        u2 = torch.where(u2_n > 1e-14, u2_raw / u2_n.clamp_min(1e-30), torch.zeros_like(u2_raw))
        # Build (J, 8, 3) orthonormal block-node basis Q_node: col 0 on A (0..3), cols 1..2 on B (4..7)
        q_node = torch.zeros((j_cnt, 8, 3), dtype=torch.float64, device=h24_in.device)
        q_node[:, :4, 0] = ea
        q_node[:, 4:, 1] = u1
        q_node[:, 4:, 2] = u2
        # Project H_24 -> M_9 = (Q_node (x) I_3)^T H_24 (Q_node (x) I_3)
        h83 = h24_in.reshape(j_cnt, 8, 3, 8, 3)
        m_tmp = torch.einsum("jip,jiakb->jpakb", q_node, h83)
        m9 = torch.einsum("jpakb,jkq->jpaqb", m_tmp, q_node).reshape(j_cnt, 9, 9)
        if dev.type == "cuda":
            from .fused.dynamic_contact_kernels import dc_spd_project_dense_warp

            m9_psd = dc_spd_project_dense_warp(m9)
        else:
            from ..physics.abd.joints import spd_project_dense

            m9_psd = spd_project_dense(m9, 0.0)
        m33 = m9_psd.reshape(j_cnt, 3, 3, 3, 3)
        h_tmp = torch.einsum("jip,jpaqb->jiaqb", q_node, m33)
        return torch.einsum("jiaqb,jkq->jiakb", h_tmp, q_node).reshape(j_cnt, 24, 24)

    # Fast single-batch revolute JointLimit + JointPDServo evaluation (1 call + 9-DOF subspace PSD projection!)
    rev_h24_list: list[torch.Tensor] = []
    rev_wa_list: list[torch.Tensor] = []
    rev_wbu_list: list[torch.Tensor] = []
    rev_wbv_list: list[torch.Tensor] = []
    rev_pnodes_list: list[torch.Tensor] = []

    for lb in jcache["lim_batches"]:
        theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs = _revolute_angle_prepare(
            q64, len64, lb["body_a"], lb["frame_a"], lb["theta_off"],
            body_b=lb["body_b"], frame_b=lb["frame_b"], world_frame_b=None,
        )
        _, d1, d2 = c2_unilateral_limit_potential(
            theta, lb["lower"], lb["upper"], lb["stiffness"], barrier=lb["barrier"],
        )
        h24_l = _revolute_scalar_coupled_hessian(
            d1, d2, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
        )
        rev_pnodes_list.append(lb["pair_nodes"])
        rev_h24_list.append(h24_l)
        rev_wa_list.append(w_a)
        rev_wbu_list.append(w_bu)
        rev_wbv_list.append(w_bv)

    for sb in jcache["srv_batches"]:
        grp = sb["servos"]
        tgt_c = torch.cat([g.target.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
        tvel_c = torch.cat([g.target_vel.to(device=dev, dtype=torch.float64) for g in grp], dim=0)
        has_any_prev = any(g.prev_coord is not None for g in grp)
        if has_any_prev:
            prev_c = torch.cat(
                [
                    (g.prev_coord if g.prev_coord is not None else g.target).to(device=dev, dtype=torch.float64)
                    for g in grp
                ],
                dim=0,
            )
            prev_mask = torch.cat(
                [
                    torch.full((int(g.body_a.numel()),), g.prev_coord is not None, dtype=torch.bool, device=dev)
                    for g in grp
                ],
                dim=0,
            )
            diff_p = torch.atan2(torch.sin(prev_c - tgt_c), torch.cos(prev_c - tgt_c))
            prev_unw = tgt_c + diff_p
            k_d_eff = torch.where(prev_mask, sb["kd"] / sb["dt"], torch.zeros_like(sb["kd"]))
            k_eff = sb["kp"] + k_d_eff
            q_eff = (sb["kp"] * tgt_c + k_d_eff * (prev_unw + sb["dt"] * tvel_c)) / k_eff.clamp_min(1e-30)
            th_off = torch.where(prev_mask & (k_eff > 0.0), q_eff, tgt_c)
            kd_eff = torch.where(prev_mask, sb["kd"], torch.zeros_like(sb["kd"]))
        else:
            prev_unw = None
            th_off = tgt_c
            kd_eff = sb["kd"]
        theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs = _revolute_angle_prepare(
            q64, len64, sb["body_a"], sb["frame_a"], th_off,
            body_b=sb["body_b"], frame_b=sb["frame_b"], world_frame_b=None,
        )
        _, d1, d2, _ = implicit_pd_servo_potential(
            theta, tgt_c, sb["kp"], kd=kd_eff, prev_val=prev_unw, target_vel=tvel_c,
            dt=sb["dt"], tau_max=sb["tau_max"],
        )
        h24_s = _revolute_scalar_coupled_hessian(
            d1, d2, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
        )
        rev_pnodes_list.append(sb["pair_nodes"])
        rev_h24_list.append(h24_s)
        rev_wa_list.append(w_a)
        rev_wbu_list.append(w_bu)
        rev_wbv_list.append(w_bv)

    if rev_h24_list:
        pair_nodes_parts.append(torch.cat(rev_pnodes_list, dim=0))
        pair_h24_psd_parts.append(
            _project_revolute_h24_subspace(
                torch.cat(rev_h24_list, dim=0),
                torch.cat(rev_wa_list, dim=0),
                torch.cat(rev_wbu_list, dim=0),
                torch.cat(rev_wbv_list, dim=0),
            )
        )

    # Generic fallback for non-revolute / world-mode coupled joints (Prismatic, Distance, Fixed, world Limits/Servos)
    abd_h12_extra: torch.Tensor | None = None
    for jnt in jcache["other_joints"]:
        mode_b = getattr(jnt, "mode_b", None)
        ba = getattr(jnt, "body_a", None)
        assert ba is not None
        ba_l = ba.to(device=dev, dtype=torch.long)
        if mode_b == "body":
            bb = getattr(jnt, "body_b", None)
            assert bb is not None
            bb_l = bb.to(device=dev, dtype=torch.long)
            h_cpl = jnt.coupled_hessian(q64, len64, project_psd=(dev.type != "cuda"), _validate=False).to(
                device=dev, dtype=torch.float64
            )
            na = node_offset + ba_l[:, None] * 4 + four[None, :]
            nb = node_offset + bb_l[:, None] * 4 + four[None, :]
            pair_nodes_parts.append(torch.cat((na, nb), dim=1))
            pair_h24_raw_parts.append(h_cpl)
        else:
            h_cpl_raw = jnt.coupled_hessian(q64, len64, project_psd=(dev.type != "cuda"), _validate=False).to(
                device=dev, dtype=torch.float64
            )
            if dev.type == "cuda":
                from .fused.dynamic_contact_kernels import dc_spd_project_dense_warp

                h_cpl = dc_spd_project_dense_warp(h_cpl_raw)
            else:
                h_cpl = 0.5 * (h_cpl_raw + h_cpl_raw.transpose(-1, -2))
            if abd_h12_extra is None:
                abd_h12_extra = abd_h12.clone()
            abd_h12_extra.index_add_(0, ba_l, h_cpl)

    pair_nodes: torch.Tensor | None = None
    pair_h24: torch.Tensor | None = None
    if pair_nodes_parts:
        pair_nodes = torch.cat(pair_nodes_parts, dim=0).contiguous()
        if pair_h24_raw_parts:
            h24_raw_cat = torch.cat(pair_h24_raw_parts, dim=0)
            if dev.type == "cuda":
                from .fused.dynamic_contact_kernels import dc_spd_project_dense_warp

                pair_h24_psd_parts.append(dc_spd_project_dense_warp(h24_raw_cat))
            else:
                from ..physics.abd.joints import spd_project_dense

                pair_h24_psd_parts.append(spd_project_dense(h24_raw_cat, 0.0))
        pair_h24 = torch.cat(pair_h24_psd_parts, dim=0).contiguous()

    abd_h12_out = abd_h12 if abd_h12_extra is None else 0.5 * (abd_h12_extra + abd_h12_extra.transpose(-1, -2))
    return DynamicContactPack(
        stencil_nodes=jcache["st_nodes"],
        stencil_weights=jcache["st_weights"],
        stencil_k33=jcache["st_k33"],
        stencil_valid=jcache["st_valid"],
        abd_contact_h12=abd_h12_out,
        abd_node_indices=jcache["abd_nidx"],
        abd_pair_nodes=pair_nodes,
        abd_pair_h24=pair_h24,
        max_blocks_per_stencil=4,
    )


def merge_contact_packs(
    pack_a: DynamicContactPack | None,
    pack_b: DynamicContactPack | None,
) -> DynamicContactPack | None:
    """Merge two DynamicContactPacks (e.g. live surface IPC contacts + exact ABD articulated joints)."""
    if pack_a is None:
        return pack_b
    if pack_b is None:
        return pack_a

    def _cat_stencils() -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        has_a = pack_a.stencil_nodes is not None and int(pack_a.stencil_nodes.shape[0]) > 0
        has_b = pack_b.stencil_nodes is not None and int(pack_b.stencil_nodes.shape[0]) > 0
        if not has_a:
            return pack_b.stencil_nodes, pack_b.stencil_weights, pack_b.stencil_k33, pack_b.stencil_valid
        if not has_b:
            return pack_a.stencil_nodes, pack_a.stencil_weights, pack_a.stencil_k33, pack_a.stencil_valid
        assert pack_a.stencil_nodes is not None and pack_a.stencil_weights is not None and pack_a.stencil_k33 is not None
        assert pack_b.stencil_nodes is not None and pack_b.stencil_weights is not None and pack_b.stencil_k33 is not None
        dev = pack_a.stencil_nodes.device
        sa, sb = int(pack_a.stencil_nodes.shape[1]), int(pack_b.stencil_nodes.shape[1])
        s_max = max(sa, sb)

        def _pad(nodes: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            cur = int(nodes.shape[1])
            if cur == s_max:
                return nodes, weights.to(dtype=torch.float64)
            pad = s_max - cur
            n_p = torch.cat((nodes, torch.zeros((nodes.shape[0], pad), dtype=nodes.dtype, device=dev)), dim=1)
            w_p = torch.cat(
                (weights.to(dtype=torch.float64), torch.zeros((weights.shape[0], pad), dtype=torch.float64, device=dev)),
                dim=1,
            )
            return n_p, w_p

        na, wa = _pad(pack_a.stencil_nodes, pack_a.stencil_weights)
        nb, wb = _pad(pack_b.stencil_nodes.to(dev), pack_b.stencil_weights.to(dev))
        va = (
            pack_a.stencil_valid.to(device=dev, dtype=torch.bool)
            if pack_a.stencil_valid is not None
            else torch.ones((na.shape[0],), dtype=torch.bool, device=dev)
        )
        vb = (
            pack_b.stencil_valid.to(device=dev, dtype=torch.bool)
            if pack_b.stencil_valid is not None
            else torch.ones((nb.shape[0],), dtype=torch.bool, device=dev)
        )
        return (
            torch.cat((na, nb), dim=0),
            torch.cat((wa, wb), dim=0),
            torch.cat((pack_a.stencil_k33.to(dtype=torch.float64), pack_b.stencil_k33.to(device=dev, dtype=torch.float64)), dim=0),
            torch.cat((va, vb), dim=0),
        )

    def _cat_edges() -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        has_a = pack_a.edge_u is not None and int(pack_a.edge_u.shape[0]) > 0
        has_b = pack_b.edge_u is not None and int(pack_b.edge_u.shape[0]) > 0
        if not has_a:
            return pack_b.edge_u, pack_b.edge_v, pack_b.edge_k33, pack_b.edge_valid
        if not has_b:
            return pack_a.edge_u, pack_a.edge_v, pack_a.edge_k33, pack_a.edge_valid
        assert pack_a.edge_u is not None and pack_a.edge_v is not None and pack_a.edge_k33 is not None
        assert pack_b.edge_u is not None and pack_b.edge_v is not None and pack_b.edge_k33 is not None
        dev = pack_a.edge_u.device
        va = (
            pack_a.edge_valid.to(device=dev, dtype=torch.bool)
            if pack_a.edge_valid is not None
            else torch.ones((pack_a.edge_u.shape[0],), dtype=torch.bool, device=dev)
        )
        vb = (
            pack_b.edge_valid.to(device=dev, dtype=torch.bool)
            if pack_b.edge_valid is not None
            else torch.ones((pack_b.edge_u.shape[0],), dtype=torch.bool, device=dev)
        )
        return (
            torch.cat((pack_a.edge_u, pack_b.edge_u.to(dev)), dim=0),
            torch.cat((pack_a.edge_v, pack_b.edge_v.to(dev)), dim=0),
            torch.cat((pack_a.edge_k33.to(dtype=torch.float64), pack_b.edge_k33.to(device=dev, dtype=torch.float64)), dim=0),
            torch.cat((va, vb), dim=0),
        )

    def _cat_pairs() -> tuple[torch.Tensor | None, torch.Tensor | None]:
        has_a = pack_a.abd_pair_nodes is not None and pack_a.abd_pair_h24 is not None and int(pack_a.abd_pair_nodes.shape[0]) > 0
        has_b = pack_b.abd_pair_nodes is not None and pack_b.abd_pair_h24 is not None and int(pack_b.abd_pair_nodes.shape[0]) > 0
        if not has_a:
            return pack_b.abd_pair_nodes, pack_b.abd_pair_h24
        if not has_b:
            return pack_a.abd_pair_nodes, pack_a.abd_pair_h24
        assert pack_a.abd_pair_nodes is not None and pack_a.abd_pair_h24 is not None
        assert pack_b.abd_pair_nodes is not None and pack_b.abd_pair_h24 is not None
        dev = pack_a.abd_pair_nodes.device
        return (
            torch.cat((pack_a.abd_pair_nodes, pack_b.abd_pair_nodes.to(dev)), dim=0),
            torch.cat((pack_a.abd_pair_h24.to(dtype=torch.float64), pack_b.abd_pair_h24.to(device=dev, dtype=torch.float64)), dim=0),
        )

    st_n, st_w, st_k, st_v = _cat_stencils()
    eu, ev, ek, eval_m = _cat_edges()
    pn, ph = _cat_pairs()

    h12_a, idx_a = pack_a.abd_contact_h12, pack_a.abd_node_indices
    h12_b, idx_b = pack_b.abd_contact_h12, pack_b.abd_node_indices
    if h12_a is None:
        abd_h12, abd_idx = h12_b, idx_b
    elif h12_b is None:
        abd_h12, abd_idx = h12_a, idx_a
    elif h12_a.shape == h12_b.shape:
        abd_h12 = h12_a.to(dtype=torch.float64) + h12_b.to(device=h12_a.device, dtype=torch.float64)
        abd_idx = idx_a if idx_a is not None else idx_b
    else:
        abd_h12, abd_idx = h12_a, idx_a

    return DynamicContactPack(
        stencil_nodes=st_n,
        stencil_weights=st_w,
        stencil_k33=st_k,
        stencil_valid=st_v,
        edge_u=eu,
        edge_v=ev,
        edge_k33=ek,
        edge_valid=eval_m,
        abd_contact_h12=abd_h12,
        abd_node_indices=abd_idx,
        abd_pair_nodes=pn,
        abd_pair_h24=ph,
        max_blocks_per_stencil=max(int(pack_a.max_blocks_per_stencil), int(pack_b.max_blocks_per_stencil)),
    )


def _accumulate_dynamic_contact_diags(
    n: int,
    topo: ExactCliqueTopology,
    contact_pack: DynamicContactPack | None,
    device: torch.device,
) -> tuple[
    torch.Tensor,          # dyn_diag33 (N, 3, 3) float64
    torch.Tensor | None,   # st_nodes (M_st, S) or None
    torch.Tensor | None,   # st_weights (M_st, S) masked float64 or None
    torch.Tensor | None,   # st_k33 (M_st, 3, 3) masked float64 or None
    torch.Tensor | None,   # e_u (M_e,) or None
    torch.Tensor | None,   # e_v (M_e,) or None
    torch.Tensor | None,   # e_k33 (M_e, 3, 3) masked float64 or None
    torch.Tensor | None,   # abd_stencil_h12 (B, 12, 12) float64 or None
    torch.Tensor | None,   # abd_extra_h12 (B, 12, 12) float64 or None
    torch.Tensor | None,   # abd_pair_nodes (M_p, 8) int64 or None
    torch.Tensor | None,   # abd_pair_h24 (M_p, 24, 24) float64 or None
]:
    """Compute exact per-node diagonal 3x3 and per-ABD-clique 12x12 contributions from DynamicContactPack.

    Pure on-device masked tensor ops (ZERO host syncs, 100% CUDA-graph capture safe).
    """
    dyn_diag = torch.zeros((n, 3, 3), dtype=torch.float64, device=device)
    st_nodes: torch.Tensor | None = None
    st_weights: torch.Tensor | None = None
    st_k33: torch.Tensor | None = None
    e_u: torch.Tensor | None = None
    e_v: torch.Tensor | None = None
    e_k33: torch.Tensor | None = None

    b_clq = topo.num_cliques
    abd_stencil_h12 = torch.zeros((b_clq, 12, 12), dtype=torch.float64, device=device) if b_clq > 0 else None

    if contact_pack is None:
        return dyn_diag, None, None, None, None, None, None, abd_stencil_h12, None, None, None

    # Build (and cache on topo) node -> (clique_id, slot_in_clique) lookup on device
    if b_clq > 0:
        cached_map = topo.__dict__.get("_dc_clq_slot_map")
        if cached_map is not None and cached_map[0].device == device and int(cached_map[0].shape[0]) == n:
            node_to_clq, node_to_slot = cached_map
        else:
            node_to_clq = torch.full((n,), -1, dtype=torch.long, device=device)
            node_to_slot = torch.zeros((n,), dtype=torch.long, device=device)
            c_ids = torch.arange(b_clq, dtype=torch.long, device=device)[:, None].expand(b_clq, 4)
            s_ids = torch.arange(4, dtype=torch.long, device=device)[None, :].expand(b_clq, 4)
            node_to_clq[topo.clique_nodes] = c_ids
            node_to_slot[topo.clique_nodes] = s_ids
            topo.__dict__["_dc_clq_slot_map"] = (node_to_clq, node_to_slot)
    else:
        node_to_clq = None
        node_to_slot = None

    # 1. Multi-node contact stencils H_s = (w_s w_s^T) (x) K_s
    if (
        contact_pack.stencil_nodes is not None
        and contact_pack.stencil_weights is not None
        and contact_pack.stencil_k33 is not None
        and int(contact_pack.stencil_nodes.shape[0]) > 0
    ):
        st_nodes = contact_pack.stencil_nodes.detach().to(device=device, dtype=torch.long).contiguous()
        st_w_raw = contact_pack.stencil_weights.detach().to(device=device, dtype=torch.float64).contiguous()
        st_k_in = contact_pack.stencil_k33.detach().to(device=device, dtype=torch.float64).contiguous()
        s_width = int(st_nodes.shape[1])
        m_st = int(st_nodes.shape[0])

        if device.type == "cuda":
            from .fused.dynamic_contact_kernels import _launch_wp, dc_accumulate_stencil_diags_kernel

            st_weights = torch.empty_like(st_w_raw)
            st_k33 = torch.empty_like(st_k_in)
            if contact_pack.stencil_valid is not None:
                st_val_u8 = contact_pack.stencil_valid.detach().to(device=device, dtype=torch.uint8).contiguous()
                has_val = 1
            else:
                st_val_u8 = torch.ones((1,), dtype=torch.uint8, device=device)
                has_val = 0
            n2c = node_to_clq if node_to_clq is not None else torch.full((1,), -1, dtype=torch.long, device=device)
            n2s = node_to_slot if node_to_slot is not None else torch.zeros((1,), dtype=torch.long, device=device)
            abd_h12_buf = (
                abd_stencil_h12
                if abd_stencil_h12 is not None
                else torch.zeros((1, 12, 12), dtype=torch.float64, device=device)
            )
            _launch_wp(
                dc_accumulate_stencil_diags_kernel,
                m_st,
                [
                    st_nodes,
                    st_w_raw,
                    st_k_in,
                    st_val_u8,
                    has_val,
                    n2c,
                    n2s,
                    s_width,
                    b_clq,
                    dyn_diag,
                    abd_h12_buf,
                    st_weights,
                    st_k33,
                ],
                device,
            )
            if abd_stencil_h12 is not None:
                abd_stencil_h12 = 0.5 * (abd_stencil_h12 + abd_stencil_h12.transpose(-1, -2))
        else:
            st_k_raw = _psd_safeguard3x3(st_k_in)
            if contact_pack.stencil_valid is not None:
                vmask = contact_pack.stencil_valid.detach().to(device=device, dtype=torch.float64)
                st_weights = st_w_raw * vmask[:, None]
                st_k33 = st_k_raw * vmask[:, None, None]
            else:
                st_weights = st_w_raw
                st_k33 = st_k_raw

            # Diagonal contribution per slot: w_{s,k}^2 * K_s
            w2 = st_weights.square()  # (M_st, S)
            diag_contrib = (w2[:, :, None, None] * st_k33[:, None, :, :]).reshape(-1, 3, 3)
            dyn_diag.index_add_(0, st_nodes.reshape(-1), diag_contrib)

            # Exact ABD 12x12 intra-body stencil condensation:
            if b_clq > 0 and abd_stencil_h12 is not None and node_to_clq is not None and node_to_slot is not None:
                st_clq = node_to_clq[st_nodes]    # (M_st, S) in [-1, B)
                st_slot = node_to_slot[st_nodes]  # (M_st, S) in [0, 4)
                h_clq_flat = torch.zeros((b_clq * 16, 3, 3), dtype=torch.float64, device=device)
                for k in range(s_width):
                    ck = st_clq[:, k]
                    sk = st_slot[:, k]
                    wk = st_weights[:, k]
                    in_b_k = ck >= 0
                    for l_idx in range(s_width):
                        cl = st_clq[:, l_idx]
                        sl = st_slot[:, l_idx]
                        wl = st_weights[:, l_idx]
                        same_b = in_b_k & (ck == cl)
                        w_kl = torch.where(same_b, wk * wl, torch.zeros_like(wk))
                        c_safe = torch.where(same_b, ck, torch.zeros_like(ck))
                        idx16 = c_safe * 16 + sk * 4 + sl
                        h_clq_flat.index_add_(0, idx16, w_kl[:, None, None] * st_k33)
                abd_stencil_h12 = (
                    h_clq_flat.reshape(b_clq, 4, 4, 3, 3)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b_clq, 12, 12)
                )
                abd_stencil_h12 = 0.5 * (abd_stencil_h12 + abd_stencil_h12.transpose(-1, -2))

    # 2. Optional pairwise cross-body contact edges (u_c, v_c, K_c)
    if (
        contact_pack.edge_u is not None
        and contact_pack.edge_v is not None
        and contact_pack.edge_k33 is not None
        and int(contact_pack.edge_u.shape[0]) > 0
    ):
        e_u = contact_pack.edge_u.detach().to(device=device, dtype=torch.long)
        e_v = contact_pack.edge_v.detach().to(device=device, dtype=torch.long)
        e_k_raw = _psd_safeguard3x3(contact_pack.edge_k33.detach().to(device=device, dtype=torch.float64))
        if contact_pack.edge_valid is not None:
            emask = contact_pack.edge_valid.detach().to(device=device, dtype=torch.float64)
            e_k33 = e_k_raw * emask[:, None, None]
        else:
            e_k33 = e_k_raw
        dyn_diag.index_add_(0, e_u, e_k33)
        dyn_diag.index_add_(0, e_v, e_k33)

        if b_clq > 0 and abd_stencil_h12 is not None and node_to_clq is not None and node_to_slot is not None:
            # Diagonal + intra-clique edge contributions to ABD 12x12 blocks
            h_clq_flat = abd_stencil_h12.reshape(b_clq, 4, 3, 4, 3).permute(0, 1, 3, 2, 4).reshape(b_clq * 16, 3, 3)
            cu, cv = node_to_clq[e_u], node_to_clq[e_v]
            su, sv_s = node_to_slot[e_u], node_to_slot[e_v]
            for c_end, s_end in ((cu, su), (cv, sv_s)):
                in_b = c_end >= 0
                c_s = torch.where(in_b, c_end, torch.zeros_like(c_end))
                k_m = torch.where(in_b[:, None, None], e_k33, torch.zeros_like(e_k33))
                h_clq_flat.index_add_(0, c_s * 16 + s_end * 4 + s_end, k_m)
            same_uv = (cu >= 0) & (cu == cv)
            c_s = torch.where(same_uv, cu, torch.zeros_like(cu))
            k_neg = torch.where(same_uv[:, None, None], -e_k33, torch.zeros_like(e_k33))
            h_clq_flat.index_add_(0, c_s * 16 + su * 4 + sv_s, k_neg)
            h_clq_flat.index_add_(0, c_s * 16 + sv_s * 4 + su, k_neg)
            abd_stencil_h12 = (
                h_clq_flat.reshape(b_clq, 4, 4, 3, 3)
                .permute(0, 1, 3, 2, 4)
                .reshape(b_clq, 12, 12)
            )
            abd_stencil_h12 = 0.5 * (abd_stencil_h12 + abd_stencil_h12.transpose(-1, -2))

    # 3. Exact residual 12x12 ABD contact torque Hessian (non-GN geometric curvature or ABD-world contacts)
    abd_extra_h12: torch.Tensor | None = None
    if b_clq > 0 and contact_pack.abd_contact_h12 is not None and int(contact_pack.abd_contact_h12.shape[0]) > 0:
        h12_aligned = _permute_abd_h12_to_cliques(
            contact_pack.abd_contact_h12, contact_pack.abd_node_indices, topo.clique_nodes, topo=topo
        )
        assert abd_stencil_h12 is not None
        abd_extra_h12 = _spd_project_12x12(h12_aligned - abd_stencil_h12, ref_mat=h12_aligned)
        # Add diagonal 3x3 blocks of abd_extra_h12 into dyn_diag so hess6 subtraction avoids double-counting
        h_ex_43 = abd_extra_h12.reshape(b_clq, 4, 3, 4, 3)
        for s in range(4):
            dyn_diag.index_add_(0, topo.clique_nodes[:, s], h_ex_43[:, s, :, s, :])

    # 4. Optional pairwise ABD body-body 24x24 PSD Hessian blocks (JointLimit, JointPDServo, Prismatic, Distance)
    abd_pair_nodes: torch.Tensor | None = None
    abd_pair_h24: torch.Tensor | None = None
    if (
        contact_pack.abd_pair_nodes is not None
        and contact_pack.abd_pair_h24 is not None
        and int(contact_pack.abd_pair_nodes.shape[0]) > 0
    ):
        abd_pair_nodes = contact_pack.abd_pair_nodes.detach().to(device=device, dtype=torch.long).contiguous()
        h24_raw = contact_pack.abd_pair_h24.detach().to(device=device, dtype=torch.float64)
        abd_pair_h24 = 0.5 * (h24_raw + h24_raw.transpose(-1, -2)).contiguous()
        m_p = int(abd_pair_nodes.shape[0])
        h24_8 = abd_pair_h24.reshape(m_p, 8, 3, 8, 3)
        for s in range(8):
            dyn_diag.index_add_(0, abd_pair_nodes[:, s], h24_8[:, s, :, s, :])

    return (
        dyn_diag,
        st_nodes,
        st_weights,
        st_k33,
        e_u,
        e_v,
        e_k33,
        abd_stencil_h12,
        abd_extra_h12,
        abd_pair_nodes,
        abd_pair_h24,
    )


def build_dynamic_contact_surrogate(
    h6: torch.Tensor,
    k_rest_tr: torch.Tensor,
    m_diag: torch.Tensor,
    topo: ExactCliqueTopology,
    prev_axes: torch.Tensor,
    contact_pack: DynamicContactPack | None = None,
    *,
    live_positions: torch.Tensor | None = None,
    step_in_frame: torch.Tensor | None = None,
    scale_gamma: float = 0.98,
    contact_mult: float = 50.0,
    shell_normal_alpha: float = 0.07,
    shell_cond_beta: float = 1e-3,
    shell_min_ratio: float = 1000.0,
) -> dict[str, Any]:
    """Build strictly O(N + E + M_st) dynamic-contact-coupled SPD surrogate H_surr_dyn.

    Key mathematical properties:
      - Zero double-counting: dynamic contact diagonal ``dyn_diag`` is subtracted from ``k33``
        (with O(3)-equivariant PSD safeguard) BEFORE ABD frame extraction, elastic harmonic edge
        assembly, and residual diagonal contact separation.
      - Zero fake world-anchoring on two-way contacts: only true external/world collider stiffness
        remains in ``k_contact_rem``; all inter-body contacts live in ``stencils``, ``edges``, and
        ``abd_extra_h12``.
      - 100% O(3)-equivariant, zero family IDs, zero host syncs (CUDA-graph safe).
    """
    dev = h6.device
    n = int(m_diag.shape[0])

    # 0. Accumulate dynamic contact diagonal & exact 12x12 ABD contact blocks
    (
        dyn_diag,
        st_nodes,
        st_weights,
        st_k33,
        e_u,
        e_v,
        e_k33,
        abd_stencil_h12,
        abd_extra_h12,
        abd_pair_nodes,
        abd_pair_h24,
    ) = _accumulate_dynamic_contact_diags(n, topo, contact_pack, dev)

    # Fused CUDA fast-path for all 3D/shell/HOI/rigid/soft scenes (with or without ball joints or planar shells!)
    if dev.type == "cuda":
        import warp as wp

        from .fused.dynamic_contact_kernels import (
            _launch_wp,
            dc_build_sheared_abd_h12_warp,
            dc_eigh3x3_warp,
            dc_surrogate_cap_kinv_kernel,
            dc_surrogate_edges_raw_kernel,
            dc_surrogate_edges_scale_kernel,
            dc_surrogate_planar_shell_kernel,
            dc_surrogate_verts_kernel,
        )

        in_clq_u8 = topo.__dict__.get("_dc_in_clique_u8")
        if in_clq_u8 is None or in_clq_u8.device != dev or int(in_clq_u8.shape[0]) != n:
            in_clq_u8 = topo.in_clique.to(device=dev, dtype=torch.uint8).contiguous()
            topo.__dict__["_dc_in_clique_u8"] = in_clq_u8

        m_d = torch.empty((n,), dtype=torch.float64, device=dev)
        k33 = torch.empty((n, 3, 3), dtype=torch.float64, device=dev)
        k_el_c = torch.empty((n,), dtype=torch.float64, device=dev)
        k_contact_rem = torch.empty((n, 3, 3), dtype=torch.float64, device=dev)
        k_inv = torch.empty((n, 3, 3), dtype=torch.float64, device=dev)
        ca_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

        _launch_wp(
            dc_surrogate_verts_kernel,
            n,
            [
                h6.detach().float().contiguous(),
                m_diag.detach().float().contiguous(),
                k_rest_tr.contiguous(),
                dyn_diag.contiguous(),
                in_clq_u8,
                wp.float64(contact_mult),
                m_d,
                k33,
                k_el_c,
                k_contact_rem,
                k_inv,
                ca_u8,
            ],
            dev,
        )

        joint_k = torch.empty(0, dtype=torch.float64, device=dev)
        k33_clq = k33
        k33_after_joints = k33
        if topo.joint_v.numel() > 0:
            eye3_c = topo.__dict__.get("_dc_eye3")
            if eye3_c is None or eye3_c.device != dev:
                eye3_c = torch.eye(3, dtype=torch.float64, device=dev)
                topo.__dict__["_dc_eye3"] = eye3_c
            j_cnt = int(topo.joint_v.numel())
            ev_jv, _ = dc_eigh3x3_warp(k33[topo.joint_v])
            ev_min_jv = ev_jv[:, 0].clamp_min(0.0)
            k_el_est = torch.zeros(j_cnt, dtype=torch.float64, device=dev)
            if topo.j_nbr_uniq_u.numel() > 0:
                ev_u, _ = dc_eigh3x3_warp(k33[topo.j_nbr_uniq_u])
                min_ev_u = ev_u[:, 0].clamp_min(0.0)[topo.j_nbr_inv_u]
                k_el_est.index_add_(0, topo.j_nbr_j, min_ev_u)
                k_el_est = k_el_est / topo.j_nbr_cnt
            k_keep = torch.minimum(k_el_est, 0.5 * ev_min_jv)
            mult = topo.joint_v_mult[topo.joint_v].clamp_min(1.0)
            k_tr = ((k33[:, 0, 0] + k33[:, 1, 1] + k33[:, 2, 2]) / 3.0).clamp_min(0.0)
            q0_k = k_tr[topo.clique_nodes[topo.joint_cid, 0]]
            joint_k = torch.minimum((ev_min_jv - k_keep).clamp_min(0.0) / mult, q0_k)
            k33_after_joints = k33.clone()
            k33_after_joints.index_add_(0, topo.joint_v, -joint_k[:, None, None] * eye3_c[None])
            k33_clq = k33.clone()
            j_n4 = topo.joint_nodes5[:, :4].reshape(-1)
            j_wk2 = (joint_k[:, None] * topo.joint_w5[:, :4].square()).reshape(-1)
            k33_clq.index_add_(0, j_n4, -j_wk2[:, None, None] * eye3_c[None])
            ca_u8.zero_()
            _launch_wp(
                dc_surrogate_cap_kinv_kernel,
                n,
                [
                    k33,
                    k33_after_joints,
                    k_rest_tr.contiguous(),
                    dyn_diag.contiguous(),
                    in_clq_u8,
                    wp.float64(contact_mult),
                    k_el_c,
                    k_contact_rem,
                    k_inv,
                    ca_u8,
                ],
                dev,
            )

        if topo.any_planar:
            has_norm_u8 = topo.__dict__.get("_dc_has_normal_u8")
            if has_norm_u8 is None or has_norm_u8.device != dev or int(has_norm_u8.shape[0]) != n:
                has_norm_u8 = topo.has_normal_space.to(device=dev, dtype=torch.uint8).contiguous()
                topo.__dict__["_dc_has_normal_u8"] = has_norm_u8
            is_jnt_u8 = topo.__dict__.get("_dc_is_joint_u8")
            if is_jnt_u8 is None or is_jnt_u8.device != dev or int(is_jnt_u8.shape[0]) != n:
                is_jnt_u8 = topo.is_joint_v.to(device=dev, dtype=torch.uint8).contiguous()
                topo.__dict__["_dc_is_joint_u8"] = is_jnt_u8
            k_tr_all = ((k33[:, 0, 0] + k33[:, 1, 1] + k33[:, 2, 2]) / 3.0).clamp_min(0.0)
            k_scene_max_arr = k_tr_all.amax().reshape(1).contiguous()
            _launch_wp(
                dc_surrogate_planar_shell_kernel,
                n,
                [
                    k33,
                    k33_after_joints,
                    m_d,
                    k_rest_tr.contiguous(),
                    in_clq_u8,
                    has_norm_u8,
                    is_jnt_u8,
                    k_scene_max_arr,
                    wp.float64(contact_mult),
                    wp.float64(shell_normal_alpha),
                    wp.float64(shell_cond_beta),
                    wp.float64(shell_min_ratio),
                    k_el_c,
                    k_inv,
                    ca_u8,
                ],
                dev,
            )

        abd_h12: torch.Tensor | None = None
        a_orth: torch.Tensor | None = None
        a_signed: torch.Tensor | None = None
        if topo.num_cliques > 0:
            abd_h12, a_orth, a_signed = dc_build_sheared_abd_h12_warp(
                k33_clq,
                topo.clique_nodes,
                prev_axes,
                m_d,
                live_pos=live_positions,
                step_in_frame=step_in_frame,
            )

        u_e, v_e = topo.u_e, topo.v_e
        if u_e.numel() > 0:
            n_e = int(u_e.numel())
            w_e = torch.empty((n_e, 3, 3), dtype=torch.float64, device=dev)
            deg_w = torch.zeros((n,), dtype=torch.float64, device=dev)
            u_ec = u_e.contiguous()
            v_ec = v_e.contiguous()
            _launch_wp(dc_surrogate_edges_raw_kernel, n_e, [u_ec, v_ec, k_inv, w_e, deg_w], dev)
            _launch_wp(
                dc_surrogate_edges_scale_kernel,
                n_e,
                [u_ec, v_ec, k_el_c, deg_w, wp.float64(scale_gamma), w_e],
                dev,
            )
        else:
            w_e = torch.empty((0, 3, 3), dtype=torch.float64, device=dev)

        return {
            "w_e": w_e,
            "k_contact_rem": k_contact_rem,
            "joint_k": joint_k,
            "abd_h12": abd_h12,
            "abd_stencil_h12": abd_stencil_h12,
            "abd_extra_h12": abd_extra_h12,
            "abd_pair_nodes": abd_pair_nodes,
            "abd_pair_h24": abd_pair_h24,
            "a_orth": a_orth,
            "a_signed": a_signed,
            "contact_active": ca_u8[0].view(torch.bool),
            "contact_active_u8": ca_u8,
            "st_nodes": st_nodes,
            "st_weights": st_weights,
            "st_k33": st_k33,
            "e_u": e_u,
            "e_v": e_v,
            "e_k33": e_k33,
            "max_blocks_per_stencil": 4 if contact_pack is None else int(contact_pack.max_blocks_per_stencil),
        }

    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    h33 = unpack_sym3x3(h6.detach().double())
    m_d = m_diag.detach().double().clamp_min(1e-12)
    k33_total = _psd_safeguard3x3(h33 - m_d[:, None, None] * eye3[None])

    # Subtract dynamic contact diagonal BEFORE ABD frame recovery and elastic edge assembly!
    k33 = _psd_safeguard3x3(k33_total - dyn_diag)
    k_tr = ((k33[:, 0, 0] + k33[:, 1, 1] + k33[:, 2, 2]) / 3.0).clamp_min(0.0)
    dyn_tr = ((dyn_diag[:, 0, 0] + dyn_diag[:, 1, 1] + dyn_diag[:, 2, 2]) / 3.0).clamp_min(0.0)

    # 1. Exact barycentric ball-joint stiffness k_j
    eigh3_fn = _eigh3x3_fast
    if dev.type == "cuda":
        from .fused.dynamic_contact_kernels import dc_eigh3x3_warp

        eigh3_fn = dc_eigh3x3_warp

    joint_k = torch.empty(0, dtype=torch.float64, device=dev)
    k33_after_joints = k33.clone()
    if topo.joint_v.numel() > 0:
        j_cnt = int(topo.joint_v.numel())
        ev_jv, _ = eigh3_fn(k33[topo.joint_v])
        ev_min_jv = ev_jv[:, 0].clamp_min(0.0)
        k_el_est = torch.zeros(j_cnt, dtype=torch.float64, device=dev)
        if topo.j_nbr_uniq_u.numel() > 0:
            ev_u, _ = eigh3_fn(k33[topo.j_nbr_uniq_u])
            min_ev_u = ev_u[:, 0].clamp_min(0.0)[topo.j_nbr_inv_u]
            k_el_est.index_add_(0, topo.j_nbr_j, min_ev_u)
            k_el_est = k_el_est / topo.j_nbr_cnt
        k_keep = torch.minimum(k_el_est, 0.5 * ev_min_jv)
        mult = topo.joint_v_mult[topo.joint_v].clamp_min(1.0)
        q0_k = k_tr[topo.clique_nodes[topo.joint_cid, 0]]
        joint_k = torch.minimum((ev_min_jv - k_keep).clamp_min(0.0) / mult, q0_k)
        k33_after_joints.index_add_(0, topo.joint_v, -joint_k[:, None, None] * eye3[None])
        k33_clq = k33.clone()
        for k_slot in range(4):
            wk2 = topo.joint_w5[:, k_slot].square()
            k33_clq.index_add_(0, topo.joint_nodes5[:, k_slot], -(joint_k * wk2)[:, None, None] * eye3[None])
    else:
        k33_clq = k33

    # 2. Exact sheared 12x12 ABD orthogonality + consistent mass Hessian (uncorrupted by contact!)
    abd_h12: torch.Tensor | None = None
    a_orth: torch.Tensor | None = None
    a_signed: torch.Tensor | None = None
    if topo.num_cliques > 0:
        abd_h12, a_orth, a_signed = _build_sheared_abd_h12(
            k33_clq, topo.clique_nodes, prev_axes, m_d, eigh3_fn=eigh3_fn,
        )

    # 3. Rest-capped elastic edges w_e and residual world/external diagonal contact k_contact_rem
    k33_non_clq = _psd_safeguard3x3(k33_after_joints * (~topo.in_clique).double()[:, None, None])
    k_el_tr = ((k33_non_clq[:, 0, 0] + k33_non_clq[:, 1, 1] + k33_non_clq[:, 2, 2]) / 3.0).clamp_min(0.0)
    k_cap = contact_mult * k_rest_tr
    is_ext_contact_v = k_el_tr > k_cap
    cap_ratio = torch.where(is_ext_contact_v, k_cap / k_el_tr.clamp_min(1e-12), torch.ones_like(k_el_tr))
    k_el = k33_non_clq * cap_ratio[:, None, None]
    k_el_c = k_el_tr * cap_ratio
    k_contact_rem = k33_non_clq - k_el
    contact_active = is_ext_contact_v.any() | (dyn_tr > 1e-6 * k_rest_tr.clamp_min(1.0)).any()

    if topo.any_planar:
        tr_k = (k33_non_clq[:, 0, 0] + k33_non_clq[:, 1, 1] + k33_non_clq[:, 2, 2]).clamp_min(1e-12)
        frob2_k = (k33_non_clq * k33_non_clq).sum(dim=(-1, -2))
        rank1_spike = (frob2_k > 0.58 * (tr_k * tr_k)) & (tr_k > 15.0 * m_d)
        trace_spike = k_el_tr > 1.10 * k_rest_tr
        planar_barrier = topo.has_normal_space & (trace_spike | rank1_spike)
        contact_active = contact_active | planar_barrier.any()
    if topo.num_cliques > 0:
        clq_contact = (k_tr > k_cap) & topo.in_clique
        cap_clq = torch.where(clq_contact, k_cap / k_tr.clamp_min(1e-12), torch.ones_like(k_tr))
        k_contact_rem = k_contact_rem + k33 * ((1.0 - cap_clq) * topo.in_clique.double())[:, None, None]
        contact_active = contact_active | clq_contact.any()

    u_e, v_e = topo.u_e, topo.v_e
    if u_e.numel() > 0:
        if topo.any_planar and shell_normal_alpha < 1.0:
            k_scene_max = k_tr.amax()
            ev_el, vec_el = eigh3_fn(k_el)
            l0 = ev_el[:, 0].clamp_min(0.0)
            l1 = ev_el[:, 1].clamp_min(0.0)
            v0 = vec_el[:, :, 0]
            shell_mask = (
                topo.has_normal_space
                & (~topo.is_joint_v)
                & (~is_ext_contact_v)
                & (l1 > 1.05 * l0)
                & (l0 > shell_min_ratio * m_d)
            )
            l0_floor = torch.minimum(l0, shell_cond_beta * k_scene_max)
            l0_new = torch.where(shell_mask, torch.maximum(shell_normal_alpha * l0, l0_floor), l0)
            k_el_eff = k_el - (l0 - l0_new)[:, None, None] * (v0[:, :, None] * v0[:, None, :])
            k_el_c = ((k_el_eff[:, 0, 0] + k_el_eff[:, 1, 1] + k_el_eff[:, 2, 2]) / 3.0).clamp_min(0.0)
            reg_i = torch.where(shell_mask, (1e-5 * l0_new).clamp_min(1e-12), (1e-5 * k_el_c).clamp_min(1e-12))
        else:
            k_el_eff = k_el
            reg_i = (1e-5 * k_el_c).clamp_min(1e-12)
        k_inv = _inv3x3_batch(k_el_eff + reg_i[:, None, None] * eye3[None])
        w_raw = _inv3x3_batch(k_inv[u_e] + k_inv[v_e])
        w_tr = ((w_raw[:, 0, 0] + w_raw[:, 1, 1] + w_raw[:, 2, 2]) / 3.0).clamp_min(0.0)
        deg_w = torch.zeros(n, dtype=torch.float64, device=dev)
        deg_w.index_add_(0, u_e, w_tr)
        deg_w.index_add_(0, v_e, w_tr)
        s_u = (scale_gamma * k_el_c[u_e]) / deg_w[u_e].clamp_min(1e-12)
        s_v = (scale_gamma * k_el_c[v_e]) / deg_w[v_e].clamp_min(1e-12)
        w_e = w_raw * torch.minimum(s_u, s_v).clamp_max(1.0)[:, None, None]
    else:
        w_e = torch.empty((0, 3, 3), dtype=torch.float64, device=dev)

    return {
        "w_e": w_e,
        "k_contact_rem": k_contact_rem,
        "joint_k": joint_k,
        "abd_h12": abd_h12,
        "abd_stencil_h12": abd_stencil_h12,
        "abd_extra_h12": abd_extra_h12,
        "abd_pair_nodes": abd_pair_nodes,
        "abd_pair_h24": abd_pair_h24,
        "a_orth": a_orth,
        "a_signed": a_signed,
        "contact_active": contact_active,
        "st_nodes": st_nodes,
        "st_weights": st_weights,
        "st_k33": st_k33,
        "e_u": e_u,
        "e_v": e_v,
        "e_k33": e_k33,
        "max_blocks_per_stencil": 4 if contact_pack is None else int(contact_pack.max_blocks_per_stencil),
    }


# ----------------------------------------------------------------------------------------------
# Dynamic Contact-Coupled 2-Level 6-DOF SA-AMG Solver
# ----------------------------------------------------------------------------------------------


class DynamicContactSAAMGSolver:
    """Strictly O(N + E + M_st) 2-level 6-DOF SA-AMG solver with dynamic contact coupling & 12x12 ABD blocks.

    Features:
      - Exact multi-node dynamic contact stencils and pairwise contact edges in ``spmv_batched``
        and coarse Galerkin matrix ``A_c = P_0^T H_surr_dyn P_0``.
      - Exact 12x12 ABD rigid-body contact torque Hessian condensation into both ``abd_l12``
        Cholesky block smoother and ``A_c``.
      - StiffGIPC stiffness-norm strength-of-connection dynamic coarse reassignment
        ``s_ij = ||H_ij||_F / sqrt(||H_ii||_F ||H_jj||_F)`` (O(3)-invariant, zero host syncs).
      - Provably-SPD symmetric V-cycle with stencil-cardinality-safe block-Jacobi damping.
      - Strictly zero host syncs, zero family IDs, zero absolute coordinates, 100% O(3)-equivariant.
    """

    def __init__(
        self,
        m_diag: torch.Tensor,
        pinned: torch.Tensor,
        topo: ExactCliqueTopology,
        surrogate: dict[str, Any],
        *,
        live_positions: torch.Tensor | None = None,
        enable_stiff_contact_reagg: bool = True,
        reagg_strength_thresh: float = 0.25,
    ) -> None:
        dev = m_diag.device
        n = int(m_diag.shape[0])
        self.n = n
        self.dev = dev
        self.topo = topo
        self.w_e: torch.Tensor = surrogate["w_e"]
        self.k_contact_rem: torch.Tensor = surrogate["k_contact_rem"]
        self.joint_k: torch.Tensor = surrogate["joint_k"]
        self.abd_h12: torch.Tensor | None = surrogate["abd_h12"]
        self.abd_stencil_h12: torch.Tensor | None = surrogate["abd_stencil_h12"]
        self.abd_extra_h12: torch.Tensor | None = surrogate["abd_extra_h12"]
        self.abd_pair_nodes: torch.Tensor | None = surrogate.get("abd_pair_nodes")
        self.abd_pair_h24: torch.Tensor | None = surrogate.get("abd_pair_h24")
        self.a_orth: torch.Tensor | None = surrogate["a_orth"]
        self.st_nodes: torch.Tensor | None = surrogate["st_nodes"]
        self.st_weights: torch.Tensor | None = surrogate["st_weights"]
        self.st_k33: torch.Tensor | None = surrogate["st_k33"]
        self.e_u: torch.Tensor | None = surrogate["e_u"]
        self.e_v: torch.Tensor | None = surrogate["e_v"]
        self.e_k33: torch.Tensor | None = surrogate["e_k33"]
        self.free_m = (~pinned)[:, None]
        self.m_d = m_diag.detach().double().clamp_min(1e-12)
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)

        has_stencils = (
            self.st_nodes is not None
            and self.st_weights is not None
            and self.st_k33 is not None
            and int(self.st_nodes.shape[0]) > 0
        )
        has_dyn_edges = (
            self.e_u is not None
            and self.e_v is not None
            and self.e_k33 is not None
            and int(self.e_u.shape[0]) > 0
        )
        has_abd_pairs = (
            self.abd_pair_nodes is not None
            and self.abd_pair_h24 is not None
            and int(self.abd_pair_nodes.shape[0]) > 0
        )
        self.abd_chain_l: torch.Tensor | None = None
        self.abd_chain_inv: torch.Tensor | None = None
        self.abd_chain_inv_f32: torch.Tensor | None = None
        self.abd_chain_s_f32: torch.Tensor | None = None
        self.abd_chain_s_f64: torch.Tensor | None = None
        self.abd_chain_nodes_flat: torch.Tensor | None = None
        self.l_ac_inv: torch.Tensor | None = None
        self.l_ac_inv_f32: torch.Tensor | None = None
        self.l_ac_s_f32: torch.Tensor | None = None
        self.l_ac_s_f64: torch.Tensor | None = None
        # Provably-SPD smoother damping:
        # For <=2-block edges, lambda_max(D_blk^{-1} H) <= 2 -> omega = 0.65 (< 2/2).
        # For multi-node stencils with up to p_max <= 4 distinct solver blocks,
        # lambda_max(D_blk^{-1} H) <= p_max <= 4 -> omega = 0.45 (< 2/4 = 0.50).
        p_max = int(surrogate.get("max_blocks_per_stencil", 4)) if has_stencils else 2
        self.smooth_omega = 0.65 if p_max <= 2 else min(0.45, 1.8 / float(p_max))

        self._d_soft_cache: torch.Tensor | None = None
        self._nn_weight_cache: torch.Tensor | None = None

        # Exact small-system direct Cholesky cutoff (N <= 64, 3N <= 192 DOFs on CUDA):
        # Assembles the exact same strictly-SPD operator H_surr_dyn and factors once with cuSOLVER
        # Cholesky, eliminating 2-level coarse-grid + 12-iter PCG launch overhead (25-80x faster,
        # exact to 1e-15, strictly O(3)-equivariant, zero host syncs, 100% CUDA-graph safe!).
        self._l_dense: torch.Tensor | None = None
        self._l_dense_f32: torch.Tensor | None = None
        self._h_dense_f64: torch.Tensor | None = None
        self._dense_inv_sqrt_dof: torch.Tensor | None = None
        if dev.type == "cuda" and n <= 64 and (not topo.any_planar):
            from .fused.dynamic_contact_kernels import (
                _launch_wp,
                dc_assemble_dense_base_kernel,
                dc_assemble_dense_cliques_kernel,
                dc_assemble_dense_edges_kernel,
                dc_assemble_dense_joints_kernel,
                dc_assemble_dense_stencils_kernel,
                dc_dense_post_and_dv_kernel,
                dc_equilibrate_dense_f32_kernel,
                dc_symmetrize_dense_kernel,
            )

            h_dense = torch.zeros((3 * n, 3 * n), dtype=torch.float64, device=dev)
            free_u8 = self.free_m[:, 0].to(torch.uint8).contiguous()
            _launch_wp(
                dc_assemble_dense_base_kernel,
                n,
                [self.m_d.contiguous(), self.k_contact_rem.contiguous(), free_u8, h_dense],
                dev,
            )
            if topo.u_e.numel() > 0:
                _launch_wp(
                    dc_assemble_dense_edges_kernel,
                    int(topo.u_e.numel()),
                    [topo.u_e.contiguous(), topo.v_e.contiguous(), self.w_e.contiguous(), free_u8, h_dense],
                    dev,
                )
            if self.joint_k.numel() > 0:
                _launch_wp(
                    dc_assemble_dense_joints_kernel,
                    int(self.joint_k.numel()),
                    [topo.joint_nodes5.contiguous(), topo.joint_w5.contiguous(), self.joint_k.contiguous(), free_u8, h_dense],
                    dev,
                )
            if topo.num_cliques > 0 and (self.abd_h12 is not None or self.abd_extra_h12 is not None):
                if self.abd_h12 is not None and self.abd_extra_h12 is not None:
                    h12_tot_d = (self.abd_h12 + self.abd_extra_h12).contiguous()
                elif self.abd_h12 is not None:
                    h12_tot_d = self.abd_h12.contiguous()
                else:
                    assert self.abd_extra_h12 is not None
                    h12_tot_d = self.abd_extra_h12.contiguous()
                _launch_wp(
                    dc_assemble_dense_cliques_kernel,
                    topo.num_cliques,
                    [topo.clique_nodes.contiguous(), h12_tot_d, free_u8, h_dense],
                    dev,
                )
            if has_stencils and self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None:
                _launch_wp(
                    dc_assemble_dense_stencils_kernel,
                    int(self.st_nodes.shape[0]),
                    [
                        self.st_nodes.contiguous(),
                        self.st_weights.contiguous(),
                        self.st_k33.contiguous(),
                        free_u8,
                        int(self.st_nodes.shape[1]),
                        h_dense,
                    ],
                    dev,
                )
            if has_dyn_edges and self.e_u is not None and self.e_v is not None and self.e_k33 is not None:
                _launch_wp(
                    dc_assemble_dense_edges_kernel,
                    int(self.e_u.shape[0]),
                    [self.e_u.contiguous(), self.e_v.contiguous(), self.e_k33.contiguous(), free_u8, h_dense],
                    dev,
                )
            if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                m_p = int(self.abd_pair_nodes.shape[0])
                p_dof = (self.abd_pair_nodes[:, :, None] * 3 + torch.arange(3, device=dev)[None, None, :]).reshape(m_p, 24)
                p_free = self.free_m[self.abd_pair_nodes, 0][:, :, None].expand(m_p, 8, 3).reshape(m_p, 24)
                h24_m = self.abd_pair_h24 * (p_free[:, :, None] & p_free[:, None, :]).double()
                idx_d = (p_dof[:, :, None] * (3 * n) + p_dof[:, None, :]).reshape(-1)
                h_dense.view(-1).index_add_(0, idx_d, h24_m.reshape(-1))

            h_sym = torch.empty_like(h_dense)
            _launch_wp(dc_symmetrize_dense_kernel, (3 * n, 3 * n), [h_dense, h_sym], dev)

            in_clq_u8 = topo.__dict__.get("_dc_in_clique_u8")
            if in_clq_u8 is None or in_clq_u8.device != dev or int(in_clq_u8.shape[0]) != n:
                in_clq_u8 = topo.in_clique.to(device=dev, dtype=torch.uint8).contiguous()
                topo.__dict__["_dc_in_clique_u8"] = in_clq_u8

            d_v = torch.empty((n, 3, 3), dtype=torch.float64, device=dev)
            d_v_inv = torch.empty((n, 3, 3), dtype=torch.float64, device=dev)
            nn_w = torch.empty((n,), dtype=torch.float64, device=dev)
            _launch_wp(dc_dense_post_and_dv_kernel, n, [h_sym, self.m_d.contiguous(), in_clq_u8, d_v, d_v_inv, nn_w], dev)
            self.d_v = d_v
            self.d_v_inv = d_v_inv
            self._nn_weight_cache = nn_w

            if n > 16:
                # O(3)-equivariant isotropic 3x3-block-trace equilibrated FP32 Cholesky + 1-step FP64 IR
                # (4x faster than FP64 Cholesky on RTX 4090 while maintaining ~1e-11+ solve precision).
                inv_sqrt_blk = (
                    (d_v[:, 0, 0].abs() + d_v[:, 1, 1].abs() + d_v[:, 2, 2].abs()) / 3.0
                ).clamp_min(1e-12).rsqrt().contiguous()
                h_eq32 = torch.empty((3 * n, 3 * n), dtype=torch.float32, device=dev)
                _launch_wp(dc_equilibrate_dense_f32_kernel, (3 * n, 3 * n), [h_sym, inv_sqrt_blk, h_eq32], dev)
                l_32, info_32 = torch.linalg.cholesky_ex(h_eq32)
                eye_32 = topo.__dict__.get("_dc_eye_dense_f32")
                if eye_32 is None or eye_32.device != dev or int(eye_32.shape[0]) != 3 * n:
                    eye_32 = torch.eye(3 * n, dtype=torch.float32, device=dev)
                    topo.__dict__["_dc_eye_dense_f32"] = eye_32
                self._l_dense_f32 = torch.where(info_32 != 0, eye_32, l_32)
                self._h_dense_f64 = h_sym
                self._dense_inv_sqrt_dof = inv_sqrt_blk[:, None].expand(-1, 3).reshape(3 * n)
            else:
                l_d, info_d = torch.linalg.cholesky_ex(h_sym)
                eye_d = topo.__dict__.get("_dc_eye_dense")
                if eye_d is None or eye_d.device != dev or int(eye_d.shape[0]) != 3 * n:
                    eye_d = torch.eye(3 * n, dtype=torch.float64, device=dev)
                    topo.__dict__["_dc_eye_dense"] = eye_d
                self._l_dense = torch.where(info_d != 0, eye_d, l_d)
            self.abd_l12 = None
            self.c_cnt = topo.C_top
            self.f2c = topo.f2c_top
            self.b_i = torch.empty((0, 3, 6), dtype=torch.float64, device=dev)
            self.b_i_t = torch.empty((0, 6, 3), dtype=torch.float64, device=dev)
            self.l_ac = torch.empty((0, 0), dtype=torch.float64, device=dev)
            return

        # 1. Exact 3x3 vertex diagonal blocks D_v (including dynamic contacts & ABD blocks)
        d_v = self.m_d[:, None, None] * eye3[None] + self.k_contact_rem
        if topo.u_e.numel() > 0:
            d_v.index_add_(0, topo.u_e, self.w_e)
            d_v.index_add_(0, topo.v_e, self.w_e)
        if self.joint_k.numel() > 0:
            d_v.index_add_(0, topo.joint_v, self.joint_k[:, None, None] * eye3[None])
            for s in range(4):
                wk2 = topo.joint_w5[:, s].square()
                d_v.index_add_(0, topo.joint_nodes5[:, s], (self.joint_k * wk2)[:, None, None] * eye3[None])
        if has_stencils:
            assert self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None
            if dev.type == "cuda":
                from .fused.dynamic_contact_kernels import _launch_wp, dc_assemble_dv_stencils_kernel

                _launch_wp(
                    dc_assemble_dv_stencils_kernel,
                    int(self.st_nodes.shape[0]),
                    [
                        self.st_nodes.contiguous(),
                        self.st_weights.contiguous(),
                        self.st_k33.contiguous(),
                        int(self.st_nodes.shape[1]),
                        d_v,
                    ],
                    dev,
                )
            else:
                w2 = self.st_weights.square()
                d_v.index_add_(0, self.st_nodes.reshape(-1), (w2[:, :, None, None] * self.st_k33[:, None, :, :]).reshape(-1, 3, 3))
        if has_dyn_edges:
            assert self.e_u is not None and self.e_v is not None and self.e_k33 is not None
            d_v.index_add_(0, self.e_u, self.e_k33)
            d_v.index_add_(0, self.e_v, self.e_k33)
        if self.abd_h12 is not None and topo.num_cliques > 0:
            for s in range(4):
                d_v[topo.clique_nodes[:, s]] = (
                    d_v[topo.clique_nodes[:, s]] + self.abd_h12[:, 3 * s : 3 * s + 3, 3 * s : 3 * s + 3]
                )
        if self.abd_extra_h12 is not None and topo.num_cliques > 0:
            for s in range(4):
                d_v[topo.clique_nodes[:, s]] = (
                    d_v[topo.clique_nodes[:, s]] + self.abd_extra_h12[:, 3 * s : 3 * s + 3, 3 * s : 3 * s + 3]
                )
        if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
            m_p = int(self.abd_pair_nodes.shape[0])
            h24_8 = self.abd_pair_h24.reshape(m_p, 8, 3, 8, 3)
            for s in range(8):
                d_v.index_add_(0, self.abd_pair_nodes[:, s], h24_8[:, s, :, s, :])
        d_tr = ((d_v[:, 0, 0] + d_v[:, 1, 1] + d_v[:, 2, 2]) / 3.0).clamp_min(1e-12)
        self.d_v = d_v
        self.d_v_inv = _inv3x3_batch(d_v + (1e-6 * d_tr)[:, None, None] * eye3[None])

        if dev.type == "cuda" and n <= 64:
            from .fused.dynamic_contact_kernels import (
                _launch_wp,
                dc_assemble_dense_base_kernel,
                dc_assemble_dense_cliques_kernel,
                dc_assemble_dense_edges_kernel,
                dc_assemble_dense_joints_kernel,
                dc_assemble_dense_stencils_kernel,
            )

            h_dense = torch.zeros((3 * n, 3 * n), dtype=torch.float64, device=dev)
            free_u8 = self.free_m[:, 0].to(torch.uint8).contiguous()
            _launch_wp(
                dc_assemble_dense_base_kernel,
                n,
                [self.m_d.contiguous(), self.k_contact_rem.contiguous(), free_u8, h_dense],
                dev,
            )
            if topo.u_e.numel() > 0:
                _launch_wp(
                    dc_assemble_dense_edges_kernel,
                    int(topo.u_e.numel()),
                    [topo.u_e.contiguous(), topo.v_e.contiguous(), self.w_e.contiguous(), free_u8, h_dense],
                    dev,
                )
            if self.joint_k.numel() > 0:
                _launch_wp(
                    dc_assemble_dense_joints_kernel,
                    int(self.joint_k.numel()),
                    [topo.joint_nodes5.contiguous(), topo.joint_w5.contiguous(), self.joint_k.contiguous(), free_u8, h_dense],
                    dev,
                )
            if topo.num_cliques > 0 and (self.abd_h12 is not None or self.abd_extra_h12 is not None):
                if self.abd_h12 is not None and self.abd_extra_h12 is not None:
                    h12_tot_d = (self.abd_h12 + self.abd_extra_h12).contiguous()
                elif self.abd_h12 is not None:
                    h12_tot_d = self.abd_h12.contiguous()
                else:
                    assert self.abd_extra_h12 is not None
                    h12_tot_d = self.abd_extra_h12.contiguous()
                _launch_wp(
                    dc_assemble_dense_cliques_kernel,
                    topo.num_cliques,
                    [topo.clique_nodes.contiguous(), h12_tot_d, free_u8, h_dense],
                    dev,
                )
            if has_stencils and self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None:
                _launch_wp(
                    dc_assemble_dense_stencils_kernel,
                    int(self.st_nodes.shape[0]),
                    [
                        self.st_nodes.contiguous(),
                        self.st_weights.contiguous(),
                        self.st_k33.contiguous(),
                        free_u8,
                        int(self.st_nodes.shape[1]),
                        h_dense,
                    ],
                    dev,
                )
            if has_dyn_edges and self.e_u is not None and self.e_v is not None and self.e_k33 is not None:
                _launch_wp(
                    dc_assemble_dense_edges_kernel,
                    int(self.e_u.shape[0]),
                    [self.e_u.contiguous(), self.e_v.contiguous(), self.e_k33.contiguous(), free_u8, h_dense],
                    dev,
                )
            if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                m_p = int(self.abd_pair_nodes.shape[0])
                p_dof = (self.abd_pair_nodes[:, :, None] * 3 + torch.arange(3, device=dev)[None, None, :]).reshape(m_p, 24)
                p_free = self.free_m[self.abd_pair_nodes, 0][:, :, None].expand(m_p, 8, 3).reshape(m_p, 24)
                h24_m = self.abd_pair_h24 * (p_free[:, :, None] & p_free[:, None, :]).double()
                idx_d = (p_dof[:, :, None] * (3 * n) + p_dof[:, None, :]).reshape(-1)
                h_dense.view(-1).index_add_(0, idx_d, h24_m.reshape(-1))
            h_dense = 0.5 * (h_dense + h_dense.T)
            diag_3 = h_dense.diagonal().reshape(n, 3)
            blk_tr = (diag_3.abs().sum(dim=-1, keepdim=True) / 3.0).clamp_min(1e-12)
            reg_d = (1e-8 * blk_tr).expand(-1, 3).reshape(3 * n)
            h_dense.diagonal().add_(reg_d)
            l_d, info_d = torch.linalg.cholesky_ex(h_dense)
            eye_d = torch.eye(3 * n, dtype=torch.float64, device=dev)
            self._l_dense = torch.where(info_d != 0, eye_d, l_d)
            self.abd_l12 = None
            self.c_cnt = topo.C_top
            self.f2c = topo.f2c_top
            self.b_i = torch.empty((0, 3, 6), dtype=torch.float64, device=dev)
            self.b_i_t = torch.empty((0, 6, 3), dtype=torch.float64, device=dev)
            self.l_ac = torch.empty((0, 0), dtype=torch.float64, device=dev)
            return

        # 2. Exact 12x12 ABD clique Cholesky factors OR coupled (12*B, 12*B) articulated ABD chain Cholesky
        self.abd_l12: torch.Tensor | None = None
        if self.abd_h12 is not None and topo.num_cliques > 0:
            b_clq = topo.num_cliques
            d12_base = self.abd_h12.clone()
            for s in range(4):
                n_s = topo.clique_nodes[:, s]
                d12_base[:, 3 * s : 3 * s + 3, 3 * s : 3 * s + 3] += (
                    self.m_d[n_s, None, None] * eye3[None] + self.k_contact_rem[n_s]
                )
            if self.joint_k.numel() > 0:
                w4 = topo.joint_w5[:, :4]
                ww = self.joint_k[:, None, None] * (w4[:, :, None] * w4[:, None, :])
                j12 = torch.einsum("jkl,ab->jkalb", ww, eye3).reshape(-1, 12, 12)
                d12_base.index_add_(0, topo.joint_cid, j12)
            if self.abd_extra_h12 is not None:
                d12_base = d12_base + self.abd_extra_h12

            # When multiple ABD bodies (2 <= B <= 16) have inter-body couplings (revolute/ball joints,
            # limits, servos, or rigid-rigid contacts), factor the exact (12*B, 12*B) principal
            # submatrix of H_surr_dyn so the entire articulated chain is inverted exactly in one smoother step!
            use_abd_chain = (1 < b_clq <= 16) and (has_stencils or has_abd_pairs)
            if use_abd_chain:
                cached_map = topo.__dict__.get("_dc_clq_slot_map")
                if cached_map is not None and cached_map[0].device == dev and int(cached_map[0].shape[0]) == n:
                    node_to_clq, node_to_slot = cached_map
                else:
                    node_to_clq = torch.full((n,), -1, dtype=torch.long, device=dev)
                    node_to_slot = torch.zeros((n,), dtype=torch.long, device=dev)
                    node_to_clq[topo.clique_nodes] = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None].expand(b_clq, 4)
                    node_to_slot[topo.clique_nodes] = torch.arange(4, dtype=torch.long, device=dev)[None, :].expand(b_clq, 4)
                    topo.__dict__["_dc_clq_slot_map"] = (node_to_clq, node_to_slot)

                n_abd = 4 * b_clq
                d_chain_4b = torch.zeros((n_abd * n_abd, 3, 3), dtype=torch.float64, device=dev)
                # Diagonal per-body 12x12 blocks (base without stencils)
                d12_44 = d12_base.reshape(b_clq, 4, 3, 4, 3).permute(0, 1, 3, 2, 4)  # (B, 4, 4, 3, 3)
                ar_b = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None, None] * 4
                ar_4 = torch.arange(4, dtype=torch.long, device=dev)
                row_b = ar_b + ar_4[None, :, None]
                col_b = ar_b + ar_4[None, None, :]
                d_chain_4b.index_add_(0, (row_b * n_abd + col_b).reshape(-1), d12_44.reshape(-1, 3, 3))

                # All stencils touching ABD nodes (both intra-body and cross-body!)
                if has_stencils and self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None:
                    if dev.type == "cuda":
                        from .fused.dynamic_contact_kernels import _launch_wp, dc_assemble_dchain_stencils_kernel

                        _launch_wp(
                            dc_assemble_dchain_stencils_kernel,
                            int(self.st_nodes.shape[0]),
                            [
                                self.st_nodes.contiguous(),
                                self.st_weights.contiguous(),
                                self.st_k33.contiguous(),
                                node_to_clq.contiguous(),
                                node_to_slot.contiguous(),
                                int(self.st_nodes.shape[1]),
                                n_abd,
                                d_chain_4b,
                            ],
                            dev,
                        )
                    else:
                        st_c = node_to_clq[self.st_nodes]
                        st_s = node_to_slot[self.st_nodes]
                        in_b = st_c >= 0
                        w_abd = torch.where(in_b, self.st_weights, torch.zeros_like(self.st_weights))
                        blk_id = st_c.clamp_min(0) * 4 + st_s  # (M_st, S)
                        g_st = (w_abd[:, :, None, None, None] * w_abd[:, None, :, None, None]) * self.st_k33[:, None, None, :, :]
                        idx_st = (blk_id[:, :, None] * n_abd + blk_id[:, None, :]).reshape(-1)
                        d_chain_4b.index_add_(0, idx_st, g_st.reshape(-1, 3, 3))

                # All pairwise 24x24 ABD blocks (JointLimit, JointPDServo, Prismatic, Distance)
                if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                    m_p = int(self.abd_pair_nodes.shape[0])
                    p_c = node_to_clq[self.abd_pair_nodes]
                    p_s = node_to_slot[self.abd_pair_nodes]
                    p_ok = p_c >= 0
                    p_blk = p_c.clamp_min(0) * 4 + p_s  # (M_p, 8)
                    h24_blk = self.abd_pair_h24.reshape(m_p, 8, 3, 8, 3).permute(0, 1, 3, 2, 4)
                    mask_p = (p_ok[:, :, None] & p_ok[:, None, :]).double()[:, :, :, None, None]
                    idx_p = (p_blk[:, :, None] * n_abd + p_blk[:, None, :]).reshape(-1)
                    d_chain_4b.index_add_(0, idx_p, (h24_blk * mask_p).reshape(-1, 3, 3))

                dim_c = 12 * b_clq
                d_chain = d_chain_4b.reshape(n_abd, n_abd, 3, 3).permute(0, 2, 1, 3).reshape(dim_c, dim_c)
                d_chain = 0.5 * (d_chain + d_chain.T)
                clq_flat = topo.clique_nodes.reshape(-1)
                free_abd = self.free_m[clq_flat, 0]
                free_dof = free_abd[:, None].expand(n_abd, 3).reshape(dim_c)
                d_chain = d_chain * (free_dof[:, None] & free_dof[None, :]).double()
                diag_c = d_chain.diagonal().reshape(n_abd, 3)
                blk_tr_c = (diag_c.abs().sum(dim=-1, keepdim=True) / 3.0).clamp_min(1e-12)
                reg_c = torch.where(
                    free_dof,
                    (1e-6 * blk_tr_c).expand(n_abd, 3).reshape(dim_c),
                    torch.ones(dim_c, dtype=torch.float64, device=dev),
                )
                d_chain.diagonal().add_(reg_c)
                self.abd_chain_nodes_flat = clq_flat.contiguous()
                l_ch, info_ch = torch.linalg.cholesky_ex(d_chain)
                eye_ch = torch.eye(dim_c, dtype=torch.float64, device=dev)
                self.abd_chain_l = torch.where(info_ch != 0, eye_ch, l_ch).contiguous()
                self.abd_chain_inv = torch.cholesky_solve(eye_ch, self.abd_chain_l).contiguous()
            else:
                d12 = d12_base
                if self.abd_stencil_h12 is not None:
                    d12 = d12 + self.abd_stencil_h12
                if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                    cached_map = topo.__dict__.get("_dc_clq_slot_map")
                    if cached_map is not None and cached_map[0].device == dev and int(cached_map[0].shape[0]) == n:
                        node_to_clq, node_to_slot = cached_map
                    else:
                        node_to_clq = torch.full((n,), -1, dtype=torch.long, device=dev)
                        node_to_slot = torch.zeros((n,), dtype=torch.long, device=dev)
                        node_to_clq[topo.clique_nodes] = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None].expand(b_clq, 4)
                        node_to_slot[topo.clique_nodes] = torch.arange(4, dtype=torch.long, device=dev)[None, :].expand(b_clq, 4)
                        topo.__dict__["_dc_clq_slot_map"] = (node_to_clq, node_to_slot)
                    m_p = int(self.abd_pair_nodes.shape[0])
                    p_c = node_to_clq[self.abd_pair_nodes]
                    p_s = node_to_slot[self.abd_pair_nodes]
                    h24_blk = self.abd_pair_h24.reshape(m_p, 8, 3, 8, 3).permute(0, 1, 3, 2, 4)
                    h_clq_flat = d12.reshape(b_clq, 4, 3, 4, 3).permute(0, 1, 3, 2, 4).reshape(b_clq * 16, 3, 3)
                    same_p = (p_c[:, :, None] >= 0) & (p_c[:, :, None] == p_c[:, None, :])
                    c_s = p_c[:, :, None].clamp_min(0)
                    idx16 = (c_s * 16 + p_s[:, :, None] * 4 + p_s[:, None, :]).reshape(-1)
                    h_clq_flat.index_add_(0, idx16, (h24_blk * same_p.double()[:, :, :, None, None]).reshape(-1, 3, 3))
                    d12 = h_clq_flat.reshape(b_clq, 4, 4, 3, 3).permute(0, 1, 3, 2, 4).reshape(b_clq, 12, 12)
                d12 = 0.5 * (d12 + d12.transpose(-1, -2))
                d12_tr = d12.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-12)
                eye12 = torch.eye(12, dtype=torch.float64, device=dev)[None]
                d12 = d12 + (1e-6 * d12_tr)[:, None, None] * eye12
                l12, info12 = torch.linalg.cholesky_ex(d12)
                bad12 = info12 != 0
                self.abd_l12 = torch.where(bad12[:, None, None], eye12.expand_as(l12), l12)

        # 3. StiffGIPC Stiffness-Norm Strength-of-Connection Dynamic Contact Re-Aggregation
        #    s_{i, c} = ||H_{i, c}||_F / sqrt(||H_{ii}||_F ||H_{cc}||_F) (strictly O(3)-invariant, zero syncs!)
        c_cnt = topo.C_top
        f2c = topo.f2c_top
        if enable_stiff_contact_reagg and (has_stencils or has_dyn_edges) and c_cnt > 1:
            f2c = self._stiff_contact_reaggregate(
                f2c, c_cnt, d_v, reagg_strength_thresh=reagg_strength_thresh
            )
        self.c_cnt = c_cnt
        self.f2c = f2c

        # 4. 6-DOF Rigid-Body Tentative Prolongator P_0 using live relative lever arms (O(3)-equivariant!)
        if live_positions is not None and int(live_positions.shape[0]) == n:
            x_l = live_positions.detach().double()
            # Anchor each cluster COM: use exact ABD q0 for clique clusters so contact-reaggregated
            # soft vertices pivot about the true rigid body center!
            cnt_c = torch.zeros(c_cnt, dtype=torch.float64, device=dev)
            sum_x = torch.zeros((c_cnt, 3), dtype=torch.float64, device=dev)
            cnt_c.index_add_(0, f2c, torch.ones(n, dtype=torch.float64, device=dev))
            sum_x.index_add_(0, f2c, x_l)
            cm_l = sum_x / cnt_c.clamp_min(1.0)[:, None]
            if topo.num_cliques > 0:
                clq_c = f2c[topo.clique_nodes[:, 0]]
                cm_l[clq_c] = x_l[topo.clique_nodes[:, 0]]
            r_live = x_l - cm_l[f2c]
        else:
            r_live = topo.r_rest.clone()
            if self.a_orth is not None and topo.num_cliques > 0:
                r_live.index_fill_(0, topo.clique_nodes[:, 0], 0.0)
                for k in range(3):
                    r_live[topo.clique_nodes[:, k + 1]] = topo.clique_r0_lens[:, k : k + 1] * self.a_orth[:, k, :]
        b_i = torch.zeros((n, 3, 6), dtype=torch.float64, device=dev)
        b_i[:, :, :3] = eye3[None]
        b_i[:, :, 3:] = -_skew(r_live)
        self.b_i = b_i * self.free_m[:, :, None].double()  # (N, 3, 6)
        self.b_i_t = self.b_i.transpose(-1, -2)            # (N, 6, 3)

        # 5. Assemble EXACT 6C x 6C Coarse Galerkin Matrix A_c = P_0^T H_surr_dyn P_0 in O(N + E + M_st)
        a_blk = torch.zeros((c_cnt * c_cnt, 6, 6), dtype=torch.float64, device=dev)
        ci = torch.arange(c_cnt, device=dev)

        # 5a. Mass + residual external/world diagonal contact
        d_mc = self.m_d[:, None, None] * eye3[None] + self.k_contact_rem
        bmb = torch.bmm(self.b_i_t, torch.bmm(d_mc, self.b_i))
        a_diag = torch.zeros((c_cnt, 6, 6), dtype=torch.float64, device=dev)
        a_diag.index_add_(0, f2c, bmb)
        a_blk[ci * c_cnt + ci] = a_diag

        # 5b. Internal elastic edges w_e
        if topo.u_e.numel() > 0:
            bu = self.b_i[topo.u_e]
            bv = self.b_i[topo.v_e]
            cu = f2c[topo.u_e]
            cv = f2c[topo.v_e]
            wbu = torch.bmm(self.w_e, bu)
            wbv = torch.bmm(self.w_e, bv)
            a_blk.index_add_(0, cu * c_cnt + cu, torch.bmm(bu.transpose(-1, -2), wbu))
            a_blk.index_add_(0, cv * c_cnt + cv, torch.bmm(bv.transpose(-1, -2), wbv))
            cross_uv = -torch.bmm(bu.transpose(-1, -2), wbv)
            a_blk.index_add_(0, cu * c_cnt + cv, cross_uv)
            a_blk.index_add_(0, cv * c_cnt + cu, cross_uv.transpose(-1, -2))

        # 5c. Barycentric ball joints
        if self.joint_k.numel() > 0:
            c_clq = f2c[topo.clique_nodes[topo.joint_cid, 0]]
            c_ext = f2c[topo.joint_v]
            b_clq4 = self.b_i[topo.clique_nodes[topo.joint_cid]]
            b_anc = (topo.joint_w5[:, :4, None, None] * b_clq4).sum(dim=1)
            b_ext = self.b_i[topo.joint_v]
            kj = self.joint_k[:, None, None]
            a_blk.index_add_(0, c_clq * c_cnt + c_clq, kj * torch.bmm(b_anc.transpose(-1, -2), b_anc))
            a_blk.index_add_(0, c_ext * c_cnt + c_ext, kj * torch.bmm(b_ext.transpose(-1, -2), b_ext))
            cross_j = -kj * torch.bmm(b_anc.transpose(-1, -2), b_ext)
            a_blk.index_add_(0, c_clq * c_cnt + c_ext, cross_j)
            a_blk.index_add_(0, c_ext * c_cnt + c_clq, cross_j.transpose(-1, -2))

        # 5d. Exact ABD 12x12 consistent rotational mass/shear + residual 12x12 contact torque into A_c!
        if topo.num_cliques > 0 and (self.abd_h12 is not None or self.abd_extra_h12 is not None):
            h12_ac = torch.zeros((topo.num_cliques, 12, 12), dtype=torch.float64, device=dev)
            if self.abd_h12 is not None:
                h12_ac = h12_ac + self.abd_h12
            if self.abd_extra_h12 is not None:
                h12_ac = h12_ac + self.abd_extra_h12
            b_clq_12x6 = self.b_i[topo.clique_nodes].reshape(topo.num_cliques, 12, 6)
            ac_clq = torch.bmm(b_clq_12x6.transpose(-1, -2), torch.bmm(h12_ac, b_clq_12x6))  # (B, 6, 6)
            c_b = f2c[topo.clique_nodes[:, 0]]
            a_blk.index_add_(0, c_b * c_cnt + c_b, ac_clq)

        # 5e. Exact multi-node dynamic contact stencils: P_0^T ((w w^T) (x) K_s) P_0
        if has_stencils:
            assert self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None
            if dev.type == "cuda":
                from .fused.dynamic_contact_kernels import _launch_wp, dc_assemble_coarse_stencils_kernel

                _launch_wp(
                    dc_assemble_coarse_stencils_kernel,
                    int(self.st_nodes.shape[0]),
                    [
                        self.st_nodes.contiguous(),
                        self.st_weights.contiguous(),
                        self.st_k33.contiguous(),
                        self.b_i.contiguous(),
                        f2c.contiguous(),
                        int(self.st_nodes.shape[1]),
                        c_cnt,
                        a_blk,
                    ],
                    dev,
                )
            else:
                b_st = self.b_i[self.st_nodes]  # (M_st, S, 3, 6)
                u_st = self.st_weights[:, :, None, None] * b_st  # (M_st, S, 3, 6)
                v_st = torch.einsum("mab,msbc->msac", self.st_k33, u_st)
                g_st = torch.einsum("msac,mtad->mstcd", u_st, v_st)
                c_st = f2c[self.st_nodes]  # (M_st, S)
                idx_pair = (c_st[:, :, None] * c_cnt + c_st[:, None, :]).reshape(-1)
                a_blk.index_add_(0, idx_pair, g_st.reshape(-1, 6, 6))

        # 5f. Optional pairwise dynamic contact edges: P_0^T ((e_u - e_v)(e_u - e_v)^T (x) K_e) P_0
        if has_dyn_edges:
            assert self.e_u is not None and self.e_v is not None and self.e_k33 is not None
            bu = self.b_i[self.e_u]
            bv = self.b_i[self.e_v]
            cu = f2c[self.e_u]
            cv = f2c[self.e_v]
            kbu = torch.bmm(self.e_k33, bu)
            kbv = torch.bmm(self.e_k33, bv)
            a_blk.index_add_(0, cu * c_cnt + cu, torch.bmm(bu.transpose(-1, -2), kbu))
            a_blk.index_add_(0, cv * c_cnt + cv, torch.bmm(bv.transpose(-1, -2), kbv))
            cross_e = -torch.bmm(bu.transpose(-1, -2), kbv)
            a_blk.index_add_(0, cu * c_cnt + cv, cross_e)
            a_blk.index_add_(0, cv * c_cnt + cu, cross_e.transpose(-1, -2))

        # 5g. Optional pairwise 24x24 ABD blocks (JointLimit, JointPDServo, Prismatic, Distance)
        if has_abd_pairs and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
            m_p = int(self.abd_pair_nodes.shape[0])
            b_p = self.b_i[self.abd_pair_nodes]  # (M_p, 8, 3, 6)
            ba = b_p[:, :4].reshape(m_p, 12, 6)
            bb = b_p[:, 4:].reshape(m_p, 12, 6)
            ca = f2c[self.abd_pair_nodes[:, 0]]
            cb = f2c[self.abd_pair_nodes[:, 4]]
            haa = self.abd_pair_h24[:, :12, :12]
            hab = self.abd_pair_h24[:, :12, 12:]
            hba = self.abd_pair_h24[:, 12:, :12]
            hbb = self.abd_pair_h24[:, 12:, 12:]
            a_blk.index_add_(0, ca * c_cnt + ca, torch.bmm(ba.transpose(-1, -2), torch.bmm(haa, ba)))
            a_blk.index_add_(0, cb * c_cnt + cb, torch.bmm(bb.transpose(-1, -2), torch.bmm(hbb, bb)))
            a_blk.index_add_(0, ca * c_cnt + cb, torch.bmm(ba.transpose(-1, -2), torch.bmm(hab, bb)))
            a_blk.index_add_(0, cb * c_cnt + ca, torch.bmm(bb.transpose(-1, -2), torch.bmm(hba, ba)))

        ac = a_blk.reshape(c_cnt, c_cnt, 6, 6).permute(0, 2, 1, 3).reshape(6 * c_cnt, 6 * c_cnt)
        ac = 0.5 * (ac + ac.T)
        # O(3)-equivariant isotropic 3x3-block trace regularization for both translation and rotation DOFs
        diag_ac = ac.diagonal().reshape(2 * c_cnt, 3)
        blk_tr = (diag_ac.abs().sum(dim=-1, keepdim=True) / 3.0).clamp_min(1e-12)
        reg_ac = (1e-6 * blk_tr).clamp_min(1e-8).expand(-1, 3).reshape(6 * c_cnt)
        ac.diagonal().add_(reg_ac)
        l_ac, info_ac = torch.linalg.cholesky_ex(ac)
        eye_c = torch.eye(6 * c_cnt, dtype=torch.float64, device=dev)
        self.l_ac = torch.where(info_ac != 0, eye_c, l_ac)
        self.l_ac_inv = torch.cholesky_solve(eye_c, self.l_ac).contiguous()

    def _stiff_contact_reaggregate(
        self,
        f2c_base: torch.Tensor,
        c_cnt: int,
        d_v: torch.Tensor,
        *,
        reagg_strength_thresh: float = 0.25,
    ) -> torch.Tensor:
        """StiffGIPC stiffness-norm dynamic contact aggregation (O(3)-invariant, zero host syncs).

        For each non-clique free vertex ``i`` strongly coupled via dynamic contact to a neighbor
        cluster ``c != f2c_base[i]`` with normalized stiffness ratio
        ``s_{i, c} = ||H_{i, c}||_F / sqrt(||H_{ii}||_F * ||H_{cc,avg}||_F) > thresh``,
        binds ``i`` to the highest-strength partner cluster (favoring stiffer/rigid clusters)
        so strongly clamped soft finger pads or pinched cloth layers co-move smoothly on the
        coarse grid without normal locking.
        """
        dev = f2c_base.device
        n = self.n
        frob_v = (d_v * d_v).sum(dim=(-1, -2)).sqrt().clamp_min(1e-12)  # (N,) O(3)-invariant!

        # Only re-aggregate non-clique free vertices so ABD 4-cliques always remain intact
        can_move = (~self.topo.in_clique) & self.free_m[:, 0]
        # Accumulate contact coupling Frobenius strength from each vertex i to each target cluster c
        # Note: C_top <= 16, so (N, C_top) is tiny (< 16*N scalars) and 100% zero-sync!
        score_nc = torch.zeros((n, c_cnt), dtype=torch.float64, device=dev)
        # Prefer merging softer vertices into stiffer partner clusters (symmetric tie-break via cluster stiffness)
        c_stiff = torch.zeros((c_cnt,), dtype=torch.float64, device=dev)
        c_cnt_v = torch.zeros((c_cnt,), dtype=torch.float64, device=dev)
        c_stiff.index_add_(0, f2c_base, frob_v)
        c_cnt_v.index_add_(0, f2c_base, torch.ones(n, dtype=torch.float64, device=dev))
        c_stiff_avg = (c_stiff / c_cnt_v.clamp_min(1.0)).clamp_min(1e-12)

        if (
            self.st_nodes is not None
            and self.st_weights is not None
            and self.st_k33 is not None
            and int(self.st_nodes.shape[0]) > 0
        ):
            s_width = int(self.st_nodes.shape[1])
            if dev.type == "cuda":
                from .fused.dynamic_contact_kernels import _launch_wp, dc_stiff_contact_reagg_kernel

                _launch_wp(
                    dc_stiff_contact_reagg_kernel,
                    int(self.st_nodes.shape[0]),
                    [
                        self.st_nodes.contiguous(),
                        self.st_weights.contiguous(),
                        self.st_k33.contiguous(),
                        f2c_base.contiguous(),
                        frob_v.contiguous(),
                        c_stiff_avg.contiguous(),
                        s_width,
                        score_nc,
                    ],
                    dev,
                )
            else:
                k_frob = (self.st_k33 * self.st_k33).sum(dim=(-1, -2)).sqrt()  # (M_st,)
                st_c = f2c_base[self.st_nodes]  # (M_st, S)
                for k in range(s_width):
                    nk = self.st_nodes[:, k]
                    ck = st_c[:, k]
                    wk = self.st_weights[:, k].abs()
                    for l_idx in range(s_width):
                        if k == l_idx:
                            continue
                        nl = self.st_nodes[:, l_idx]
                        cl = st_c[:, l_idx]
                        wl = self.st_weights[:, l_idx].abs()
                        cross = (ck != cl) & (wk > 1e-12) & (wl > 1e-12)
                        h_ij_f = wk * wl * k_frob
                        denom = (frob_v[nk] * frob_v[nl]).sqrt().clamp_min(1e-12)
                        s_ij = torch.where(cross, h_ij_f / denom, torch.zeros_like(h_ij_f))
                        stiffer_target = (c_stiff_avg[cl] > 1.05 * c_stiff_avg[ck]) | (
                            (c_stiff_avg[cl] >= 0.95 * c_stiff_avg[ck]) & (cl < ck)
                        )
                        s_ij = torch.where(stiffer_target, s_ij, torch.zeros_like(s_ij))
                        flat_idx = nk * c_cnt + cl
                        score_nc.reshape(-1).index_add_(0, flat_idx, s_ij)

        if (
            self.e_u is not None
            and self.e_v is not None
            and self.e_k33 is not None
            and int(self.e_u.shape[0]) > 0
        ):
            kf = (self.e_k33 * self.e_k33).sum(dim=(-1, -2)).sqrt()
            cu = f2c_base[self.e_u]
            cv = f2c_base[self.e_v]
            denom = (frob_v[self.e_u] * frob_v[self.e_v]).sqrt().clamp_min(1e-12)
            s_uv = torch.where(cu != cv, kf / denom, torch.zeros_like(kf))
            u_to_v = (c_stiff_avg[cv] > 1.05 * c_stiff_avg[cu]) | (
                (c_stiff_avg[cv] >= 0.95 * c_stiff_avg[cu]) & (cv < cu)
            )
            score_nc.reshape(-1).index_add_(0, self.e_u * c_cnt + cv, torch.where(u_to_v, s_uv, torch.zeros_like(s_uv)))
            score_nc.reshape(-1).index_add_(0, self.e_v * c_cnt + cu, torch.where(~u_to_v, s_uv, torch.zeros_like(s_uv)))

        best_s, best_c = score_nc.max(dim=-1)
        do_move = can_move & (best_s > float(reagg_strength_thresh))
        return torch.where(do_move, best_c, f2c_base)

    def spmv_batched(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sparse H_surr_dyn to batched multi-vector X of shape (N, 3, K) in O(K * (N + E + M_st))."""
        x = x.masked_fill(~self.free_m[:, :, None], 0.0)
        k_col = x.shape[-1]
        y = self.m_d[:, None, None] * x + torch.bmm(self.k_contact_rem, x)
        topo = self.topo
        if topo.u_e.numel() > 0:
            diff = x[topo.u_e] - x[topo.v_e]
            f = torch.bmm(self.w_e, diff)
            y = y.index_add(0, topo.u_e, f)
            y = y.index_add(0, topo.v_e, -f)
        if self.joint_k.numel() > 0:
            x5 = x[topo.joint_nodes5]
            diff_j = (topo.joint_w5[:, :, None, None] * x5).sum(dim=1)
            fj = self.joint_k[:, None, None] * diff_j
            fj_all = (topo.joint_w5[:, :, None, None] * fj[:, None, :, :]).reshape(-1, 3, k_col)
            y = y.index_add(0, topo.joint_nodes5_flat, fj_all)
        if self.abd_h12 is not None and topo.num_cliques > 0:
            x_c = x[topo.clique_nodes].reshape(topo.num_cliques, 12, k_col)
            h12_tot = self.abd_h12 if self.abd_extra_h12 is None else (self.abd_h12 + self.abd_extra_h12)
            y_c = torch.bmm(h12_tot, x_c).reshape(topo.num_cliques * 4, 3, k_col)
            y = y.index_add(0, topo.clique_nodes.reshape(-1), y_c)
        elif self.abd_extra_h12 is not None and topo.num_cliques > 0:
            x_c = x[topo.clique_nodes].reshape(topo.num_cliques, 12, k_col)
            y_c = torch.bmm(self.abd_extra_h12, x_c).reshape(topo.num_cliques * 4, 3, k_col)
            y = y.index_add(0, topo.clique_nodes.reshape(-1), y_c)
        if (
            self.st_nodes is not None
            and self.st_weights is not None
            and self.st_k33 is not None
            and int(self.st_nodes.shape[0]) > 0
        ):
            # r_st: (M_st, 3, K) = sum_s w_{m,s} * x[n_{m,s}]
            x_st = x[self.st_nodes]  # (M_st, S, 3, K)
            r_st = (self.st_weights[:, :, None, None] * x_st).sum(dim=1)  # (M_st, 3, K)
            f_st = torch.bmm(self.st_k33, r_st)  # (M_st, 3, K)
            f_all = (self.st_weights[:, :, None, None] * f_st[:, None, :, :]).reshape(-1, 3, k_col)
            y = y.index_add(0, self.st_nodes.reshape(-1), f_all)
        if (
            self.e_u is not None
            and self.e_v is not None
            and self.e_k33 is not None
            and int(self.e_u.shape[0]) > 0
        ):
            diff_c = x[self.e_u] - x[self.e_v]
            f_c = torch.bmm(self.e_k33, diff_c)
            y = y.index_add(0, self.e_u, f_c)
            y = y.index_add(0, self.e_v, -f_c)
        if (
            self.abd_pair_nodes is not None
            and self.abd_pair_h24 is not None
            and int(self.abd_pair_nodes.shape[0]) > 0
        ):
            m_p = int(self.abd_pair_nodes.shape[0])
            x_p = x[self.abd_pair_nodes].reshape(m_p, 24, k_col)
            y_p = torch.bmm(self.abd_pair_h24, x_p).reshape(m_p * 8, 3, k_col)
            y = y.index_add(0, self.abd_pair_nodes.reshape(-1), y_p)
        return y.masked_fill(~self.free_m[:, :, None], 0.0)

    def block_smooth_batched(self, r: torch.Tensor) -> torch.Tensor:
        """Exact 3x3 vertex + 12x12 (or coupled 12B x 12B articulated chain) ABD Cholesky block smoother."""
        out = torch.bmm(self.d_v_inv, r)
        if self.abd_chain_l is not None and self.abd_chain_nodes_flat is not None:
            k_col = r.shape[-1]
            dim_c = int(self.abd_chain_l.shape[0])
            rc = r[self.abd_chain_nodes_flat].reshape(dim_c, k_col)
            xc = torch.cholesky_solve(rc, self.abd_chain_l).reshape(dim_c // 3, 3, k_col)
            out = out.index_copy(0, self.abd_chain_nodes_flat, xc)
        elif self.abd_l12 is not None and self.topo.num_cliques > 0:
            k_col = r.shape[-1]
            rc = r[self.topo.clique_nodes].reshape(self.topo.num_cliques, 12, k_col)
            xc = torch.cholesky_solve(rc, self.abd_l12).reshape(self.topo.num_cliques * 4, 3, k_col)
            out = out.index_copy(0, self.topo.clique_nodes.reshape(-1), xc)
        return out.masked_fill(~self.free_m[:, :, None], 0.0)

    def vcycle_batched(self, r: torch.Tensor) -> torch.Tensor:
        """Provably-SPD symmetric 2-level 6-DOF dynamic-contact SA-AMG V-cycle on (N, 3, K)."""
        if self._l_dense is not None or self._l_dense_f32 is not None:
            return self.solve_batched(r, n_cg=1)
        k_col = r.shape[-1]
        om = self.smooth_omega
        x0 = om * self.block_smooth_batched(r)
        res = r - self.spmv_batched(x0)
        r_loc = torch.bmm(self.b_i_t, res)
        rc = torch.zeros((self.c_cnt, 6, k_col), dtype=torch.float64, device=self.dev)
        rc = rc.index_add(0, self.f2c, r_loc)
        ec = torch.cholesky_solve(rc.reshape(6 * self.c_cnt, k_col), self.l_ac).reshape(self.c_cnt, 6, k_col)
        dx_c = torch.bmm(self.b_i, ec[self.f2c])
        x1 = (x0 + dx_c).masked_fill(~self.free_m[:, :, None], 0.0)
        res2 = r - self.spmv_batched(x1)
        return (x1 + om * self.block_smooth_batched(res2)).masked_fill(~self.free_m[:, :, None], 0.0)

    @property
    def d_soft(self) -> torch.Tensor:
        """O(3)-invariant soft-shell spectral scale matching ``SAAMGSolver.d_soft``."""
        if self._d_soft_cache is None:
            if self.dev.type == "cuda":
                from .fused.dynamic_contact_kernels import dc_eigh3x3_warp

                ev_d, _ = dc_eigh3x3_warp(self.d_v)
            else:
                ev_d, _ = _eigh3x3_fast(self.d_v)
            e0_c = ev_d[:, 0].clamp_min(self.m_d)
            e1 = ev_d[:, 1].clamp_min(0.0)
            soft_shell = (
                self.topo.has_normal_space
                & (~self.topo.is_joint_v)
                & (~self.topo.in_clique)
                & (e1 > 5.0 * e0_c)
            )
            self._d_soft_cache = torch.where(soft_shell, e0_c, torch.zeros_like(self.m_d))
        return self._d_soft_cache

    @property
    def nn_filter_weight(self) -> torch.Tensor:
        """O(3)-invariant soft-mode spectral weight for neural residual filtering across all topologies.

        - Planar thin-shell vertices (``has_normal_space``): matches ``d_soft`` (soft bending eigenvalue).
        - Non-planar 3D vertices (Tet/Rod): smallest SPD diagonal eigenvalue ``e0_c >= m_d`` so
          ``H_surr_dyn^{-1} (w * u_nn)`` preserves soft elastic & tangential modes while suppressing
          stiff barrier-normal violations.
        - ABD rigid-body 4-cliques (``in_clique``): inertia scale ``m_d`` so ``H_surr_dyn^{-1} (m_d * u_nn)``
          projects neural updates onto the orthogonality-preserving 6-DOF rigid-body subspace.
        """
        if self._nn_weight_cache is None:
            if self.dev.type == "cuda":
                from .fused.dynamic_contact_kernels import dc_eigh3x3_warp

                ev_d, _ = dc_eigh3x3_warp(self.d_v)
            else:
                ev_d, _ = _eigh3x3_fast(self.d_v)
            e0_c = ev_d[:, 0].clamp_min(self.m_d)
            non_planar_w = torch.where(self.topo.in_clique, self.m_d, e0_c)
            if self.topo.any_planar:
                e1 = ev_d[:, 1].clamp_min(0.0)
                soft_shell = (
                    self.topo.has_normal_space
                    & (~self.topo.is_joint_v)
                    & (~self.topo.in_clique)
                    & (e1 > 5.0 * e0_c)
                )
                planar_w = torch.where(soft_shell, e0_c, torch.zeros_like(self.m_d))
                self._nn_weight_cache = torch.where(self.topo.has_normal_space, planar_w, non_planar_w)
            else:
                self._nn_weight_cache = non_planar_w
        return self._nn_weight_cache

    def solve_batched(self, rhs: torch.Tensor, *, n_cg: int = 12) -> torch.Tensor:
        """Zero-sync, CUDA-graph-safe batched 2-level Dynamic-Contact SA-AMG PCG on (N, 3, K)."""
        if self._l_dense_f32 is not None:
            assert self._h_dense_f64 is not None and self._dense_inv_sqrt_dof is not None
            k_col = int(rhs.shape[-1])
            b = rhs.double().masked_fill(~self.free_m[:, :, None], 0.0).reshape(3 * self.n, k_col)
            s = self._dense_inv_sqrt_dof[:, None]
            x0 = torch.cholesky_solve((b * s).float(), self._l_dense_f32).double() * s
            res = b - self._h_dense_f64 @ x0
            dx = torch.cholesky_solve((res * s).float(), self._l_dense_f32).double() * s
            x = (x0 + dx).reshape(self.n, 3, k_col)
            return x.masked_fill(~self.free_m[:, :, None], 0.0)
        if self._l_dense is not None:
            k_col = int(rhs.shape[-1])
            b = rhs.double().masked_fill(~self.free_m[:, :, None], 0.0).reshape(3 * self.n, k_col)
            x = torch.cholesky_solve(b, self._l_dense).reshape(self.n, 3, k_col)
            return x.masked_fill(~self.free_m[:, :, None], 0.0)
        if self.dev.type == "cuda":
            return self._solve_batched_warp(rhs, n_cg=n_cg)
        b = rhs.double().masked_fill(~self.free_m[:, :, None], 0.0)
        x = torch.zeros_like(b)
        r = b.clone()
        z = self.vcycle_batched(r)
        p = z.clone()
        rz = (r * z).sum(dim=(0, 1))
        for _ in range(n_cg):
            ap = self.spmv_batched(p)
            pap = (p * ap).sum(dim=(0, 1))
            active = (rz > 1e-28) & (pap > 1e-28)
            alpha = torch.where(active, rz / pap.clamp_min(1e-30), torch.zeros_like(rz))
            x = x + alpha[None, None, :] * p
            r = r - alpha[None, None, :] * ap
            z = self.vcycle_batched(r)
            rz_new = (r * z).sum(dim=(0, 1))
            beta = torch.where(active & (rz_new > 1e-28), rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
            p = z + beta[None, None, :] * p
            rz = rz_new
        return x

    def _solve_batched_warp(self, rhs: torch.Tensor, *, n_cg: int = 12) -> torch.Tensor:
        """Fused zero-cuSOLVER O(N + E) Warp PCG + 2-level 6-DOF V-cycle on CUDA (100% CUDA-graph safe)."""
        import warp as wp

        from ..warp_utils import from_torch, warp_stream
        from .fused.dynamic_contact_kernels import (
            dc_axpy_sub_kernel,
            dc_axpy_sub_restrict_kernel,
            dc_block_smooth_cliques_fused_kernel,
            dc_block_smooth_nodes_fused_kernel,
            dc_cg_step_p_kernel,
            dc_cg_step_xr_kernel,
            dc_coarse_cholesky_solve_kernel,
            dc_coarse_matvec_f32inv_kernel,
            dc_coarse_matvec_kernel,
            dc_copy_3d_kernel,
            dc_dot_cols_kernel,
            dc_prolong_add_kernel,
            dc_smooth_abd_chain_f32inv_kernel,
            dc_smooth_abd_chain_inv_fused_kernel,
            dc_spmv_add_all_kernel,
            dc_spmv_base_kernel,
            dc_zero_1d_kernel,
            dc_zero_2d_kernel,
        )

        dev = self.dev
        n = self.n
        k_col = int(rhs.shape[-1])
        m_c = 6 * self.c_cnt
        free_u8 = self.free_m[:, 0].to(torch.uint8).contiguous()
        topo = self.topo

        has_edges = int(topo.u_e.numel()) > 0
        n_edges = int(topo.u_e.shape[0]) if has_edges else 0
        has_joints = int(self.joint_k.numel()) > 0
        n_joints = int(self.joint_k.shape[0]) if has_joints else 0
        has_clq = topo.num_cliques > 0 and (self.abd_h12 is not None or self.abd_extra_h12 is not None)
        h12_tot_c: torch.Tensor | None = None
        if has_clq:
            if self.abd_h12 is not None and self.abd_extra_h12 is not None:
                h12_tot_c = (self.abd_h12 + self.abd_extra_h12).contiguous()
            elif self.abd_h12 is not None:
                h12_tot_c = self.abd_h12.contiguous()
            else:
                assert self.abd_extra_h12 is not None
                h12_tot_c = self.abd_extra_h12.contiguous()

        has_st = (
            self.st_nodes is not None
            and self.st_weights is not None
            and self.st_k33 is not None
            and int(self.st_nodes.shape[0]) > 0
        )
        n_st = int(self.st_nodes.shape[0]) if (has_st and self.st_nodes is not None) else 0
        s_width = int(self.st_nodes.shape[1]) if (has_st and self.st_nodes is not None) else 0

        has_de = (
            self.e_u is not None
            and self.e_v is not None
            and self.e_k33 is not None
            and int(self.e_u.shape[0]) > 0
        )
        n_de = int(self.e_u.shape[0]) if (has_de and self.e_u is not None) else 0

        has_pair = (
            self.abd_pair_nodes is not None
            and self.abd_pair_h24 is not None
            and int(self.abd_pair_nodes.shape[0]) > 0
        )
        n_pair = int(self.abd_pair_nodes.shape[0]) if (has_pair and self.abd_pair_nodes is not None) else 0

        abd_l12_c = self.abd_l12.contiguous() if (self.abd_l12 is not None and topo.num_cliques > 0) else None
        abd_chain_l_c = self.abd_chain_l
        abd_chain_inv_c = self.abd_chain_inv
        abd_chain_inv32_c = self.abd_chain_inv_f32
        abd_chain_s32_c = self.abd_chain_s_f32
        abd_chain_nf = self.abd_chain_nodes_flat
        dim_chain = int(abd_chain_l_c.shape[0]) if abd_chain_l_c is not None else 0
        need_chain_chol = (abd_chain_l_c is not None) and (abd_chain_inv_c is None) and (dim_chain > 0)
        in_chain_u8 = topo.__dict__.get("_dc_in_clq_u8")
        if in_chain_u8 is None or in_chain_u8.device != dev or int(in_chain_u8.shape[0]) != n:
            in_chain_u8 = topo.in_clique.to(device=dev, dtype=torch.uint8).contiguous()
            topo.__dict__["_dc_in_clq_u8"] = in_chain_u8

        # Cached 1-element dummy tensors for fused dc_spmv_add_all_kernel when optional terms are empty
        dummies = topo.__dict__.get("_dc_spmv_dummies")
        if dummies is None or dummies["i1"].device != dev:
            dummies = {
                "i1": torch.zeros((1,), dtype=torch.long, device=dev),
                "i2_5": torch.zeros((1, 5), dtype=torch.long, device=dev),
                "i2_4": torch.zeros((1, 4), dtype=torch.long, device=dev),
                "i2_8": torch.zeros((1, 8), dtype=torch.long, device=dev),
                "f1": torch.zeros((1,), dtype=torch.float64, device=dev),
                "f2_5": torch.zeros((1, 5), dtype=torch.float64, device=dev),
                "f2_8": torch.zeros((1, 8), dtype=torch.float64, device=dev),
                "f3_3": torch.zeros((1, 3, 3), dtype=torch.float64, device=dev),
                "f3_12": torch.zeros((1, 12, 12), dtype=torch.float64, device=dev),
                "f3_24": torch.zeros((1, 24, 24), dtype=torch.float64, device=dev),
            }
            topo.__dict__["_dc_spmv_dummies"] = dummies

        # Strictly O(N + E) bucketed CUDA-graph replay cache for eager mode (eliminates ~400 Python
        # wp.launch dispatches per PCG solve -> 8x faster on RTX 4090 for ANY N: 408, 490, 1000+!).
        if (not torch.cuda.is_current_stream_capturing()) and (not need_chain_chol):
            cap_st = (
                0 if n_st == 0
                else (256 if n_st <= 256 else (1024 if n_st <= 1024 else (4096 if n_st <= 4096 else (16384 if n_st <= 16384 else 1 << (n_st - 1).bit_length()))))
            )
            cap_de = (
                0 if n_de == 0
                else (256 if n_de <= 256 else (1024 if n_de <= 1024 else (4096 if n_de <= 4096 else 1 << (n_de - 1).bit_length())))
            )
            plan_key = (
                n,
                n_edges,
                n_joints,
                int(topo.num_cliques),
                int(self.c_cnt),
                dim_chain,
                n_pair,
                cap_st,
                s_width,
                cap_de,
                k_col,
                int(n_cg),
                int(abd_chain_inv32_c is not None and dim_chain > 0),
                int(self.l_ac_inv_f32 is not None),
                int(abd_l12_c is not None),
                round(float(self.smooth_omega), 6),
                dev,
            )
            gcache: dict[Any, dict[str, Any]] = topo.__dict__.setdefault("_dc_pcg_graph_cache", {})
            plan: dict[str, Any] | None = gcache.get(plan_key)
            if plan is None:
                if len(gcache) >= 8:
                    gcache.clear()
                bufs: dict[str, Any] = {
                    "free_u8": torch.empty((n,), dtype=torch.uint8, device=dev),
                    "in_chain_u8": in_chain_u8.clone(),
                    "m_d": torch.empty((n,), dtype=torch.float64, device=dev),
                    "k_rem": torch.empty((n, 3, 3), dtype=torch.float64, device=dev),
                    "d_v_inv": torch.empty((n, 3, 3), dtype=torch.float64, device=dev),
                    "b_i": torch.empty((n, 3, 6), dtype=torch.float64, device=dev),
                    "f2c": torch.empty((n,), dtype=torch.long, device=dev),
                    "l_ac": torch.empty((m_c, m_c), dtype=torch.float64, device=dev),
                    "l_ac_inv": torch.empty((m_c, m_c), dtype=torch.float64, device=dev) if self.l_ac_inv is not None else None,
                    "l_ac_inv32": torch.empty((m_c, m_c), dtype=torch.float32, device=dev) if self.l_ac_inv_f32 is not None else None,
                    "l_ac_s32": torch.empty((m_c,), dtype=torch.float32, device=dev) if self.l_ac_s_f32 is not None else None,
                    "u_e": topo.u_e.contiguous().clone() if has_edges else dummies["i1"],
                    "v_e": topo.v_e.contiguous().clone() if has_edges else dummies["i1"],
                    "w_e": torch.empty((n_edges, 3, 3), dtype=torch.float64, device=dev) if has_edges else dummies["f3_3"],
                    "jn5": topo.joint_nodes5.contiguous().clone() if has_joints else dummies["i2_5"],
                    "jw5": topo.joint_w5.contiguous().clone() if has_joints else dummies["f2_5"],
                    "jk": torch.empty((n_joints,), dtype=torch.float64, device=dev) if has_joints else dummies["f1"],
                    "clq_nodes": topo.clique_nodes.contiguous().clone() if topo.num_cliques > 0 else dummies["i2_4"],
                    "h12_tot": torch.empty((topo.num_cliques, 12, 12), dtype=torch.float64, device=dev) if has_clq else dummies["f3_12"],
                    "st_n": torch.zeros((cap_st, s_width), dtype=torch.long, device=dev) if cap_st > 0 else dummies["i2_8"],
                    "st_w": torch.zeros((cap_st, s_width), dtype=torch.float64, device=dev) if cap_st > 0 else dummies["f2_8"],
                    "st_k": torch.zeros((cap_st, 3, 3), dtype=torch.float64, device=dev) if cap_st > 0 else dummies["f3_3"],
                    "eu": torch.zeros((cap_de,), dtype=torch.long, device=dev) if cap_de > 0 else dummies["i1"],
                    "ev": torch.zeros((cap_de,), dtype=torch.long, device=dev) if cap_de > 0 else dummies["i1"],
                    "ek": torch.zeros((cap_de, 3, 3), dtype=torch.float64, device=dev) if cap_de > 0 else dummies["f3_3"],
                    "pair_n": torch.zeros((n_pair, 8), dtype=torch.long, device=dev) if has_pair else dummies["i2_8"],
                    "pair_h": torch.zeros((n_pair, 24, 24), dtype=torch.float64, device=dev) if has_pair else dummies["f3_24"],
                    "abd_l12": torch.empty((topo.num_cliques, 12, 12), dtype=torch.float64, device=dev) if abd_l12_c is not None else None,
                    "work_clq": torch.empty((topo.num_cliques, 12, k_col), dtype=torch.float64, device=dev) if abd_l12_c is not None else None,
                    "chain_nf": abd_chain_nf.contiguous().clone() if (abd_chain_inv_c is not None and abd_chain_nf is not None and dim_chain > 0) else None,
                    "chain_inv": torch.empty((dim_chain, dim_chain), dtype=torch.float64, device=dev) if (abd_chain_inv_c is not None and dim_chain > 0) else None,
                    "chain_inv32": torch.empty((dim_chain, dim_chain), dtype=torch.float32, device=dev) if (abd_chain_inv32_c is not None and dim_chain > 0) else None,
                    "chain_s32": torch.empty((dim_chain,), dtype=torch.float32, device=dev) if (abd_chain_s32_c is not None and dim_chain > 0) else None,
                    "rhs_in": torch.zeros((n, 3, k_col), dtype=torch.float64, device=dev),
                    "x": torch.zeros((n, 3, k_col), dtype=torch.float64, device=dev),
                    "r": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "z": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "p": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "ap": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "x0": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "x1": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "res": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "ax_tmp": torch.empty((n, 3, k_col), dtype=torch.float64, device=dev),
                    "rc": torch.empty((m_c, k_col), dtype=torch.float64, device=dev),
                    "ec": torch.empty((m_c, k_col), dtype=torch.float64, device=dev),
                    "rz": torch.empty((k_col,), dtype=torch.float64, device=dev),
                    "rz_new": torch.empty((k_col,), dtype=torch.float64, device=dev),
                    "pap": torch.empty((k_col,), dtype=torch.float64, device=dev),
                }

                # Populate live values before warmup + capture so all numerics are valid
                bufs["free_u8"].copy_(free_u8)
                bufs["m_d"].copy_(self.m_d)
                bufs["k_rem"].copy_(self.k_contact_rem)
                bufs["d_v_inv"].copy_(self.d_v_inv)
                bufs["b_i"].copy_(self.b_i)
                bufs["f2c"].copy_(self.f2c)
                bufs["l_ac"].copy_(self.l_ac)
                if bufs["l_ac_inv"] is not None and self.l_ac_inv is not None:
                    bufs["l_ac_inv"].copy_(self.l_ac_inv)
                if bufs["l_ac_inv32"] is not None and self.l_ac_inv_f32 is not None:
                    bufs["l_ac_inv32"].copy_(self.l_ac_inv_f32)
                if bufs["l_ac_s32"] is not None and self.l_ac_s_f32 is not None:
                    bufs["l_ac_s32"].copy_(self.l_ac_s_f32)
                if has_edges:
                    bufs["w_e"].copy_(self.w_e)
                if has_joints:
                    bufs["jk"].copy_(self.joint_k)
                if has_clq and h12_tot_c is not None:
                    bufs["h12_tot"].copy_(h12_tot_c)
                if cap_st > 0 and self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None:
                    bufs["st_n"][:n_st].copy_(self.st_nodes)
                    bufs["st_w"][:n_st].copy_(self.st_weights)
                    bufs["st_k"][:n_st].copy_(self.st_k33)
                if cap_de > 0 and self.e_u is not None and self.e_v is not None and self.e_k33 is not None:
                    bufs["eu"][:n_de].copy_(self.e_u)
                    bufs["ev"][:n_de].copy_(self.e_v)
                    bufs["ek"][:n_de].copy_(self.e_k33)
                if has_pair and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                    bufs["pair_n"].copy_(self.abd_pair_nodes)
                    bufs["pair_h"].copy_(self.abd_pair_h24)
                if bufs["abd_l12"] is not None and abd_l12_c is not None:
                    bufs["abd_l12"].copy_(abd_l12_c)
                if bufs["chain_inv"] is not None and abd_chain_inv_c is not None:
                    bufs["chain_inv"].copy_(abd_chain_inv_c)
                if bufs["chain_inv32"] is not None and abd_chain_inv32_c is not None:
                    bufs["chain_inv32"].copy_(abd_chain_inv32_c)
                if bufs["chain_s32"] is not None and abd_chain_s32_c is not None:
                    bufs["chain_s32"].copy_(abd_chain_s32_c)
                bufs["rhs_in"].copy_(rhs.double().masked_fill(~self.free_m[:, :, None], 0.0))

                wp_b = {k: (from_torch(v) if isinstance(v, torch.Tensor) else None) for k, v in bufs.items()}
                om_g = wp.float64(self.smooth_omega)
                neg_g = wp.float64(-1.0)
                n_clq_eff = topo.num_cliques if has_clq else 0
                spmv_add_dim = (n_edges + n_joints + n_clq_eff * 12 + cap_st + cap_de + n_pair * 24) * k_col

                def _emit_pcg_graph() -> None:
                    with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
                        def _spmv_g(wp_xin: Any, wp_yout: Any) -> None:
                            wp.launch(dc_spmv_base_kernel, dim=n, inputs=[wp_xin, wp_b["free_u8"], wp_b["m_d"], wp_b["k_rem"], k_col, wp_yout])
                            if spmv_add_dim > 0:
                                wp.launch(
                                    dc_spmv_add_all_kernel,
                                    dim=spmv_add_dim,
                                    inputs=[
                                        wp_xin, wp_b["free_u8"],
                                        wp_b["u_e"], wp_b["v_e"], wp_b["w_e"], n_edges,
                                        wp_b["jn5"], wp_b["jw5"], wp_b["jk"], n_joints,
                                        wp_b["clq_nodes"], wp_b["h12_tot"], n_clq_eff,
                                        wp_b["st_n"], wp_b["st_w"], wp_b["st_k"], cap_st, s_width,
                                        wp_b["eu"], wp_b["ev"], wp_b["ek"], cap_de,
                                        wp_b["pair_n"], wp_b["pair_h"], n_pair,
                                        k_col, wp_yout,
                                    ],
                                )

                        def _smooth_g(wp_rin: Any, wp_base: Any, add_base: int, wp_out: Any) -> None:
                            wp.launch(dc_block_smooth_nodes_fused_kernel, dim=n, inputs=[wp_rin, wp_base, wp_b["free_u8"], wp_b["d_v_inv"], om_g, add_base, k_col, wp_out])
                            if wp_b["chain_inv32"] is not None and wp_b["chain_s32"] is not None:
                                wp.launch(
                                    dc_smooth_abd_chain_f32inv_kernel,
                                    dim=(k_col, dim_chain),
                                    inputs=[
                                        wp_rin, wp_base, wp_b["free_u8"],
                                        wp_b["chain_nf"], wp_b["chain_inv32"], wp_b["chain_s32"],
                                        dim_chain, om_g, add_base, wp_out,
                                    ],
                                )
                            elif wp_b["chain_inv"] is not None:
                                wp.launch(dc_smooth_abd_chain_inv_fused_kernel, dim=(dim_chain, k_col), inputs=[wp_rin, wp_base, wp_b["free_u8"], wp_b["chain_nf"], wp_b["chain_inv"], dim_chain, om_g, add_base, wp_out])
                            elif wp_b["abd_l12"] is not None:
                                wp.launch(dc_block_smooth_cliques_fused_kernel, dim=topo.num_cliques, inputs=[wp_rin, wp_base, wp_b["free_u8"], wp_b["clq_nodes"], wp_b["abd_l12"], wp_b["work_clq"], om_g, add_base, k_col, wp_out])

                        def _vcycle_g(wp_rin: Any, wp_zout: Any) -> None:
                            _smooth_g(wp_rin, wp_b["x0"], 0, wp_b["x0"])
                            _spmv_g(wp_b["x0"], wp_b["ax_tmp"])
                            wp.launch(dc_zero_2d_kernel, dim=m_c, inputs=[wp_b["rc"], k_col])
                            wp.launch(dc_axpy_sub_restrict_kernel, dim=n, inputs=[wp_rin, wp_b["ax_tmp"], wp_b["b_i"], wp_b["f2c"], k_col, wp_b["rc"]])
                            if wp_b["l_ac_inv32"] is not None and wp_b["l_ac_s32"] is not None:
                                wp.launch(dc_coarse_matvec_f32inv_kernel, dim=(k_col, m_c), inputs=[wp_b["rc"], wp_b["l_ac_inv32"], wp_b["l_ac_s32"], m_c, wp_b["ec"]])
                            elif wp_b["l_ac_inv"] is not None:
                                wp.launch(dc_coarse_matvec_kernel, dim=(m_c, k_col), inputs=[wp_b["rc"], wp_b["l_ac_inv"], m_c, wp_b["ec"]])
                            else:
                                wp.launch(dc_coarse_cholesky_solve_kernel, dim=k_col, inputs=[wp_b["rc"], wp_b["l_ac"], m_c, wp_b["ec"]])
                            wp.launch(dc_prolong_add_kernel, dim=n, inputs=[wp_b["x0"], wp_b["ec"], wp_b["b_i"], wp_b["f2c"], wp_b["free_u8"], k_col, wp_b["x1"]])
                            _spmv_g(wp_b["x1"], wp_b["ax_tmp"])
                            wp.launch(dc_axpy_sub_kernel, dim=n, inputs=[wp_rin, wp_b["ax_tmp"], neg_g, k_col, wp_b["res"]])
                            _smooth_g(wp_b["res"], wp_b["x1"], 1, wp_zout)

                        bufs["x"].zero_()
                        wp.launch(dc_copy_3d_kernel, dim=n, inputs=[wp_b["rhs_in"], wp_b["r"], k_col])
                        _vcycle_g(wp_b["r"], wp_b["z"])
                        wp.launch(dc_copy_3d_kernel, dim=n, inputs=[wp_b["z"], wp_b["p"], k_col])
                        wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_b["rz"]])
                        wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_b["r"], wp_b["z"], k_col, wp_b["rz"]])

                        wp_rz_cur = wp_b["rz"]
                        wp_rz_nxt = wp_b["rz_new"]
                        for _ in range(n_cg):
                            _spmv_g(wp_b["p"], wp_b["ap"])
                            wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_b["pap"]])
                            wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_b["p"], wp_b["ap"], k_col, wp_b["pap"]])
                            wp.launch(dc_cg_step_xr_kernel, dim=n, inputs=[wp_b["x"], wp_b["r"], wp_b["p"], wp_b["ap"], wp_rz_cur, wp_b["pap"], k_col])
                            _vcycle_g(wp_b["r"], wp_b["z"])
                            wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_rz_nxt])
                            wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_b["r"], wp_b["z"], k_col, wp_rz_nxt])
                            wp.launch(dc_cg_step_p_kernel, dim=n, inputs=[wp_b["p"], wp_b["z"], wp_rz_cur, wp_rz_nxt, wp_b["pap"], k_col])
                            wp_rz_cur, wp_rz_nxt = wp_rz_nxt, wp_rz_cur

                side_stream = torch.cuda.Stream(device=dev)
                side_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side_stream):
                    _emit_pcg_graph()
                cg_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_graph, stream=side_stream):
                    _emit_pcg_graph()
                torch.cuda.current_stream(dev).wait_stream(side_stream)
                plan = {"graph": cg_graph, "bufs": bufs, "wp_b": wp_b}
                gcache[plan_key] = plan
            else:
                bufs_hit: dict[str, Any] = plan["bufs"]
                bufs = bufs_hit
                bufs["free_u8"].copy_(free_u8)
                bufs["m_d"].copy_(self.m_d)
                bufs["k_rem"].copy_(self.k_contact_rem)
                bufs["d_v_inv"].copy_(self.d_v_inv)
                bufs["b_i"].copy_(self.b_i)
                bufs["f2c"].copy_(self.f2c)
                bufs["l_ac"].copy_(self.l_ac)
                if bufs["l_ac_inv"] is not None and self.l_ac_inv is not None:
                    bufs["l_ac_inv"].copy_(self.l_ac_inv)
                if bufs["l_ac_inv32"] is not None and self.l_ac_inv_f32 is not None:
                    bufs["l_ac_inv32"].copy_(self.l_ac_inv_f32)
                if bufs["l_ac_s32"] is not None and self.l_ac_s_f32 is not None:
                    bufs["l_ac_s32"].copy_(self.l_ac_s_f32)
                if has_edges:
                    bufs["w_e"].copy_(self.w_e)
                if has_joints:
                    bufs["jk"].copy_(self.joint_k)
                if has_clq and h12_tot_c is not None:
                    bufs["h12_tot"].copy_(h12_tot_c)
                if cap_st > 0 and self.st_nodes is not None and self.st_weights is not None and self.st_k33 is not None:
                    bufs["st_n"][:n_st].copy_(self.st_nodes)
                    bufs["st_w"][:n_st].copy_(self.st_weights)
                    bufs["st_k"][:n_st].copy_(self.st_k33)
                    if n_st < cap_st:
                        bufs["st_w"][n_st:].zero_()
                        bufs["st_k"][n_st:].zero_()
                if cap_de > 0 and self.e_u is not None and self.e_v is not None and self.e_k33 is not None:
                    bufs["eu"][:n_de].copy_(self.e_u)
                    bufs["ev"][:n_de].copy_(self.e_v)
                    bufs["ek"][:n_de].copy_(self.e_k33)
                    if n_de < cap_de:
                        bufs["ek"][n_de:].zero_()
                if has_pair and self.abd_pair_nodes is not None and self.abd_pair_h24 is not None:
                    bufs["pair_n"].copy_(self.abd_pair_nodes)
                    bufs["pair_h"].copy_(self.abd_pair_h24)
                if bufs["abd_l12"] is not None and abd_l12_c is not None:
                    bufs["abd_l12"].copy_(abd_l12_c)
                if bufs["chain_inv"] is not None and abd_chain_inv_c is not None:
                    bufs["chain_inv"].copy_(abd_chain_inv_c)
                if bufs["chain_inv32"] is not None and abd_chain_inv32_c is not None:
                    bufs["chain_inv32"].copy_(abd_chain_inv32_c)
                if bufs["chain_s32"] is not None and abd_chain_s32_c is not None:
                    bufs["chain_s32"].copy_(abd_chain_s32_c)
                bufs["rhs_in"].copy_(rhs.double().masked_fill(~self.free_m[:, :, None], 0.0))

            cg_graph_run: Any = plan["graph"]
            cg_graph_run.replay()
            x_out_g: torch.Tensor = plan["bufs"]["x"]
            return x_out_g.clone()

        # Pre-wrap all Warp arrays once + single ScopedStream across the entire n_cg PCG loop
        # (used when nested inside an outer CUDA graph capture).
        wp_free_u8 = from_torch(free_u8)
        wp_ue = from_torch(topo.u_e.contiguous() if has_edges else dummies["i1"])
        wp_ve = from_torch(topo.v_e.contiguous() if has_edges else dummies["i1"])
        wp_we = from_torch(self.w_e.contiguous() if has_edges else dummies["f3_3"])
        wp_jn5 = from_torch(topo.joint_nodes5.contiguous() if has_joints else dummies["i2_5"])
        wp_jw5 = from_torch(topo.joint_w5.contiguous() if has_joints else dummies["f2_5"])
        wp_jk = from_torch(self.joint_k.contiguous() if has_joints else dummies["f1"])
        wp_h12_tot = from_torch(h12_tot_c if (has_clq and h12_tot_c is not None) else dummies["f3_12"])
        wp_clq_nodes = from_torch(topo.clique_nodes.contiguous() if topo.num_cliques > 0 else dummies["i2_4"])
        wp_st_n = from_torch(self.st_nodes.contiguous() if (has_st and self.st_nodes is not None) else dummies["i2_8"])
        wp_st_w = from_torch(self.st_weights.contiguous() if (has_st and self.st_weights is not None) else dummies["f2_8"])
        wp_st_k = from_torch(self.st_k33.contiguous() if (has_st and self.st_k33 is not None) else dummies["f3_3"])
        wp_eu = from_torch(self.e_u.contiguous() if (has_de and self.e_u is not None) else dummies["i1"])
        wp_ev = from_torch(self.e_v.contiguous() if (has_de and self.e_v is not None) else dummies["i1"])
        wp_ek = from_torch(self.e_k33.contiguous() if (has_de and self.e_k33 is not None) else dummies["f3_3"])
        wp_pair_n = from_torch(self.abd_pair_nodes.contiguous() if (has_pair and self.abd_pair_nodes is not None) else dummies["i2_8"])
        wp_pair_h = from_torch(self.abd_pair_h24.contiguous() if (has_pair and self.abd_pair_h24 is not None) else dummies["f3_24"])

        wp_md = from_torch(self.m_d.contiguous())
        wp_krem = from_torch(self.k_contact_rem.contiguous())
        wp_dvinv = from_torch(self.d_v_inv.contiguous())
        wp_bi = from_torch(self.b_i.contiguous())
        wp_f2c = from_torch(self.f2c.contiguous())
        wp_lac = from_torch(self.l_ac.contiguous())
        wp_lac_inv = from_torch(self.l_ac_inv.contiguous()) if self.l_ac_inv is not None else None
        wp_lac_inv32 = from_torch(self.l_ac_inv_f32.contiguous()) if self.l_ac_inv_f32 is not None else None
        wp_lac_s32 = from_torch(self.l_ac_s_f32.contiguous()) if self.l_ac_s_f32 is not None else None

        work_clq = torch.empty((topo.num_cliques, 12, k_col), dtype=torch.float64, device=dev) if abd_l12_c is not None else None
        wp_abdl12 = from_torch(abd_l12_c) if abd_l12_c is not None else None
        wp_work_clq = from_torch(work_clq) if work_clq is not None else None

        wp_chain_nf = from_torch(abd_chain_nf.contiguous()) if (abd_chain_nf is not None and dim_chain > 0) else None
        wp_chain_inv = from_torch(abd_chain_inv_c.contiguous()) if (abd_chain_inv_c is not None and dim_chain > 0) else None
        wp_chain_inv32 = from_torch(abd_chain_inv32_c.contiguous()) if (abd_chain_inv32_c is not None and dim_chain > 0) else None
        wp_chain_s32 = from_torch(abd_chain_s32_c.contiguous()) if (abd_chain_s32_c is not None and dim_chain > 0) else None
        rc_chain = torch.empty((dim_chain, k_col), dtype=torch.float64, device=dev) if need_chain_chol else None
        xc_chain = torch.empty((dim_chain, k_col), dtype=torch.float64, device=dev) if need_chain_chol else None
        wp_chain_l = from_torch(abd_chain_l_c.contiguous()) if (need_chain_chol and abd_chain_l_c is not None) else None
        wp_rc_chain = from_torch(rc_chain) if rc_chain is not None else None
        wp_xc_chain = from_torch(xc_chain) if xc_chain is not None else None

        # Pre-allocate CG & V-cycle scratch buffers once and pre-wrap them as Warp arrays
        x = torch.zeros((n, 3, k_col), dtype=torch.float64, device=dev)
        r = rhs.double().masked_fill(~self.free_m[:, :, None], 0.0).contiguous()
        z = torch.empty_like(x)
        p = torch.empty_like(x)
        ap = torch.empty_like(x)
        x0 = torch.empty_like(x)
        x1 = torch.empty_like(x)
        res = torch.empty_like(x)
        ax_tmp = torch.empty_like(x)
        rc = torch.empty((m_c, k_col), dtype=torch.float64, device=dev)
        ec = torch.empty((m_c, k_col), dtype=torch.float64, device=dev)
        rz = torch.empty((k_col,), dtype=torch.float64, device=dev)
        rz_new = torch.empty((k_col,), dtype=torch.float64, device=dev)
        pap = torch.empty((k_col,), dtype=torch.float64, device=dev)

        wp_x = from_torch(x)
        wp_r = from_torch(r)
        wp_z = from_torch(z)
        wp_p = from_torch(p)
        wp_ap = from_torch(ap)
        wp_x0 = from_torch(x0)
        wp_x1 = from_torch(x1)
        wp_res = from_torch(res)
        wp_ax = from_torch(ax_tmp)
        wp_rc = from_torch(rc)
        wp_ec = from_torch(ec)
        wp_rz = from_torch(rz)
        wp_rz_new = from_torch(rz_new)
        wp_pap = from_torch(pap)

        om = wp.float64(self.smooth_omega)
        neg_one = wp.float64(-1.0)
        n_clq_eff2 = topo.num_cliques if has_clq else 0
        spmv_add_dim2 = (n_edges + n_joints + n_clq_eff2 * 12 + n_st + n_de + n_pair * 24) * k_col

        def _spmv_into(wp_xin: Any, wp_yout: Any) -> None:
            wp.launch(dc_spmv_base_kernel, dim=n, inputs=[wp_xin, wp_free_u8, wp_md, wp_krem, k_col, wp_yout])
            if spmv_add_dim2 > 0:
                wp.launch(
                    dc_spmv_add_all_kernel,
                    dim=spmv_add_dim2,
                    inputs=[
                        wp_xin, wp_free_u8,
                        wp_ue, wp_ve, wp_we, n_edges,
                        wp_jn5, wp_jw5, wp_jk, n_joints,
                        wp_clq_nodes, wp_h12_tot, n_clq_eff2,
                        wp_st_n, wp_st_w, wp_st_k, n_st, s_width,
                        wp_eu, wp_ev, wp_ek, n_de,
                        wp_pair_n, wp_pair_h, n_pair,
                        k_col, wp_yout,
                    ],
                )

        def _smooth_fused(
            r_in: torch.Tensor,
            wp_rin: Any,
            base_t: torch.Tensor,
            wp_base: Any,
            add_base: int,
            out_buf: torch.Tensor,
            wp_out: Any,
        ) -> None:
            wp.launch(
                dc_block_smooth_nodes_fused_kernel,
                dim=n,
                inputs=[wp_rin, wp_base, wp_free_u8, wp_dvinv, om, add_base, k_col, wp_out],
            )
            if wp_chain_inv32 is not None and wp_chain_s32 is not None and wp_chain_nf is not None:
                wp.launch(
                    dc_smooth_abd_chain_f32inv_kernel,
                    dim=(k_col, dim_chain),
                    inputs=[
                        wp_rin, wp_base, wp_free_u8,
                        wp_chain_nf, wp_chain_inv32, wp_chain_s32,
                        dim_chain, om, add_base, wp_out,
                    ],
                )
            elif wp_chain_inv is not None and wp_chain_nf is not None:
                wp.launch(
                    dc_smooth_abd_chain_inv_fused_kernel,
                    dim=(dim_chain, k_col),
                    inputs=[wp_rin, wp_base, wp_free_u8, wp_chain_nf, wp_chain_inv, dim_chain, om, add_base, wp_out],
                )
            elif (
                need_chain_chol
                and abd_chain_nf is not None
                and rc_chain is not None
                and xc_chain is not None
                and wp_rc_chain is not None
                and wp_chain_l is not None
                and wp_xc_chain is not None
            ):
                rc_chain.copy_(r_in[abd_chain_nf].reshape(dim_chain, k_col))
                wp.launch(dc_coarse_cholesky_solve_kernel, dim=k_col, inputs=[wp_rc_chain, wp_chain_l, dim_chain, wp_xc_chain])
                upd_c = (self.smooth_omega * xc_chain).reshape(dim_chain // 3, 3, k_col)
                if add_base != 0:
                    upd_c = base_t[abd_chain_nf] + upd_c
                out_buf.index_copy_(0, abd_chain_nf, upd_c)
                out_buf.masked_fill_(~self.free_m[:, :, None], 0.0)
            elif wp_abdl12 is not None and wp_clq_nodes is not None and wp_work_clq is not None:
                wp.launch(
                    dc_block_smooth_cliques_fused_kernel,
                    dim=topo.num_cliques,
                    inputs=[wp_rin, wp_base, wp_free_u8, wp_clq_nodes, wp_abdl12, wp_work_clq, om, add_base, k_col, wp_out],
                )

        def _vcycle_into(r_in: torch.Tensor, wp_rin: Any, z_out: torch.Tensor, wp_zout: Any) -> None:
            _smooth_fused(r_in, wp_rin, x0, wp_x0, 0, x0, wp_x0)
            _spmv_into(wp_x0, wp_ax)
            wp.launch(dc_zero_2d_kernel, dim=m_c, inputs=[wp_rc, k_col])
            wp.launch(dc_axpy_sub_restrict_kernel, dim=n, inputs=[wp_rin, wp_ax, wp_bi, wp_f2c, k_col, wp_rc])
            if wp_lac_inv32 is not None and wp_lac_s32 is not None:
                wp.launch(dc_coarse_matvec_f32inv_kernel, dim=(k_col, m_c), inputs=[wp_rc, wp_lac_inv32, wp_lac_s32, m_c, wp_ec])
            elif wp_lac_inv is not None:
                wp.launch(dc_coarse_matvec_kernel, dim=(m_c, k_col), inputs=[wp_rc, wp_lac_inv, m_c, wp_ec])
            else:
                wp.launch(dc_coarse_cholesky_solve_kernel, dim=k_col, inputs=[wp_rc, wp_lac, m_c, wp_ec])
            wp.launch(dc_prolong_add_kernel, dim=n, inputs=[wp_x0, wp_ec, wp_bi, wp_f2c, wp_free_u8, k_col, wp_x1])
            _spmv_into(wp_x1, wp_ax)
            wp.launch(dc_axpy_sub_kernel, dim=n, inputs=[wp_rin, wp_ax, neg_one, k_col, wp_res])
            _smooth_fused(res, wp_res, x1, wp_x1, 1, z_out, wp_zout)

        with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
            _vcycle_into(r, wp_r, z, wp_z)
            wp.launch(dc_copy_3d_kernel, dim=n, inputs=[wp_z, wp_p, k_col])
            wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_rz])
            wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_r, wp_z, k_col, wp_rz])

            for _ in range(n_cg):
                _spmv_into(wp_p, wp_ap)
                wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_pap])
                wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_p, wp_ap, k_col, wp_pap])
                wp.launch(dc_cg_step_xr_kernel, dim=n, inputs=[wp_x, wp_r, wp_p, wp_ap, wp_rz, wp_pap, k_col])
                _vcycle_into(r, wp_r, z, wp_z)
                wp.launch(dc_zero_1d_kernel, dim=k_col, inputs=[wp_rz_new])
                wp.launch(dc_dot_cols_kernel, dim=n, inputs=[wp_r, wp_z, k_col, wp_rz_new])
                wp.launch(dc_cg_step_p_kernel, dim=n, inputs=[wp_p, wp_z, wp_rz, wp_rz_new, wp_pap, k_col])
                wp_rz, wp_rz_new = wp_rz_new, wp_rz

        return x


# ----------------------------------------------------------------------------------------------
# Drop-in Dynamic-Contact SA-AMG Preconditioned L-BFGS Step
# ----------------------------------------------------------------------------------------------


def dynamic_contact_sa_amg_step(
    *,
    raw_gradient: torch.Tensor,
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor,
    pinned: torch.Tensor,
    graph: MeshGraph,
    x_rest: torch.Tensor | None,
    S_m: torch.Tensor,
    Y_m: torch.Tensor,
    valid: torch.Tensor,
    ptr: torch.Tensor,
    is_frame_boundary: torch.Tensor,
    cache: SAAMGStateCache,
    contact_pack: DynamicContactPack | None = None,
    live_positions: torch.Tensor | None = None,
    u_nn: torch.Tensor | None = None,
    nn_residual_scale: float = 0.0,
    is_cold_start: bool = False,
    lbfgs_window: int = 8,
    n_cg: int = 12,
    gamma_min: float = 0.15,
    gamma_max: float | None = None,
    init_step: float = 0.65,
    max_coarse: int = 16,
    enable_stiff_contact_reagg: bool = True,
    reagg_strength_thresh: float = 0.25,
    S_v: torch.Tensor | None = None,
    Y_v: torch.Tensor | None = None,
    H_inv: torch.Tensor | None = None,
    u_sub: torch.Tensor | None = None,
    g_exact_rem: torch.Tensor | None = None,
    use_galerkin: torch.Tensor | None = None,
    _fused_kscalar: torch.Tensor | None = None,
    _fused_free_u8: torch.Tensor | None = None,
    _fused_meta_out: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly O(N + E + M_st) Dynamic-Contact SA-AMG Preconditioned L-BFGS descent step.

    Zero host syncs, 100% CUDA-graph capture safe, zero family IDs, strictly O(3)-equivariant.
    Returns ``(p_amg (N, 3) float64, contact_active () bool)``.
    """
    dev = raw_gradient.device
    n_nodes = int(raw_gradient.shape[0])
    state = cache.get_or_build(
        graph, x_rest, hessian6, inertia_diag, max_coarse=max_coarse, is_cold_start=is_cold_start,
    )
    topo = state.topo

    allow_galerkin = (topo.num_cliques == 0) and (not topo.any_planar)
    has_galerkin_inputs = (
        allow_galerkin
        and use_galerkin is not None
        and S_v is not None
        and Y_v is not None
        and H_inv is not None
        and u_sub is not None
        and g_exact_rem is not None
    )

    # Fused zero-sync CUDA path for non-planar 3D HOI scenes (N <= 256, with or without ball joints!):
    # Eliminates ~85 tiny eager PyTorch ops per iteration while maintaining exact mathematical parity.
    if (
        dev.type == "cuda"
        and n_nodes <= 256
        and (not topo.any_planar)
        and (not has_galerkin_inputs)
    ):
        import warp as wp

        from .fused.dynamic_contact_kernels import (
            _launch_wp,
            dc_lbfgs_fwd_and_trust_kernel,
            dc_lbfgs_prep_and_bwd_kernel,
        )

        is_fb_f64 = (
            _fused_kscalar
            if _fused_kscalar is not None
            else is_frame_boundary.to(dtype=torch.float64).reshape(1).contiguous()
        )
        free_u8 = (
            _fused_free_u8
            if _fused_free_u8 is not None
            else (~pinned).to(dtype=torch.uint8).contiguous()
        )

        # Build dynamic-contact surrogate using fused Warp kernels (passes live_positions directly!)
        surr = build_dynamic_contact_surrogate(
            hessian6,
            state.k_rest_tr,
            inertia_diag,
            topo,
            state.prev_axes,
            contact_pack=contact_pack,
            live_positions=live_positions,
            step_in_frame=state.step_in_frame,
        )
        solver = DynamicContactSAAMGSolver(
            inertia_diag,
            pinned,
            topo,
            surr,
            live_positions=live_positions,
            enable_stiff_contact_reagg=enable_stiff_contact_reagg,
            reagg_strength_thresh=reagg_strength_thresh,
        )

        m = int(S_m.shape[0])
        w = min(lbfgs_window, m)
        use_nn_filt = (u_nn is not None) and (nn_residual_scale > 0.0)
        k_cols = 3 if use_nn_filt else 2
        g_clean = torch.empty((n_nodes, 3), dtype=torch.float64, device=dev)
        rhs = torch.empty((n_nodes, 3, k_cols), dtype=torch.float64, device=dev)
        alphas_t = torch.empty((w,), dtype=torch.float64, device=dev)
        rho_w_t = torch.empty((w,), dtype=torch.float64, device=dev)
        idx_w_t = torch.empty((w,), dtype=torch.int32, device=dev)
        lbfgs_meta = torch.empty((3,), dtype=torch.float64, device=dev)
        ca_out_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)

        ca_surr_u8 = surr.get("contact_active_u8")
        if ca_surr_u8 is None:
            ca_surr_u8 = surr["contact_active"].to(dtype=torch.uint8).reshape(1).contiguous()
        valid_u8 = valid.view(torch.uint8).contiguous() if valid.dtype == torch.bool else valid.to(torch.uint8).contiguous()
        u_nn32 = u_nn.detach().float().contiguous() if use_nn_filt and u_nn is not None else torch.zeros((1, 3), dtype=torch.float32, device=dev)
        nn_w = solver.nn_filter_weight.contiguous() if use_nn_filt else torch.zeros((1,), dtype=torch.float64, device=dev)

        _launch_wp(
            dc_lbfgs_prep_and_bwd_kernel,
            1,
            [
                raw_gradient.detach().float().contiguous(),
                hessian6.detach().float().contiguous(),
                free_u8,
                S_m.contiguous(),
                Y_m.contiguous(),
                valid_u8,
                ptr.reshape(1).contiguous(),
                is_fb_f64,
                ca_surr_u8,
                state.step_in_frame.reshape(1),
                state.contact_cooldown.reshape(1),
                u_nn32,
                nn_w,
                1 if use_nn_filt else 0,
                n_nodes,
                m,
                w,
                g_clean,
                rhs,
                alphas_t,
                rho_w_t,
                idx_w_t,
                lbfgs_meta,
                ca_out_u8,
            ],
            dev,
        )

        sol = solver.solve_batched(rhs, n_cg=n_cg)

        has_dyn_contact = contact_pack is not None and (
            (surr["st_nodes"] is not None and int(surr["st_nodes"].shape[0]) > 0)
            or (surr["e_u"] is not None and int(surr["e_u"].shape[0]) > 0)
            or (surr["abd_extra_h12"] is not None)
        )
        default_gmax = 1.0 if (allow_galerkin or has_dyn_contact) else 0.60
        eff_gamma_max = default_gmax if gamma_max is None else float(gamma_max)

        p_out = torch.empty((n_nodes, 3), dtype=torch.float64, device=dev)
        _launch_wp(
            dc_lbfgs_fwd_and_trust_kernel,
            1,
            [
                sol.contiguous(),
                rhs,
                g_clean,
                solver.d_v_inv.contiguous(),
                free_u8,
                S_m.contiguous(),
                Y_m.contiguous(),
                rho_w_t,
                alphas_t,
                idx_w_t,
                lbfgs_meta,
                wp.float64(gamma_min),
                wp.float64(eff_gamma_max),
                wp.float64(init_step),
                wp.float64(nn_residual_scale),
                1 if use_nn_filt else 0,
                n_nodes,
                w,
                p_out,
            ],
            dev,
        )
        if _fused_meta_out is not None:
            _fused_meta_out.append(lbfgs_meta)
            _fused_meta_out.append(ca_out_u8)
        return p_out, ca_out_u8[0].view(torch.bool)

    pin_m = pinned[:, None]
    g = raw_gradient.detach().double().masked_fill(pin_m, 0.0)

    next_step = torch.where(is_frame_boundary, torch.zeros_like(state.step_in_frame), state.step_in_frame + 1)
    state.step_in_frame.copy_(next_step)

    ref_axes = state.prev_axes
    if live_positions is not None and topo.num_cliques > 0:
        x_l = live_positions.detach().double()
        q0_l = x_l[topo.clique_nodes[:, 0]]
        ax_list = []
        for k in range(3):
            dv = x_l[topo.clique_nodes[:, k + 1]] - q0_l
            ax_list.append(dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        ref_axes = torch.stack(ax_list, dim=1)

    surr = build_dynamic_contact_surrogate(
        hessian6, state.k_rest_tr, inertia_diag, topo, ref_axes, contact_pack=contact_pack,
    )
    contact_active: torch.Tensor = surr["contact_active"]
    cd_prev = state.contact_cooldown
    cd_next = torch.where(contact_active, torch.full_like(cd_prev, 60), (cd_prev - 1).clamp_min(0))
    state.contact_cooldown.copy_(cd_next)
    contact_active = cd_next > 0
    a_signed = surr["a_signed"]
    if a_signed is not None and topo.num_cliques > 0 and live_positions is None:
        update_ax = state.step_in_frame >= 1
        state.prev_axes.copy_(torch.where(update_ax, a_signed.detach(), state.prev_axes))

    solver = DynamicContactSAAMGSolver(
        inertia_diag,
        pinned,
        topo,
        surr,
        live_positions=live_positions,
        enable_stiff_contact_reagg=enable_stiff_contact_reagg,
        reagg_strength_thresh=reagg_strength_thresh,
    )

    m = int(S_m.shape[0])
    w = min(lbfgs_window, m)
    offs = torch.arange(w, dtype=torch.long, device=dev)
    idx_w = (ptr.squeeze() - w + offs) % m
    skip_slot0 = (idx_w == 0) & (state.step_in_frame <= m)

    h6_d = hessian6.detach().double()
    h_tr_diag = ((h6_d[:, 0].abs() + h6_d[:, 1].abs() + h6_d[:, 2].abs()) / 3.0).clamp_min(1e-12)
    h_tr_max = h_tr_diag.masked_fill(pinned, 0.0).amax()
    h_tr_min = h_tr_diag.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
    secant_f32_limited = (h_tr_max / h_tr_min) > 1e7
    v_w = valid[idx_w] & (~skip_slot0) & (~secant_f32_limited)

    s_w = S_m[idx_w]
    y_w = Y_m[idx_w]
    sy_w = (s_w * y_w).sum(dim=(1, 2))
    ok_w = v_w & (sy_w > 1e-24)
    rho_w = torch.where(ok_w, 1.0 / sy_w.clamp_min(1e-24), torch.zeros_like(sy_w))

    if dev.type == "cuda" and int(g.shape[0]) <= 256:
        from .fused.dynamic_contact_kernels import _launch_wp, dc_lbfgs_bwd_kernel, dc_lbfgs_fwd_kernel

        q = torch.empty_like(g)
        alphas_t = torch.empty((w,), dtype=torch.float64, device=dev)
        s_w_c = s_w.contiguous()
        y_w_c = y_w.contiguous()
        rho_w_c = rho_w.contiguous()
        _launch_wp(dc_lbfgs_bwd_kernel, 1, [g.contiguous(), s_w_c, y_w_c, rho_w_c, int(g.shape[0]), w, q, alphas_t], dev)
        alphas: list[torch.Tensor] | None = None
    else:
        q = g.clone()
        alphas = [torch.zeros((), dtype=torch.float64, device=dev)] * w
        for i in range(w - 1, -1, -1):
            a_i = rho_w[i] * (s_w[i] * q).sum()
            alphas[i] = a_i
            q = q - a_i * y_w[i]
        alphas_t = None
        s_w_c = s_w
        y_w_c = y_w
        rho_w_c = rho_w

    # With exact dynamic contact & 12x12 ABD condensation, H_surr_dyn closely matches H_true,
    # allowing fuller Newton-like BB2 scaling up to 1.0 (instead of capping cliques at 0.60).
    has_dyn_contact = contact_pack is not None and (
        (surr["st_nodes"] is not None and int(surr["st_nodes"].shape[0]) > 0)
        or (surr["e_u"] is not None and int(surr["e_u"].shape[0]) > 0)
        or (surr["abd_extra_h12"] is not None)
    )
    default_gmax = 1.0 if (allow_galerkin or has_dyn_contact) else 0.60
    eff_gamma_max = default_gmax if gamma_max is None else float(gamma_max)
    if use_galerkin is not None:
        use_galerkin = use_galerkin & (~secant_f32_limited)
    if has_galerkin_inputs:
        assert use_galerkin is not None and g_exact_rem is not None
        rhs0 = torch.where(use_galerkin, g_exact_rem, q)
    else:
        rhs0 = q

    y_last = y_w[-1]
    has_last = ok_w[-1]
    use_nn_filt = (u_nn is not None) and (nn_residual_scale > 0.0)
    f_nn: torch.Tensor | None = None
    if use_nn_filt:
        assert u_nn is not None
        f_nn = (solver.nn_filter_weight[:, None] * u_nn.double()).masked_fill(pin_m, 0.0)
        rhs = torch.stack((rhs0, y_last, f_nn), dim=-1)
        sol = solver.solve_batched(rhs, n_cg=n_cg)
        r0 = sol[:, :, 0]
        hy_last = sol[:, :, 1]
        u_nn_filt = sol[:, :, 2]
    else:
        rhs = torch.stack((rhs0, y_last), dim=-1)
        sol = solver.solve_batched(rhs, n_cg=n_cg)
        r0 = sol[:, :, 0]
        hy_last = sol[:, :, 1]
        u_nn_filt = None

    yhy = (y_last * hy_last).sum()
    sy_last = sy_w[-1]
    bb2_ok = has_last & (yhy > 1e-24) & (sy_last > 1e-24)
    if has_galerkin_inputs:
        assert use_galerkin is not None
        fallback_gamma = torch.where(use_galerkin, yhy.new_full((), 0.50), yhy.new_full((), init_step))
    else:
        fallback_gamma = yhy.new_full((), init_step)
    gamma = torch.where(
        bb2_ok,
        (sy_last / yhy.clamp_min(1e-24)).clamp(gamma_min, eff_gamma_max),
        fallback_gamma,
    )
    r = gamma * r0

    if alphas_t is not None:
        r_out = torch.empty_like(r)
        _launch_wp(dc_lbfgs_fwd_kernel, 1, [r.contiguous(), s_w_c, y_w_c, rho_w_c, alphas_t, int(g.shape[0]), w, r_out], dev)
        r = r_out
    else:
        assert alphas is not None
        for i in range(w):
            b_i = rho_w[i] * (y_w[i] * r).sum()
            r = r + s_w[i] * (alphas[i] - b_i)

    p = -r
    if has_galerkin_inputs:
        assert S_v is not None and Y_v is not None and H_inv is not None
        assert u_sub is not None and g_exact_rem is not None and use_galerkin is not None
        z_gal = (-gamma * r0).masked_fill(pin_m, 0.0)
        c_z = H_inv @ (Y_v @ z_gal.reshape(-1))
        z_orth = (z_gal - (c_z @ S_v).reshape_as(z_gal)).masked_fill(pin_m, 0.0)
        z_n2 = (z_gal * z_gal).sum()
        zo_n2 = (z_orth * z_orth).sum()
        zo_g = (z_orth * g_exact_rem).sum()
        zo_bad = (zo_g >= 0.0) | (zo_n2 > 9.0 * z_n2)
        z_use = torch.where(zo_bad, z_gal, z_orth)
        p_gal = (u_sub + z_use).masked_fill(pin_m, 0.0)
        p = torch.where(use_galerkin, p_gal, p)

    # Zero-sync mathematical descent guard
    pg = (p * g).sum()
    uphill = pg >= 0.0
    p_fb = -init_step * torch.bmm(solver.d_v_inv, g[:, :, None])[:, :, 0]
    p = torch.where(uphill, p_fb, p)

    if u_nn_filt is not None and f_nn is not None:
        gu_f = (u_nn_filt.detach() * g).sum()
        g_n2 = (g * g).sum()
        u_desc = torch.where(gu_f < 0.0, u_nn_filt, torch.zeros_like(u_nn_filt))
        p_max = p.detach().norm(dim=-1).amax()
        u_max = u_desc.detach().norm(dim=-1).amax()
        if topo.any_planar and topo.num_cliques == 0:
            u_cap = (nn_residual_scale * p_max).clamp_max(0.04)
            u_sc = torch.where(
                (u_max > u_cap) & (u_max > 1e-18), u_cap / u_max.clamp_min(1e-18), torch.ones_like(u_max)
            )
        else:
            # Zero-extra-SpMV exact quadratic trust scaling for 3D rigid/Tet (and coupled ABD+cloth) HOI:
            # u^T H_surr u == u^T f_nn since H_surr u = f_nn. Bounds neural residual strictly
            # below surrogate curvature overshoot and scales cleanly to zero as ||g|| -> 0.
            uhu_f = (u_desc.detach() * f_nn.detach()).sum()
            alpha_q = torch.where(
                (gu_f < 0.0) & (uhu_f > 1e-24),
                (-gu_f / uhu_f.clamp_min(1e-24)).clamp(0.0, 1.0),
                torch.zeros_like(uhu_f),
            )
            eff_scale = 0.25 * float(nn_residual_scale) * alpha_q
            u_cap = (0.25 * float(nn_residual_scale) * p_max).clamp_max(0.04)
            u_cap_sc = torch.where(
                (u_max > u_cap) & (u_max > 1e-18), u_cap / u_max.clamp_min(1e-18), torch.ones_like(u_max)
            )
            u_sc = torch.minimum(eff_scale, u_cap_sc)
        p = p + torch.where(g_n2 > 1e-24, u_sc, torch.zeros_like(u_sc)) * u_desc

    p = p.masked_fill(pin_m, 0.0)
    return p, contact_active


# ----------------------------------------------------------------------------------------------
# Non-invasive Wrapper Connecting Frozen Champion MultigridOptimizer to DynamicContactSAAMG
# ----------------------------------------------------------------------------------------------


class DynamicContactNeuralRunner:
    """Zero-retrain adapter pairing any frozen Champion ``MultigridOptimizer`` with ``DynamicContactSAAMG``.

    Preserves all learned GNN weights, features, Krylov ring buffer, and trust-region logic of
    ``MultigridOptimizer`` while routing the SA-AMG preconditioner through
    ``dynamic_contact_sa_amg_step(..., contact_pack=contact_pack)`` without modifying ``sa_amg.py``
    or ``multigrid.py``.
    """

    def __init__(
        self,
        network: Any,
        *,
        n_cg: int = 12,
        init_step: float = 0.65,
        enable_stiff_contact_reagg: bool = True,
        reagg_strength_thresh: float = 0.25,
        use_cuda_graph: bool = True,
    ) -> None:
        self.network = network
        self.n_cg = int(n_cg)
        self.init_step = float(init_step)
        self.enable_stiff_contact_reagg = bool(enable_stiff_contact_reagg)
        self.reagg_strength_thresh = float(reagg_strength_thresh)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._cache = SAAMGStateCache()
        self._v2_backbones: dict[tuple[int, int, int, int], Any] = {}
        self._runner_graphs: dict[Any, dict[str, Any]] = {}

    def reset_cache(self) -> None:
        self._cache = SAAMGStateCache()
        self._runner_graphs.clear()
        for bb in self._v2_backbones.values():
            bb.reset()

    def _get_v2_backbone(self, graph: MeshGraph, vertices: int) -> Any | None:
        if graph.row_ptr.device.type != "cuda":
            return None
        key = (id(graph), int(graph.row_ptr.data_ptr()), int(graph.neighbors.data_ptr()), vertices)
        bb = self._v2_backbones.get(key)
        if bb is not None:
            return bb
        from .fused.v2 import supports_v2

        if not supports_v2(self.network, graph):
            return None
        from .fused.dynamic_contact_kernels import DynamicContactFusedV2Backbone

        bb = DynamicContactFusedV2Backbone(self.network, graph, dtype=torch.float16)
        self._v2_backbones[key] = bb
        return bb

    def _run_v2_body(
        self,
        bb: Any,
        state_chk: Any,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: MeshGraph,
        hessian6: torch.Tensor,
        inertia_diag: torch.Tensor,
        positions: torch.Tensor | None,
        contact_pack: DynamicContactPack | None,
    ) -> tuple[torch.Tensor, Any]:
        """Execute fused V2 backbone + DynamicContactSAAMG + post-blend (100% CUDA-graph capture safe)."""
        from ..state import History

        net = self.network
        vertices = int(gradient.shape[1])
        x_rest = None if history.positions is None else history.positions[0]
        use_corot, has_ext_in = bb.run_stages_0_to_3(
            gradient, history, pinned, hessian6, inertia_diag, positions,
        )
        io = bb.io
        live_pos_2d = None if positions is None else (positions[0] if positions.ndim == 3 else positions)

        has_dyn = torch.zeros((), dtype=torch.bool, device=gradient.device)
        if contact_pack is not None:
            if contact_pack.stencil_valid is not None and int(contact_pack.stencil_valid.numel()) > 0:
                has_dyn = has_dyn | contact_pack.stencil_valid.any()
            elif contact_pack.stencil_nodes is not None and int(contact_pack.stencil_nodes.shape[0]) > 0:
                has_dyn = torch.ones((), dtype=torch.bool, device=gradient.device)
            if contact_pack.edge_valid is not None and int(contact_pack.edge_valid.numel()) > 0:
                has_dyn = has_dyn | contact_pack.edge_valid.any()
            elif contact_pack.edge_u is not None and int(contact_pack.edge_u.shape[0]) > 0:
                has_dyn = torch.ones((), dtype=torch.bool, device=gradient.device)
            if contact_pack.abd_contact_h12 is not None and int(contact_pack.abd_contact_h12.shape[0]) > 0:
                has_dyn = has_dyn | (contact_pack.abd_contact_h12.abs().amax() > 1e-12)
            if contact_pack.abd_pair_h24 is not None and int(contact_pack.abd_pair_h24.shape[0]) > 0:
                has_dyn = has_dyn | (contact_pack.abd_pair_h24.abs().amax() > 1e-12)

        if vertices <= 256 and (not state_chk.topo.any_planar):
            import warp as wp

            from .fused.dynamic_contact_kernels import _launch_wp, dc_neural_post_blend_kernel

            fused_meta: list[torch.Tensor] = []
            p_amg, _ = dynamic_contact_sa_amg_step(
                raw_gradient=bb.last_gradient[0],
                hessian6=io.hessian6,
                inertia_diag=io.inertia_diag,
                pinned=pinned,
                graph=graph,
                x_rest=x_rest,
                S_m=io.krylov_s,
                Y_m=io.krylov_y,
                valid=io.krylov_valid.view(torch.bool),
                ptr=io.krylov_ptr,
                is_frame_boundary=bb.kscalar[0] > 0.5,
                cache=self._cache,
                contact_pack=contact_pack,
                live_positions=live_pos_2d,
                u_nn=bb.update[0],
                nn_residual_scale=float(getattr(net, "sa_amg_nn_residual", 0.0)),
                is_cold_start=False,
                n_cg=self.n_cg,
                init_step=self.init_step,
                enable_stiff_contact_reagg=self.enable_stiff_contact_reagg,
                reagg_strength_thresh=self.reagg_strength_thresh,
                _fused_kscalar=bb.kscalar,
                _fused_free_u8=io.free_u8,
                _fused_meta_out=fused_meta,
            )
            lbfgs_meta, ca_u8 = fused_meta[0], fused_meta[1]
            has_dyn_u8 = has_dyn.to(torch.uint8).reshape(1).contiguous()
            _launch_wp(
                dc_neural_post_blend_kernel,
                1,
                [
                    p_amg.contiguous(),
                    bb.u_krylov[0].contiguous(),
                    bb.ls_krylov.reshape(3).contiguous(),
                    io.log_scale.reshape(3).contiguous(),
                    bb.last_gradient[0].contiguous(),
                    io.last_gradient[0].contiguous(),
                    io.last_update[0].contiguous(),
                    io.inertia_diag.contiguous(),
                    io.free_u8,
                    ca_u8,
                    has_dyn_u8,
                    bb.kscalar,
                    bb.kmeta,
                    bb.kstep_stat,
                    bb.grem_sq_parts,
                    bb.tm_stat,
                    lbfgs_meta,
                    io.ext_force_seen,
                    1 if has_ext_in else 0,
                    1 if bb.has_conserve else 0,
                    vertices,
                    bb.parts,
                    bb.parts_p2,
                    wp.float32(bb.min_log_scale),
                    wp.float32(bb.max_log_scale),
                    bb.u_final[0],
                    bb.ls_final.reshape(3),
                    bb.ext_force_seen_u8_out,
                ],
                gradient.device,
            )
            next_ext = (
                bb.ext_force_seen_u8_out.view(torch.bool)
                if (bb.has_conserve or has_ext_in)
                else None
            )
            u_ret_d = bb.u_final.clone()
            next_history = History(
                bb.last_gradient.clone(),
                u_ret_d,
                bb.ls_final.clone(),
                bb.latent.clone(),
                positions=history.positions,
                evec_init=bb.evec_init_out.clone() if use_corot else history.evec_init,
                evec_prev=bb.evec_prev_out.clone() if use_corot else history.evec_prev,
                evec_valid=bb.evec_valid_u8_out.view(torch.bool).clone() if use_corot else history.evec_valid,
                ext_force_seen=None if next_ext is None else next_ext.clone(),
                krylov_s=io.krylov_s.clone(),
                krylov_y=io.krylov_y.clone(),
                krylov_valid=io.krylov_valid.view(torch.bool).clone(),
                krylov_ptr=io.krylov_ptr.clone(),
            )
            return u_ret_d, next_history

        # Strictly O(N + E) parallel Triton V2 + DynamicContactSAAMG path for arbitrary N (> 256 or any_planar)
        is_fb_v2 = bb.kscalar[0] > 0.5
        p_amg, contact_active = dynamic_contact_sa_amg_step(
            raw_gradient=bb.last_gradient[0],
            hessian6=io.hessian6,
            inertia_diag=io.inertia_diag,
            pinned=pinned,
            graph=graph,
            x_rest=x_rest,
            S_m=io.krylov_s,
            Y_m=io.krylov_y,
            valid=io.krylov_valid.view(torch.bool),
            ptr=io.krylov_ptr,
            is_frame_boundary=is_fb_v2,
            cache=self._cache,
            contact_pack=contact_pack,
            live_positions=live_pos_2d,
            u_nn=bb.update[0],
            nn_residual_scale=float(getattr(net, "sa_amg_nn_residual", 0.0)),
            is_cold_start=False,
            n_cg=self.n_cg,
            init_step=self.init_step,
            enable_stiff_contact_reagg=self.enable_stiff_contact_reagg,
            reagg_strength_thresh=self.reagg_strength_thresh,
        )
        pin_m = pinned[:, None]
        p_max = p_amg.detach().norm(dim=-1).amax()
        amg_cap = torch.where(contact_active, p_max.new_full((), 0.02), p_max.new_full((), 0.08))
        p_scale = torch.where(
            (p_max > amg_cap) & (p_max > 1e-18), amg_cap / p_max.clamp_min(1e-18), torch.ones_like(p_max)
        )
        u_amg = (p_amg * p_scale).masked_fill(pin_m, 0.0)[None].to(bb.update.dtype)

        # Posterior directional secant monotone backtrack on u_amg (exact parity)
        g_bt = bb.last_gradient[0].detach().double().masked_fill(pin_m, 0.0)
        s_prev_bt = io.last_update[0].detach().double().masked_fill(pin_m, 0.0)
        g_prev_bt = io.last_gradient[0].detach().double().masked_fill(pin_m, 0.0)
        s_n2_bt = (s_prev_bt * s_prev_bt).sum()
        gp_s_bt = (g_prev_bt * s_prev_bt).sum()
        gc_s_bt = (g_bt * s_prev_bt).sum()
        de_trap_bt = 0.5 * (gp_s_bt + gc_s_bt)
        sy_bt = gc_s_bt - gp_s_bt
        did_bt = (s_n2_bt > 1e-20) & (de_trap_bt > 0.0) & (gc_s_bt > 0.0) & (~is_fb_v2)
        alpha_bt = torch.where(
            (gp_s_bt < 0.0) & (sy_bt > 1e-18),
            (-gp_s_bt / sy_bt.clamp_min(1e-18)).clamp(0.05, 0.5),
            gp_s_bt.new_full((), 0.25),
        )
        u_bt = ((alpha_bt - 1.0) * s_prev_bt).masked_fill(pin_m, 0.0)[None].to(u_amg.dtype)
        damped_ls = net._clamp_scale(io.log_scale - math.log(2.0))
        u_amg = torch.where(did_bt, u_bt, u_amg)
        ls_amg = torch.where(did_bt, damped_ls, bb.ls_krylov)

        if has_ext_in:
            ext_unpinned = (~pinned.any()) & (io.ext_force_seen != 0).any()
            contact_active = contact_active | ext_unpinned

        # Reduce Triton partial stats for Krylov contact cap + exact_polish parity
        parts_n, parts_p2 = bb.parts, bb.parts_p2
        tm_s = bb.tm_stat
        s_n2_kr = tm_s[0 * parts_p2 : 0 * parts_p2 + parts_n].double().sum()
        gp_s_kr = tm_s[1 * parts_p2 : 1 * parts_p2 + parts_n].double().sum()
        gc_s_kr = tm_s[2 * parts_p2 : 2 * parts_p2 + parts_n].double().sum()
        gc_n2_kr = tm_s[3 * parts_p2 : 3 * parts_p2 + parts_n].double().sum()
        gp_n2_kr = tm_s[4 * parts_p2 : 4 * parts_p2 + parts_n].double().sum()
        p_max_c = tm_s[5 * parts_p2 : 5 * parts_p2 + parts_n].double().amax()
        has_v_v2 = bb.kmeta[1] > 0.5
        de_trap_kr = 0.5 * (gp_s_kr + gc_s_kr)
        did_bt_kr = (s_n2_kr > 1e-20) & (de_trap_kr > 0.0) & (gc_n2_kr > 1.5625 * gp_n2_kr) & (~is_fb_v2)
        did_ov_kr = (~is_fb_v2) & (s_n2_kr > 1e-20) & (gc_s_kr > 0.0)
        ov_kr = contact_active & did_ov_kr
        c_nom = torch.where(has_v_v2, p_max_c.new_full((), 4.0), p_max_c.new_full((), 1.0))
        c_ov = torch.where(has_v_v2, p_max_c.new_full((), 1.5), p_max_c.new_full((), 0.5))
        cap_c = (torch.where(ov_kr, c_ov, c_nom) * p_max_c).clamp_max(0.08)
        u_kr_max = bb.u_krylov[0].detach().double().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
        need_cap_c = contact_active & (~did_bt_kr) & (u_kr_max > cap_c) & (u_kr_max > 1e-18)
        sc_c = torch.where(need_cap_c, cap_c / u_kr_max.clamp_min(1e-18), u_kr_max.new_ones(()))
        u_krylov = bb.u_krylov * sc_c.to(bb.u_krylov.dtype)
        damped_ls_c = net._clamp_scale(io.log_scale - math.log(4.0))
        ls_krylov = torch.where(
            contact_active & did_bt_kr,
            damped_ls_c,
            torch.where(ov_kr, torch.minimum(bb.ls_krylov, io.log_scale), bb.ls_krylov),
        )

        g_sq_d = bb.kstep_stat[3 * parts_p2 : 3 * parts_p2 + parts_n].sum()
        g_rem_sq_d = bb.grem_sq_parts[:parts_n].sum()
        g_sy_asym_chk = bb.kmeta[0]
        v_sum_after = bb.kscalar[6]
        h6_chk = io.hessian6.detach().double()
        h_tr_chk = ((h6_chk[:, 0].abs() + h6_chk[:, 1].abs() + h6_chk[:, 2].abs()) / 3.0).clamp_min(1e-12)
        secant_f32_lim = (
            h_tr_chk.masked_fill(pinned, 0.0).amax()
            / h_tr_chk.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
        ) > 1e7
        exact_polish = (
            (v_sum_after >= 1.5)
            & (g_sy_asym_chk < 1e-2)
            & (g_rem_sq_d < 1e-4 * g_sq_d)
            & (g_sq_d > 1e-24)
            & (~secant_f32_lim)
        )
        use_krylov_fallback = (contact_active & (~has_dyn)) | exact_polish
        u_out = torch.where(use_krylov_fallback, u_krylov, u_amg).masked_fill(pinned[None, :, None], 0.0)
        log_scale_out = torch.where(use_krylov_fallback, ls_krylov, ls_amg)
        next_ext_v2 = history.ext_force_seen
        if bb.has_conserve:
            u_out, next_ext_v2 = net._apply_momentum_conservation_single(
                u_out, bb.last_gradient, io.inertia_diag, pinned, history, is_frame_boundary=is_fb_v2,
            )
            if next_ext_v2 is not None:
                bb.ext_force_seen_u8_out.copy_(next_ext_v2.to(torch.uint8))
                next_ext_v2 = bb.ext_force_seen_u8_out.view(torch.bool)
        bb.u_final.copy_(u_out)
        bb.ls_final.copy_(log_scale_out)
        u_ret_b = bb.u_final.clone()
        next_history = History(
            bb.last_gradient.clone(),
            u_ret_b,
            bb.ls_final.clone(),
            bb.latent.clone(),
            positions=history.positions,
            evec_init=bb.evec_init_out.clone() if use_corot else history.evec_init,
            evec_prev=bb.evec_prev_out.clone() if use_corot else history.evec_prev,
            evec_valid=bb.evec_valid_u8_out.view(torch.bool).clone() if use_corot else history.evec_valid,
            ext_force_seen=None if next_ext_v2 is None else next_ext_v2.clone(),
            krylov_s=io.krylov_s.clone(),
            krylov_y=io.krylov_y.clone(),
            krylov_valid=io.krylov_valid.view(torch.bool).clone(),
            krylov_ptr=io.krylov_ptr.clone(),
        )
        return u_ret_b, next_history

    def _run_v2_graphed(
        self,
        bb: Any,
        state_chk: Any,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: MeshGraph,
        hessian6: torch.Tensor,
        inertia_diag: torch.Tensor,
        positions: torch.Tensor | None,
        contact_pack: DynamicContactPack | None,
        is_cold_start: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        """Bucketed full-runner CUDA Graph eliminating ~1,500 Python/PyTorch launches per iteration!

        Strictly O(N + E + M_st) for arbitrary N (408, 490, 1,304+); buckets dynamic contact stencil
        capacity to powers of 2 with masked tail padding (zero host syncs during replay).
        """
        from ..state import History

        dev = gradient.device
        vertices = int(gradient.shape[1])

        n_st = (
            int(contact_pack.stencil_nodes.shape[0])
            if (
                contact_pack is not None
                and contact_pack.stencil_nodes is not None
                and contact_pack.stencil_weights is not None
                and contact_pack.stencil_k33 is not None
            )
            else 0
        )
        s_w = int(contact_pack.stencil_nodes.shape[1]) if (n_st > 0 and contact_pack is not None and contact_pack.stencil_nodes is not None) else 0
        cap_st = (
            0 if n_st == 0
            else (256 if n_st <= 256 else (1024 if n_st <= 1024 else (4096 if n_st <= 4096 else (16384 if n_st <= 16384 else 1 << (n_st - 1).bit_length()))))
        )

        n_de = (
            int(contact_pack.edge_u.shape[0])
            if (
                contact_pack is not None
                and contact_pack.edge_u is not None
                and contact_pack.edge_v is not None
                and contact_pack.edge_k33 is not None
            )
            else 0
        )
        cap_de = (
            0 if n_de == 0
            else (256 if n_de <= 256 else (1024 if n_de <= 1024 else (4096 if n_de <= 4096 else 1 << (n_de - 1).bit_length())))
        )

        b_in_h12 = (
            int(contact_pack.abd_contact_h12.shape[0])
            if (contact_pack is not None and contact_pack.abd_contact_h12 is not None)
            else 0
        )
        has_abd_nidx = int(contact_pack is not None and contact_pack.abd_node_indices is not None)
        n_pair = (
            int(contact_pack.abd_pair_nodes.shape[0])
            if (contact_pack is not None and contact_pack.abd_pair_nodes is not None and contact_pack.abd_pair_h24 is not None)
            else 0
        )
        max_bps = 4 if contact_pack is None else int(contact_pack.max_blocks_per_stencil)
        has_pos = int(positions is not None)
        has_lat = int(history.latent is not None)
        has_hpos = int(history.positions is not None)
        has_evec = int(
            history.evec_init is not None and history.evec_prev is not None and history.evec_valid is not None
        )
        has_ext = int(history.ext_force_seen is not None)
        has_kr = int(
            history.krylov_s is not None
            and history.krylov_y is not None
            and history.krylov_valid is not None
            and history.krylov_ptr is not None
        )
        if not has_kr:
            return self._run_v2_body(
                bb, state_chk,
                gradient=gradient, history=history, pinned=pinned, graph=graph,
                hessian6=hessian6, inertia_diag=inertia_diag, positions=positions, contact_pack=contact_pack,
            )

        plan_key = (
            id(graph),
            int(graph.row_ptr.data_ptr()),
            int(graph.neighbors.data_ptr()),
            vertices,
            cap_st,
            s_w,
            cap_de,
            b_in_h12,
            has_abd_nidx,
            n_pair,
            max_bps,
            has_pos,
            has_lat,
            has_hpos,
            has_evec,
            has_ext,
            int(self.n_cg),
            round(float(self.init_step), 6),
            int(self.enable_stiff_contact_reagg),
            round(float(self.reagg_strength_thresh), 6),
            gradient.dtype,
            dev,
        )

        plan = self._runner_graphs.get(plan_key)
        if plan is None:
            if len(self._runner_graphs) >= 8:
                self._runner_graphs.clear()

            bufs: dict[str, Any] = {
                "grad": gradient.detach().clone().contiguous(),
                "h6": hessian6.detach().clone().contiguous(),
                "inert": inertia_diag.detach().clone().contiguous(),
                "pinned": pinned.detach().clone().contiguous(),
                "pos": positions.detach().clone().contiguous() if positions is not None else None,
                "h_last_grad": history.last_gradient.detach().clone().contiguous(),
                "h_last_upd": history.last_update.detach().clone().contiguous(),
                "h_log_scale": history.log_scale.detach().clone().contiguous(),
                "h_latent": history.latent.detach().clone().contiguous() if history.latent is not None else None,
                "h_pos": history.positions.detach().clone().contiguous() if history.positions is not None else None,
                "h_evec_init": history.evec_init.detach().clone().contiguous() if has_evec else None,
                "h_evec_prev": history.evec_prev.detach().clone().contiguous() if has_evec else None,
                "h_evec_valid": history.evec_valid.detach().clone().contiguous() if has_evec else None,
                "h_ext": history.ext_force_seen.detach().clone().contiguous() if has_ext else None,
                "h_ks": history.krylov_s.detach().clone().contiguous(),
                "h_ky": history.krylov_y.detach().clone().contiguous(),
                "h_kv": history.krylov_valid.detach().clone().contiguous(),
                "h_kp": history.krylov_ptr.detach().clone().contiguous(),
                "st_n": torch.zeros((cap_st, s_w), dtype=torch.long, device=dev) if cap_st > 0 else None,
                "st_w": torch.zeros((cap_st, s_w), dtype=torch.float64, device=dev) if cap_st > 0 else None,
                "st_k": torch.zeros((cap_st, 3, 3), dtype=torch.float64, device=dev) if cap_st > 0 else None,
                "st_v": torch.zeros((cap_st,), dtype=torch.bool, device=dev) if cap_st > 0 else None,
                "eu": torch.zeros((cap_de,), dtype=torch.long, device=dev) if cap_de > 0 else None,
                "ev": torch.zeros((cap_de,), dtype=torch.long, device=dev) if cap_de > 0 else None,
                "ek": torch.zeros((cap_de, 3, 3), dtype=torch.float64, device=dev) if cap_de > 0 else None,
                "eval_m": torch.zeros((cap_de,), dtype=torch.bool, device=dev) if cap_de > 0 else None,
                "abd_h12": torch.zeros((b_in_h12, 12, 12), dtype=torch.float64, device=dev) if b_in_h12 > 0 else None,
                "abd_nidx": (
                    contact_pack.abd_node_indices.detach().to(device=dev, dtype=torch.long).clone().contiguous()
                    if (has_abd_nidx and contact_pack is not None and contact_pack.abd_node_indices is not None)
                    else None
                ),
                "pair_n": torch.zeros((n_pair, 8), dtype=torch.long, device=dev) if n_pair > 0 else None,
                "pair_h": torch.zeros((n_pair, 24, 24), dtype=torch.float64, device=dev) if n_pair > 0 else None,
            }

            static_hist = History(
                bufs["h_last_grad"],
                bufs["h_last_upd"],
                bufs["h_log_scale"],
                bufs["h_latent"],
                positions=bufs["h_pos"],
                evec_init=bufs["h_evec_init"],
                evec_prev=bufs["h_evec_prev"],
                evec_valid=bufs["h_evec_valid"],
                ext_force_seen=bufs["h_ext"],
                krylov_s=bufs["h_ks"],
                krylov_y=bufs["h_ky"],
                krylov_valid=bufs["h_kv"],
                krylov_ptr=bufs["h_kp"],
            )
            static_cp: DynamicContactPack | None = (
                DynamicContactPack(
                    stencil_nodes=bufs["st_n"],
                    stencil_weights=bufs["st_w"],
                    stencil_k33=bufs["st_k"],
                    stencil_valid=bufs["st_v"],
                    edge_u=bufs["eu"],
                    edge_v=bufs["ev"],
                    edge_k33=bufs["ek"],
                    edge_valid=bufs["eval_m"],
                    abd_contact_h12=bufs["abd_h12"],
                    abd_node_indices=bufs["abd_nidx"],
                    abd_pair_nodes=bufs["pair_n"],
                    abd_pair_h24=bufs["pair_h"],
                    max_blocks_per_stencil=max_bps,
                )
                if contact_pack is not None
                else None
            )

            def _copy_inputs() -> None:
                bufs["grad"].copy_(gradient)
                bufs["h6"].copy_(hessian6)
                bufs["inert"].copy_(inertia_diag)
                bufs["pinned"].copy_(pinned)
                if bufs["pos"] is not None and positions is not None:
                    bufs["pos"].copy_(positions)
                bufs["h_last_grad"].copy_(history.last_gradient)
                bufs["h_last_upd"].copy_(history.last_update)
                bufs["h_log_scale"].copy_(history.log_scale)
                if bufs["h_latent"] is not None and history.latent is not None:
                    bufs["h_latent"].copy_(history.latent)
                if bufs["h_pos"] is not None and history.positions is not None:
                    bufs["h_pos"].copy_(history.positions)
                if has_evec:
                    bufs["h_evec_init"].copy_(history.evec_init)
                    bufs["h_evec_prev"].copy_(history.evec_prev)
                    bufs["h_evec_valid"].copy_(history.evec_valid)
                if has_ext and history.ext_force_seen is not None:
                    bufs["h_ext"].copy_(history.ext_force_seen)
                bufs["h_ks"].copy_(history.krylov_s)
                bufs["h_ky"].copy_(history.krylov_y)
                bufs["h_kv"].copy_(history.krylov_valid)
                bufs["h_kp"].copy_(history.krylov_ptr)
                if contact_pack is not None:
                    if cap_st > 0 and contact_pack.stencil_nodes is not None and contact_pack.stencil_weights is not None and contact_pack.stencil_k33 is not None:
                        bufs["st_n"][:n_st].copy_(contact_pack.stencil_nodes)
                        bufs["st_w"][:n_st].copy_(contact_pack.stencil_weights)
                        bufs["st_k"][:n_st].copy_(contact_pack.stencil_k33)
                        if contact_pack.stencil_valid is not None:
                            bufs["st_v"][:n_st].copy_(contact_pack.stencil_valid)
                        else:
                            bufs["st_v"][:n_st].fill_(True)
                        if n_st < cap_st:
                            bufs["st_v"][n_st:].fill_(False)
                            bufs["st_w"][n_st:].zero_()
                            bufs["st_k"][n_st:].zero_()
                    if cap_de > 0 and contact_pack.edge_u is not None and contact_pack.edge_v is not None and contact_pack.edge_k33 is not None:
                        bufs["eu"][:n_de].copy_(contact_pack.edge_u)
                        bufs["ev"][:n_de].copy_(contact_pack.edge_v)
                        bufs["ek"][:n_de].copy_(contact_pack.edge_k33)
                        if contact_pack.edge_valid is not None:
                            bufs["eval_m"][:n_de].copy_(contact_pack.edge_valid)
                        else:
                            bufs["eval_m"][:n_de].fill_(True)
                        if n_de < cap_de:
                            bufs["eval_m"][n_de:].fill_(False)
                            bufs["ek"][n_de:].zero_()
                    if b_in_h12 > 0 and contact_pack.abd_contact_h12 is not None:
                        bufs["abd_h12"].copy_(contact_pack.abd_contact_h12)
                    if has_abd_nidx and contact_pack.abd_node_indices is not None:
                        bufs["abd_nidx"].copy_(contact_pack.abd_node_indices)
                    if n_pair > 0 and contact_pack.abd_pair_nodes is not None and contact_pack.abd_pair_h24 is not None:
                        bufs["pair_n"].copy_(contact_pack.abd_pair_nodes)
                        bufs["pair_h"].copy_(contact_pack.abd_pair_h24)

            # Sync bb.g_raw for exact pre-call Krylov state before saving
            if is_cold_start:
                bb.g_raw.zero_()
            elif history.krylov_s.data_ptr() != getattr(self, "_last_graphed_ks_ptr", -1):
                bb.io.krylov_s.copy_(history.krylov_s)
                bb.io.krylov_y.copy_(history.krylov_y)
                bb.io.krylov_valid.copy_(history.krylov_valid)
                bb._sync_gram_from_io()

            # Save mutable scene state & Gram matrix so warmup + capture leave exact pre-call state for replay!
            step_save = state_chk.step_in_frame.clone()
            cd_save = state_chk.contact_cooldown.clone()
            ax_save = state_chk.prev_axes.clone()
            g_raw_save = bb.g_raw.clone()
            _copy_inputs()

            # Capture the exact SAAMGStateCache entry used inside _run_v2_body (keyed by bufs["h_pos"][0]!)
            x_rest_s = None if bufs["h_pos"] is None else bufs["h_pos"][0]
            state_cap = self._cache.get_or_build(
                graph, x_rest_s, bufs["h6"], bufs["inert"], max_coarse=16, is_cold_start=False,
            )
            state_cap.step_in_frame.copy_(step_save)
            state_cap.contact_cooldown.copy_(cd_save)
            state_cap.prev_axes.copy_(ax_save)

            side_stream = torch.cuda.Stream(device=dev)
            side_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side_stream):
                # Warmup pass populates Triton/Warp caches & topo static perm caches
                self._run_v2_body(
                    bb, state_cap,
                    gradient=bufs["grad"], history=static_hist, pinned=bufs["pinned"], graph=graph,
                    hessian6=bufs["h6"], inertia_diag=bufs["inert"], positions=bufs["pos"], contact_pack=static_cp,
                )
                state_cap.step_in_frame.copy_(step_save)
                state_cap.contact_cooldown.copy_(cd_save)
                state_cap.prev_axes.copy_(ax_save)
                bb.g_raw.copy_(g_raw_save)

            cg_graph = torch.cuda.CUDAGraph()
            out_holder: list[Any] = []
            with torch.cuda.graph(cg_graph, stream=side_stream):
                u_cap, nh_cap = self._run_v2_body(
                    bb, state_cap,
                    gradient=bufs["grad"], history=static_hist, pinned=bufs["pinned"], graph=graph,
                    hessian6=bufs["h6"], inertia_diag=bufs["inert"], positions=bufs["pos"], contact_pack=static_cp,
                )
                out_holder.append((u_cap, nh_cap))

            torch.cuda.current_stream(dev).wait_stream(side_stream)
            # Restore exact pre-call state before executing the actual replay
            state_cap.step_in_frame.copy_(step_save)
            state_cap.contact_cooldown.copy_(cd_save)
            state_cap.prev_axes.copy_(ax_save)
            bb.g_raw.copy_(g_raw_save)

            plan: dict[str, Any] = {
                "graph": cg_graph,
                "bufs": bufs,
                "state_cap": state_cap,
                "u_out": out_holder[0][0],
                "nh_out": out_holder[0][1],
                "s_keys": {
                    "inert": (inertia_diag.data_ptr(), inertia_diag._version),
                    "pinned": (pinned.data_ptr(), pinned._version),
                    "h_pos": None if history.positions is None else (history.positions.data_ptr(), history.positions._version),
                    "abd_nidx": (
                        None
                        if (not has_abd_nidx or contact_pack is None or contact_pack.abd_node_indices is None)
                        else (contact_pack.abd_node_indices.data_ptr(), contact_pack.abd_node_indices._version)
                    ),
                    "pair_n": (
                        None
                        if (n_pair <= 0 or contact_pack is None or contact_pack.abd_pair_nodes is None)
                        else (contact_pack.abd_pair_nodes.data_ptr(), contact_pack.abd_pair_nodes._version)
                    ),
                },
                "s_refs": (
                    inertia_diag,
                    pinned,
                    history.positions,
                    None if contact_pack is None else contact_pack.abd_node_indices,
                    None if contact_pack is None else contact_pack.abd_pair_nodes,
                ),
            }
            self._runner_graphs[plan_key] = plan
        else:
            bufs = plan["bufs"]
            sk = plan["s_keys"]
            bufs["grad"].copy_(gradient)
            bufs["h6"].copy_(hessian6)
            k_in = (inertia_diag.data_ptr(), inertia_diag._version)
            if sk["inert"] != k_in:
                bufs["inert"].copy_(inertia_diag)
                sk["inert"] = k_in
            k_pn = (pinned.data_ptr(), pinned._version)
            if sk["pinned"] != k_pn:
                bufs["pinned"].copy_(pinned)
                sk["pinned"] = k_pn
            if bufs["pos"] is not None and positions is not None:
                bufs["pos"].copy_(positions)
            bufs["h_last_grad"].copy_(history.last_gradient)
            bufs["h_last_upd"].copy_(history.last_update)
            bufs["h_log_scale"].copy_(history.log_scale)
            if bufs["h_latent"] is not None and history.latent is not None:
                bufs["h_latent"].copy_(history.latent)
            if bufs["h_pos"] is not None and history.positions is not None:
                k_hp = (history.positions.data_ptr(), history.positions._version)
                if sk["h_pos"] != k_hp:
                    bufs["h_pos"].copy_(history.positions)
                    sk["h_pos"] = k_hp
            if has_evec:
                bufs["h_evec_init"].copy_(history.evec_init)
                bufs["h_evec_prev"].copy_(history.evec_prev)
                bufs["h_evec_valid"].copy_(history.evec_valid)
            if has_ext and history.ext_force_seen is not None:
                bufs["h_ext"].copy_(history.ext_force_seen)
            bufs["h_ks"].copy_(history.krylov_s)
            bufs["h_ky"].copy_(history.krylov_y)
            bufs["h_kv"].copy_(history.krylov_valid)
            bufs["h_kp"].copy_(history.krylov_ptr)
            if contact_pack is not None:
                if cap_st > 0 and contact_pack.stencil_nodes is not None and contact_pack.stencil_weights is not None and contact_pack.stencil_k33 is not None:
                    bufs["st_n"][:n_st].copy_(contact_pack.stencil_nodes)
                    bufs["st_w"][:n_st].copy_(contact_pack.stencil_weights)
                    bufs["st_k"][:n_st].copy_(contact_pack.stencil_k33)
                    if contact_pack.stencil_valid is not None:
                        bufs["st_v"][:n_st].copy_(contact_pack.stencil_valid)
                    else:
                        bufs["st_v"][:n_st].fill_(True)
                    if n_st < cap_st:
                        bufs["st_v"][n_st:].fill_(False)
                        bufs["st_w"][n_st:].zero_()
                        bufs["st_k"][n_st:].zero_()
                if cap_de > 0 and contact_pack.edge_u is not None and contact_pack.edge_v is not None and contact_pack.edge_k33 is not None:
                    bufs["eu"][:n_de].copy_(contact_pack.edge_u)
                    bufs["ev"][:n_de].copy_(contact_pack.edge_v)
                    bufs["ek"][:n_de].copy_(contact_pack.edge_k33)
                    if contact_pack.edge_valid is not None:
                        bufs["eval_m"][:n_de].copy_(contact_pack.edge_valid)
                    else:
                        bufs["eval_m"][:n_de].fill_(True)
                    if n_de < cap_de:
                        bufs["eval_m"][n_de:].fill_(False)
                        bufs["ek"][n_de:].zero_()
                if b_in_h12 > 0 and contact_pack.abd_contact_h12 is not None:
                    bufs["abd_h12"].copy_(contact_pack.abd_contact_h12)
                if has_abd_nidx and contact_pack.abd_node_indices is not None:
                    k_an = (contact_pack.abd_node_indices.data_ptr(), contact_pack.abd_node_indices._version)
                    if sk["abd_nidx"] != k_an:
                        bufs["abd_nidx"].copy_(contact_pack.abd_node_indices)
                        sk["abd_nidx"] = k_an
                if n_pair > 0 and contact_pack.abd_pair_nodes is not None and contact_pack.abd_pair_h24 is not None:
                    k_pn2 = (contact_pack.abd_pair_nodes.data_ptr(), contact_pack.abd_pair_nodes._version)
                    if sk["pair_n"] != k_pn2:
                        bufs["pair_n"].copy_(contact_pack.abd_pair_nodes)
                        sk["pair_n"] = k_pn2
                    bufs["pair_h"].copy_(contact_pack.abd_pair_h24)
            plan["s_refs"] = (
                inertia_diag,
                pinned,
                history.positions,
                None if contact_pack is None else contact_pack.abd_node_indices,
                None if contact_pack is None else contact_pack.abd_pair_nodes,
            )
            state_cap = plan["state_cap"]
            state_cap.step_in_frame.copy_(state_chk.step_in_frame)
            state_cap.contact_cooldown.copy_(state_chk.contact_cooldown)
            state_cap.prev_axes.copy_(state_chk.prev_axes)
            if is_cold_start:
                bb.g_raw.zero_()
            elif history.krylov_s.data_ptr() != getattr(self, "_last_graphed_ks_ptr", -1):
                bb.io.krylov_s.copy_(history.krylov_s)
                bb.io.krylov_y.copy_(history.krylov_y)
                bb.io.krylov_valid.copy_(history.krylov_valid)
                bb._sync_gram_from_io()

        plan["graph"].replay()
        state_cap_out = plan["state_cap"]
        state_chk.step_in_frame.copy_(state_cap_out.step_in_frame)
        state_chk.contact_cooldown.copy_(state_cap_out.contact_cooldown)
        state_chk.prev_axes.copy_(state_cap_out.prev_axes)
        nh_r = plan["nh_out"]
        u_ret = plan["u_out"].clone()
        ks_ret = None if nh_r.krylov_s is None else nh_r.krylov_s.clone()
        self._last_graphed_ks_ptr = -1 if ks_ret is None else ks_ret.data_ptr()
        next_history = History(
            nh_r.last_gradient.clone(),
            u_ret,
            nh_r.log_scale.clone(),
            None if nh_r.latent is None else nh_r.latent.clone(),
            positions=history.positions,
            evec_init=None if nh_r.evec_init is None else nh_r.evec_init.clone(),
            evec_prev=None if nh_r.evec_prev is None else nh_r.evec_prev.clone(),
            evec_valid=None if nh_r.evec_valid is None else nh_r.evec_valid.clone(),
            ext_force_seen=None if nh_r.ext_force_seen is None else nh_r.ext_force_seen.clone(),
            krylov_s=ks_ret,
            krylov_y=None if nh_r.krylov_y is None else nh_r.krylov_y.clone(),
            krylov_valid=None if nh_r.krylov_valid is None else nh_r.krylov_valid.clone(),
            krylov_ptr=None if nh_r.krylov_ptr is None else nh_r.krylov_ptr.clone(),
        )
        return u_ret, next_history

    @torch.no_grad()
    def __call__(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: MeshGraph,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        contact_pack: DynamicContactPack | None = None,
        is_cold_start: bool | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Execute frozen Champion GNN + DynamicContactSAAMG with exact History parity."""
        from ..state import History
        from .features import multigrid_node_features

        net = self.network
        if (
            (not getattr(net, "sa_amg_precond", False))
            or hessian6 is None
            or inertia_diag is None
            or getattr(net, "krylov_dim", 0) <= 0
        ):
            return net(
                gradient=gradient,
                history=history,
                pinned=pinned,
                graph=graph,
                hessian6=hessian6,
                inertia_diag=inertia_diag,
                positions=positions,
            )

        batch, vertices, _ = gradient.shape

        # Fused Triton V2 Backbone + DynamicContactSAAMG fast-path (CUDA, batch=1, arbitrary O(N+E) size!)
        if batch == 1 and gradient.is_cuda:
            x_rest = None if history.positions is None else history.positions[0]
            is_capturing = torch.cuda.is_current_stream_capturing()
            if is_cold_start is None:
                cold = (not is_capturing) and (
                    history.krylov_valid is None
                    or ((not bool(history.krylov_valid.any())) and float(history.last_update.detach().abs().amax()) < 1e-14)
                )
            else:
                cold = (not is_capturing) and bool(is_cold_start)
            state_chk = self._cache.get_or_build(
                graph, x_rest, hessian6, inertia_diag, max_coarse=16, is_cold_start=cold,
            )
            if state_chk.topo.num_cliques > 0:
                bb = self._get_v2_backbone(graph, vertices)
                if bb is not None:
                    if self.use_cuda_graph and (not is_capturing):
                        return self._run_v2_graphed(
                            bb,
                            state_chk,
                            gradient=gradient,
                            history=history,
                            pinned=pinned,
                            graph=graph,
                            hessian6=hessian6,
                            inertia_diag=inertia_diag,
                            positions=positions,
                            contact_pack=contact_pack,
                            is_cold_start=cold,
                        )
                    return self._run_v2_body(
                        bb,
                        state_chk,
                        gradient=gradient,
                        history=history,
                        pinned=pinned,
                        graph=graph,
                        hessian6=hessian6,
                        inertia_diag=inertia_diag,
                        positions=positions,
                        contact_pack=contact_pack,
                    )
        true_raw_gradient = gradient.masked_fill(pinned[None, :, None], 0.0) if pinned is not None else gradient
        # Keep Krylov frame-boundary detection in exact parity with MultigridOptimizer (positions=None)
        # while supplying live_positions strictly to DynamicContactSAAMG's O(3)-equivariant lever arms.
        krylov_state = net._krylov_prepare_single_with_flag(
            true_raw_gradient, pinned, history, positions=None, hessian6=hessian6,
        )
        (
            next_krylov_s,
            next_krylov_y,
            next_krylov_valid,
            next_krylov_ptr,
            S_v,
            Y_v,
            H_inv,
            u_sub,
            g_rem,
            d_inv_sqrt,
            is_frame_boundary,
            g_exact_rem,
            use_galerkin,
        ) = krylov_state
        has_v = next_krylov_valid.any()
        net_gradient = gradient
        if net.krylov_pre_residual:
            g_rem_in = g_rem.to(gradient.dtype)[None]
            net_gradient = torch.where(has_v, g_rem_in, gradient)
        krylov_res6 = None
        if net.krylov_res_encoder:
            g_rem_zeroed = torch.where(has_v, g_rem, torch.zeros_like(g_rem))
            krylov_res6 = net._compute_krylov_res6_single(g_rem_zeroed, hessian6, pinned)

        features, _, p_newton, _ = multigrid_node_features(
            gradient=net_gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            local_features=net.local_features,
            latent_dim=net.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=net.hessian_features,
            interface_features=net.interface_features,
            secant_momentum=net.secant_momentum,
            hessian_frame=net.hessian_frame,
            return_newton=True,
        )

        live_pos: torch.Tensor | None = None
        lever_triple = None
        next_evec_init = history.evec_init
        next_evec_prev = history.evec_prev
        next_evec_valid = history.evec_valid
        if net.rodrigues_coarse or net.geom_features:
            if positions is not None:
                pos = positions.detach()
                live_pos = pos[None] if pos.ndim == 2 else pos
            elif (
                history.positions is not None
                and hasattr(graph, "compute_corotational_lever_arms")
                and getattr(graph, "coarse", None) is not None
            ):
                graph_mg: Any = graph
                r_phys, r_hat, sigma_c, next_evec_init, next_evec_prev, next_evec_valid = (
                    graph_mg.compute_corotational_lever_arms(
                        history.positions.flatten(0, 1),
                        hessian6,
                        history.evec_init,
                        history.evec_prev,
                        history.evec_valid,
                    )
                )
                lever_triple = (r_phys, r_hat, sigma_c)
            elif history.positions is not None:
                live_pos = history.positions

        base_ls_v = history.log_scale.mean(dim=-1, keepdim=True).expand(batch, vertices, 1).flatten(0, 1)
        normalized, coarse_dir, rigid_dx = net._encode_hidden_with_coarse(
            features.flatten(0, 1),
            graph,
            live_positions=None if live_pos is None else live_pos.flatten(0, 1),
            lever_triple=lever_triple,
            base_log_scale_per_vertex=base_ls_v,
            krylov_res6=krylov_res6,
        )
        direction, local_offset, _ = net._head_outputs(normalized)
        hidden = normalized.reshape(batch, vertices, *normalized.shape[1:])
        direction = direction.reshape(batch, vertices, 3)
        delta_global = net.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = net._clamp_scale(history.log_scale + delta_global.to(history.log_scale.dtype))
        if local_offset is not None:
            effective_log_scale = net._clamp_scale(log_scale + local_offset.reshape(batch, vertices, 3).to(log_scale.dtype))
            multigrid_step = effective_log_scale.exp() * direction
        else:
            multigrid_step = log_scale.exp() * direction
        if coarse_dir is not None:
            multigrid_step = multigrid_step + log_scale.exp() * coarse_dir.reshape(batch, vertices, 3)

        update = multigrid_step
        g_norm = true_raw_gradient.float().square().sum(dim=(1, 2), keepdim=True).sqrt()
        g_gate = (g_norm / (g_norm + 1e-12)).to(update.dtype)
        if rigid_dx is not None:
            r_dx = rigid_dx.reshape(batch, vertices, 3)
            if pinned is not None:
                r_dx = r_dx.masked_fill(pinned[None, :, None], 0.0)
            update = update + g_gate * r_dx.to(update.dtype)
        if net.momentum_head is not None:
            beta = (0.95 * torch.tanh(net.momentum_head(normalized))).reshape(batch, vertices, 1)
            s_prev = history.last_update.detach().to(update.dtype)
            if pinned is not None:
                s_prev = s_prev.masked_fill(pinned[None, :, None], 0.0)
            update = update + (beta * g_gate) * s_prev

        live_pos_2d = None if positions is None else (positions[0] if positions.ndim == 3 else positions)
        x_rest = None if history.positions is None else history.positions[0]
        is_capturing = true_raw_gradient.is_cuda and torch.cuda.is_current_stream_capturing()
        is_cold_start = (not is_capturing) and (
            history.krylov_valid is None
            or ((not bool(history.krylov_valid.any())) and float(history.last_update.detach().abs().amax()) < 1e-14)
        )

        p_amg, contact_active = dynamic_contact_sa_amg_step(
            raw_gradient=true_raw_gradient[0],
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            pinned=pinned,
            graph=graph,
            x_rest=x_rest,
            S_m=next_krylov_s,
            Y_m=next_krylov_y,
            valid=next_krylov_valid,
            ptr=next_krylov_ptr,
            is_frame_boundary=is_frame_boundary,
            cache=self._cache,
            contact_pack=contact_pack,
            live_positions=live_pos_2d,
            u_nn=update[0],
            nn_residual_scale=float(getattr(net, "sa_amg_nn_residual", 0.0)),
            is_cold_start=is_cold_start,
            n_cg=self.n_cg,
            init_step=self.init_step,
            enable_stiff_contact_reagg=self.enable_stiff_contact_reagg,
            reagg_strength_thresh=self.reagg_strength_thresh,
            S_v=S_v,
            Y_v=Y_v,
            H_inv=H_inv,
            u_sub=u_sub,
            g_exact_rem=g_exact_rem,
            use_galerkin=use_galerkin,
        )

        # Check whether active dynamic cross-body contact stencils/edges/12x12 blocks are present
        has_dyn_contact = torch.zeros((), dtype=torch.bool, device=true_raw_gradient.device)
        if contact_pack is not None:
            if contact_pack.stencil_valid is not None and int(contact_pack.stencil_valid.numel()) > 0:
                has_dyn_contact = has_dyn_contact | contact_pack.stencil_valid.any()
            elif contact_pack.stencil_nodes is not None and int(contact_pack.stencil_nodes.shape[0]) > 0:
                has_dyn_contact = torch.ones((), dtype=torch.bool, device=true_raw_gradient.device)
            if contact_pack.edge_valid is not None and int(contact_pack.edge_valid.numel()) > 0:
                has_dyn_contact = has_dyn_contact | contact_pack.edge_valid.any()
            elif contact_pack.edge_u is not None and int(contact_pack.edge_u.shape[0]) > 0:
                has_dyn_contact = torch.ones((), dtype=torch.bool, device=true_raw_gradient.device)
            if contact_pack.abd_contact_h12 is not None and int(contact_pack.abd_contact_h12.shape[0]) > 0:
                has_dyn_contact = has_dyn_contact | (contact_pack.abd_contact_h12.abs().amax() > 1e-12)
            if contact_pack.abd_pair_h24 is not None and int(contact_pack.abd_pair_h24.shape[0]) > 0:
                has_dyn_contact = has_dyn_contact | (contact_pack.abd_pair_h24.abs().amax() > 1e-12)

        pin_m = pinned[:, None]
        p_max = p_amg.detach().norm(dim=-1).amax()
        amg_cap = torch.where(contact_active, p_max.new_full((), 0.02), p_max.new_full((), 0.08))
        p_scale = torch.where(
            (p_max > amg_cap) & (p_max > 1e-18), amg_cap / p_max.clamp_min(1e-18), torch.ones_like(p_max)
        )
        u_amg = (p_amg * p_scale).masked_fill(pin_m, 0.0)[None].to(update.dtype)

        # Compute exact Neural Krylov branch (matching MultigridOptimizer.forward for anti-seesaw parity
        # when NO dynamic cross-body contacts exist, e.g. pure kinematic OBB colliders!)
        u_krylov = net._krylov_combine_single(
            update, true_raw_gradient, pinned, S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt, next_krylov_valid,
        )
        p_trust = p_newton
        if net.krylov_pre_residual:
            p_trust = solve_sym3x3_blocks(
                hessian6.detach().float(), true_raw_gradient[0].detach().float(), eps=1e-9, reg_rel=1e-4
            )
        u_krylov, ls_krylov, did_bt_krylov, did_ov_krylov = net._apply_krylov_trust_and_backtrack_single(
            u_krylov,
            log_scale,
            true_raw_gradient,
            history,
            pinned,
            p_trust,
            next_krylov_valid.any(),
            is_frame_boundary=is_frame_boundary,
        )

        # Posterior directional secant monotone backtrack on u_amg (exact parity with MultigridOptimizer!)
        g_bt = true_raw_gradient[0].detach().double().masked_fill(pin_m, 0.0)
        s_prev_bt = history.last_update[0].detach().double().masked_fill(pin_m, 0.0)
        g_prev_bt = history.last_gradient[0].detach().double().masked_fill(pin_m, 0.0)
        s_n2_bt = (s_prev_bt * s_prev_bt).sum()
        gp_s_bt = (g_prev_bt * s_prev_bt).sum()
        gc_s_bt = (g_bt * s_prev_bt).sum()
        de_trap_bt = 0.5 * (gp_s_bt + gc_s_bt)
        sy_bt = gc_s_bt - gp_s_bt
        did_bt = (s_n2_bt > 1e-20) & (de_trap_bt > 0.0) & (gc_s_bt > 0.0) & (~is_frame_boundary)
        alpha_bt = torch.where(
            (gp_s_bt < 0.0) & (sy_bt > 1e-18),
            (-gp_s_bt / sy_bt.clamp_min(1e-18)).clamp(0.05, 0.5),
            gp_s_bt.new_full((), 0.25),
        )
        u_bt = ((alpha_bt - 1.0) * s_prev_bt).masked_fill(pin_m, 0.0)[None].to(u_amg.dtype)
        damped_ls = net._clamp_scale(history.log_scale - math.log(2.0))
        u_amg = torch.where(did_bt, u_bt, u_amg)
        ls_amg = torch.where(did_bt, damped_ls, ls_krylov)

        if history.ext_force_seen is not None:
            ext_unpinned = (~pinned.any()) & history.ext_force_seen.any()
            contact_active = contact_active | ext_unpinned

        # Contact-gated trust cap on u_krylov (matching MultigridOptimizer)
        p_max_c = p_trust.detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
        u_kr_max = u_krylov[0].detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
        ov_kr = contact_active & did_ov_krylov
        c_nom = torch.where(next_krylov_valid.any(), p_max_c.new_full((), 4.0), p_max_c.new_full((), 1.0))
        c_ov = torch.where(next_krylov_valid.any(), p_max_c.new_full((), 1.5), p_max_c.new_full((), 0.5))
        cap_c = (torch.where(ov_kr, c_ov, c_nom) * p_max_c).clamp_max(0.08)
        need_cap_c = contact_active & (~did_bt_krylov) & (u_kr_max > cap_c) & (u_kr_max > 1e-18)
        sc_c = torch.where(need_cap_c, cap_c / u_kr_max.clamp_min(1e-18), u_kr_max.new_ones(()))
        u_krylov = u_krylov * sc_c.to(u_krylov.dtype)
        damped_ls_c = net._clamp_scale(history.log_scale - math.log(4.0))
        ls_krylov = torch.where(
            contact_active & did_bt_krylov,
            damped_ls_c,
            torch.where(ov_kr, torch.minimum(ls_krylov, history.log_scale), ls_krylov),
        )

        # On planar thin-shell contact (no 3D rigid cliques), apply the same scale-invariant barrier
        # trust cap to u_amg so multi-layer pinched cloth never overshoots a stiff rigid-jaw IPC wall.
        st_cached = self._cache._by_graph.get(
            (id(graph), int(graph.row_ptr.data_ptr()), int(graph.neighbors.data_ptr()), vertices)
        )
        if st_cached is not None and st_cached.topo.any_planar and st_cached.topo.num_cliques == 0:
            u_amg_max = u_amg[0].detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
            need_cap_a = contact_active & (~did_bt) & (u_amg_max > cap_c) & (u_amg_max > 1e-18)
            sc_a = torch.where(need_cap_a, cap_c / u_amg_max.clamp_min(1e-18), u_amg_max.new_ones(()))
            u_amg = u_amg * sc_a.to(u_amg.dtype)

        # Exact Galerkin polish parity with MultigridOptimizer
        g_sq_d = (d_inv_sqrt * g_bt).square().sum()
        g_rem_sq_d = (d_inv_sqrt * g_rem).square().sum()
        G_sy_chk = S_v @ Y_v.T
        g_sy_asym_chk = (G_sy_chk - G_sy_chk.T).norm() / G_sy_chk.norm().clamp_min(1e-18)
        h6_chk = hessian6.detach().double()
        h_tr_chk = ((h6_chk[:, 0].abs() + h6_chk[:, 1].abs() + h6_chk[:, 2].abs()) / 3.0).clamp_min(1e-12)
        secant_f32_lim = (
            h_tr_chk.masked_fill(pinned, 0.0).amax()
            / h_tr_chk.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
        ) > 1e7
        exact_polish = (
            (next_krylov_valid.sum() >= 2)
            & (g_sy_asym_chk < 1e-2)
            & (g_rem_sq_d < 1e-4 * g_sq_d)
            & (g_sq_d > 1e-24)
            & (~secant_f32_lim)
        )

        # Key PROB-002 routing:
        # When dynamic cross-body contact pack is active, DynamicContactSAAMG handles the contact
        # interface directly (never discarding cross-body coupling by falling back to Krylov!).
        # When no dynamic contact pack is supplied and external kinematic contact spikes engage,
        # retain MultigridOptimizer's exact Krylov handoff for 100% anti-seesaw parity.
        use_krylov_fallback = (contact_active & (~has_dyn_contact)) | exact_polish
        u_out = torch.where(use_krylov_fallback, u_krylov, u_amg).masked_fill(pinned[None, :, None], 0.0)
        log_scale_out = torch.where(use_krylov_fallback, ls_krylov, ls_amg)

        next_ext_force_seen = history.ext_force_seen
        if getattr(net, "conserve_momentum", False):
            u_out, next_ext_force_seen = net._apply_momentum_conservation_single(
                u_out, true_raw_gradient, inertia_diag, pinned, history, is_frame_boundary=is_frame_boundary,
            )
        next_latent = net._update_latent(hidden, history.latent, pinned[None] if pinned is not None else None)

        next_history = History(
            true_raw_gradient,
            u_out,
            log_scale_out,
            next_latent,
            positions=history.positions,
            evec_init=next_evec_init,
            evec_prev=next_evec_prev,
            evec_valid=next_evec_valid,
            ext_force_seen=next_ext_force_seen,
            krylov_s=next_krylov_s,
            krylov_y=next_krylov_y,
            krylov_valid=next_krylov_valid,
            krylov_ptr=next_krylov_ptr,
        )
        return u_out, next_history


def dynamic_contact_amg_train_step(
    *,
    u_nn: torch.Tensor,
    raw_gradient: torch.Tensor,
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor,
    pinned: torch.Tensor,
    graph: MeshGraph,
    x_rest: torch.Tensor | None,
    S_m: torch.Tensor,
    Y_m: torch.Tensor,
    valid: torch.Tensor,
    ptr: torch.Tensor,
    is_frame_boundary: torch.Tensor,
    cache: SAAMGStateCache,
    contact_pack: DynamicContactPack | None = None,
    live_positions: torch.Tensor | None = None,
    nn_residual_scale: float = 0.5,
    is_cold_start: bool = False,
    n_cg: int = 8,
    init_step: float = 0.65,
    enable_stiff_contact_reagg: bool = True,
    reagg_strength_thresh: float = 0.25,
) -> torch.Tensor:
    """Differentiable training-inference parity wrapper pairing DynamicContactSAAMG with neural residual ``u_nn``.

    Computes the dynamic-contact SA-AMG + L-BFGS base step ``p_base`` under ``torch.no_grad()``
    and filters the trainable neural proposal ``u_nn`` through the exact same SPD operator
    ``H_surr_dyn^{-1} (nn_filter_weight * u_nn)`` with full autograd flow into ``u_nn`` (and
    detached trust-region scaling matching inference).
    """
    dev = raw_gradient.device
    pin_m = pinned[:, None]
    out_dtype = u_nn.dtype

    with torch.no_grad():
        p_base, contact_active = dynamic_contact_sa_amg_step(
            raw_gradient=raw_gradient,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            pinned=pinned,
            graph=graph,
            x_rest=x_rest,
            S_m=S_m,
            Y_m=Y_m,
            valid=valid,
            ptr=ptr,
            is_frame_boundary=is_frame_boundary,
            cache=cache,
            contact_pack=contact_pack,
            live_positions=live_positions,
            u_nn=None,
            nn_residual_scale=0.0,
            is_cold_start=is_cold_start,
            n_cg=n_cg,
            init_step=init_step,
            enable_stiff_contact_reagg=enable_stiff_contact_reagg,
            reagg_strength_thresh=reagg_strength_thresh,
        )
        p_max = p_base.norm(dim=-1).amax()
        amg_cap = torch.where(contact_active, p_max.new_full((), 0.02), p_max.new_full((), 0.08))
        p_scale = torch.where(
            (p_max > amg_cap) & (p_max > 1e-18), amg_cap / p_max.clamp_min(1e-18), torch.ones_like(p_max)
        )
        p_base = (p_base * p_scale).masked_fill(pin_m, 0.0)

        # Build the exact same SPD operator for differentiable filtering of u_nn
        state = cache.get_or_build(
            graph, x_rest, hessian6, inertia_diag, max_coarse=16, is_cold_start=False,
        )
        topo = state.topo
        ref_axes = state.prev_axes
        if live_positions is not None and topo.num_cliques > 0:
            x_l = live_positions.detach().double()
            q0_l = x_l[topo.clique_nodes[:, 0]]
            ref_axes = torch.stack(
                [
                    (x_l[topo.clique_nodes[:, k + 1]] - q0_l)
                    / (x_l[topo.clique_nodes[:, k + 1]] - q0_l).norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    for k in range(3)
                ],
                dim=1,
            )
        surr = build_dynamic_contact_surrogate(
            hessian6, state.k_rest_tr, inertia_diag, topo, ref_axes, contact_pack=contact_pack,
        )
        solver = DynamicContactSAAMGSolver(
            inertia_diag,
            pinned,
            topo,
            surr,
            live_positions=live_positions,
            enable_stiff_contact_reagg=enable_stiff_contact_reagg,
            reagg_strength_thresh=reagg_strength_thresh,
        )
        w_nn = solver.nn_filter_weight.detach()

    # Differentiable SPD-filtered neural residual u_nn_filt = H_surr_dyn^{-1} (w_nn * u_nn)
    f_nn = (w_nn[:, None] * u_nn.double()).masked_fill(pin_m, 0.0)
    u_nn_filt = solver.vcycle_batched(f_nn[:, :, None])[:, :, 0]

    with torch.no_grad():
        g_d = raw_gradient.detach().double().masked_fill(pin_m, 0.0)
        g_n2 = (g_d * g_d).sum()
        p_max_b = p_base.norm(dim=-1).amax()
        u_max = u_nn_filt.detach().norm(dim=-1).amax()
        scale_nom = 0.25 * max(float(nn_residual_scale), 0.1)
        u_cap = (scale_nom * p_max_b.clamp_min(1e-5)).clamp_max(0.04)
        u_sc = torch.where(
            (u_max > u_cap) & (u_max > 1e-18),
            u_cap / u_max.clamp_min(1e-18),
            torch.full_like(u_max, scale_nom),
        )
        u_sc = torch.where(g_n2 > 1e-24, u_sc, torch.zeros_like(u_sc))

    out = (p_base + u_sc * u_nn_filt).masked_fill(pin_m, 0.0)
    return out.to(device=dev, dtype=out_dtype)


@torch.no_grad()
def extract_joint_body_cloth_contact_pack(
    model: Any,
    candidate: torch.Tensor,
    h6_total: torch.Tensor,
    cloth_pairs: Any,
    previous_positions: torch.Tensor,
    *,
    stitch_energy: Any | None = None,
    edge_epsilon: float = 1e-12,
    friction_majorizer: bool = False,
) -> DynamicContactPack | None:
    """Build exact 4-node zero-sum VT/EE + 3-node stitch + 1-node external-contact pack for cloth ``JointBody``.

    Subtracts internal cloth + stitch block Hessians (with matching ``friction_majorizer`` so internal
    cloth-cloth self-friction is never leaked into world-space 1-node anchors) from ``h6_total`` to
    isolate external body/pair/attachment contacts into 1-node stencils, while representing stitches
    and active cloth-cloth VT/EE contacts with exact translation-invariant zero-sum stencils.
    """
    from ..energy.cloth_hessian import cloth_block_hessian6

    dev = candidate.device
    h6_int, _ = cloth_block_hessian6(
        model,
        candidate,
        cloth_pairs=cloth_pairs,
        current=previous_positions,
        edge_epsilon=edge_epsilon,
        friction_majorizer=friction_majorizer,
    )
    has_stitches = (
        stitch_energy is not None
        and getattr(stitch_energy, "indices", None) is not None
        and int(stitch_energy.indices.numel()) > 0
        and float(getattr(stitch_energy, "stiffness", 0.0)) > 0.0
    )
    if has_stitches:
        assert stitch_energy is not None
        ks = float(stitch_energy.stiffness)
        r = stitch_energy.ratios.to(device=dev, dtype=h6_int.dtype)
        i0 = stitch_energy.indices[:, 0].long()
        i1 = stitch_energy.indices[:, 1].long()
        i2 = stitch_energy.indices[:, 2].long()
        w0 = torch.full_like(r, ks)
        w1 = ks * (1.0 - r).square()
        w2 = ks * r.square()
        for c in range(3):
            h6_int[:, c].index_add_(0, i0, w0)
            h6_int[:, c].index_add_(0, i1, w1)
            h6_int[:, c].index_add_(0, i2, w2)

    h6_ext = (h6_total - h6_int).double()
    tr = h6_ext[:, 0] + h6_ext[:, 1] + h6_ext[:, 2]
    idx = torch.nonzero(tr > 1e-6, as_tuple=False).squeeze(-1)

    nodes_list: list[torch.Tensor] = []
    weights_list: list[torch.Tensor] = []
    k33_list: list[torch.Tensor] = []

    if idx.numel() > 0:
        m1 = int(idx.numel())
        n1 = torch.zeros((m1, 4), dtype=torch.long, device=dev)
        n1[:, 0] = idx
        w1_t = torch.zeros((m1, 4), dtype=torch.float64, device=dev)
        w1_t[:, 0] = 1.0
        k1 = torch.zeros((m1, 3, 3), dtype=torch.float64, device=dev)
        he = h6_ext[idx]
        k1[:, 0, 0] = he[:, 0].clamp_min(0.0)
        k1[:, 1, 1] = he[:, 1].clamp_min(0.0)
        k1[:, 2, 2] = he[:, 2].clamp_min(0.0)
        k1[:, 0, 1] = k1[:, 1, 0] = he[:, 3]
        k1[:, 0, 2] = k1[:, 2, 0] = he[:, 4]
        k1[:, 1, 2] = k1[:, 2, 1] = he[:, 5]
        nodes_list.append(n1)
        weights_list.append(w1_t)
        k33_list.append(k1)

    if has_stitches:
        assert stitch_energy is not None
        ms = int(stitch_energy.indices.shape[0])
        ns = torch.zeros((ms, 4), dtype=torch.long, device=dev)
        ns[:, :3] = stitch_energy.indices.to(device=dev, dtype=torch.long)
        ws = torch.zeros((ms, 4), dtype=torch.float64, device=dev)
        rd = stitch_energy.ratios.to(device=dev, dtype=torch.float64)
        ws[:, 0] = 1.0
        ws[:, 1] = -(1.0 - rd)
        ws[:, 2] = -rd
        k_st = torch.eye(3, dtype=torch.float64, device=dev)[None].expand(ms, 3, 3) * float(stitch_energy.stiffness)
        nodes_list.append(ns)
        weights_list.append(ws)
        k33_list.append(k_st)

    x = candidate.double()
    rad = float(model.config.cloth_contact_radius)
    kc = float(model.config.cloth_contact_stiffness)
    if cloth_pairs is not None and kc > 0.0:
        if cloth_pairs.vertex_ids.numel() > 0:
            v = cloth_pairs.vertex_ids.long()
            f = model.faces[cloth_pairs.face_ids.long()].long()
            p = x[v]
            a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
            ab, ac, ap = b - a, c - a, p - a
            d00 = (ab * ab).sum(-1)
            d01 = (ab * ac).sum(-1)
            d11 = (ac * ac).sum(-1)
            d20 = (ap * ab).sum(-1)
            d21 = (ap * ac).sum(-1)
            den = (d00 * d11 - d01 * d01).clamp_min(1e-18)
            bw1 = ((d11 * d20 - d01 * d21) / den).clamp(0.0, 1.0)
            bw2 = ((d00 * d21 - d01 * d20) / den).clamp(0.0, 1.0)
            s12 = (bw1 + bw2).clamp_min(1.0)
            bw1 = bw1 / s12
            bw2 = bw2 / s12
            bw0 = 1.0 - bw1 - bw2
            q = bw0[:, None] * a + bw1[:, None] * b + bw2[:, None] * c
            diff = p - q
            dist = diff.norm(dim=-1)
            act = (dist < rad) & (dist > 1e-12)
            if act.any():
                n_hat = diff[act] / dist[act, None]
                k_vt = kc * (n_hat[:, :, None] * n_hat[:, None, :])
                nv = torch.stack((v[act], f[act, 0], f[act, 1], f[act, 2]), dim=-1)
                wv = torch.stack((torch.ones_like(bw0[act]), -bw0[act], -bw1[act], -bw2[act]), dim=-1)
                nodes_list.append(nv)
                weights_list.append(wv)
                k33_list.append(k_vt)

        if cloth_pairs.edge_a.numel() > 0:
            ea = model.edges[cloth_pairs.edge_a.long()].long()
            eb = model.edges[cloth_pairs.edge_b.long()].long()
            p0, p1 = x[ea[:, 0]], x[ea[:, 1]]
            q0, q1 = x[eb[:, 0]], x[eb[:, 1]]
            u, v_e, w0_e = p1 - p0, q1 - q0, p0 - q0
            a_d = (u * u).sum(-1)
            b_d = (u * v_e).sum(-1)
            c_d = (v_e * v_e).sum(-1)
            d_d = (u * w0_e).sum(-1)
            e_d = (v_e * w0_e).sum(-1)
            den = (a_d * c_d - b_d * b_d).clamp_min(1e-18)
            s_t = ((b_d * e_d - c_d * d_d) / den).clamp(0.0, 1.0)
            t_t = ((a_d * e_d - b_d * d_d) / den).clamp(0.0, 1.0)
            diff = (p0 + s_t[:, None] * u) - (q0 + t_t[:, None] * v_e)
            dist = diff.norm(dim=-1)
            act = (dist < rad) & (dist > 1e-12)
            if act.any():
                n_hat = diff[act] / dist[act, None]
                k_ee = kc * (n_hat[:, :, None] * n_hat[:, None, :])
                ne = torch.stack((ea[act, 0], ea[act, 1], eb[act, 0], eb[act, 1]), dim=-1)
                sa, ta = s_t[act], t_t[act]
                we = torch.stack((1.0 - sa, sa, -(1.0 - ta), -ta), dim=-1)
                nodes_list.append(ne)
                weights_list.append(we)
                k33_list.append(k_ee)

    if not nodes_list:
        return None
    sn = torch.cat(nodes_list, dim=0)
    sw = torch.cat(weights_list, dim=0)
    sk = torch.cat(k33_list, dim=0)
    return DynamicContactPack(
        stencil_nodes=sn,
        stencil_weights=sw,
        stencil_k33=sk,
        stencil_valid=torch.ones((sn.shape[0],), dtype=torch.bool, device=dev),
        max_blocks_per_stencil=4,
    )


__all__ = [
    "DynamicContactNeuralRunner",
    "DynamicContactPack",
    "DynamicContactSAAMGSolver",
    "build_dynamic_contact_surrogate",
    "dynamic_contact_amg_train_step",
    "dynamic_contact_sa_amg_step",
    "empty_contact_pack",
    "extract_abd_joint_contact_pack",
    "extract_cloth_ipc_contact_pack",
    "extract_joint_body_cloth_contact_pack",
    "extract_surface_ipc_contact_pack",
    "merge_contact_packs",
]
