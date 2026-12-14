"""Honest 2-Level 6-DOF Dynamic-Contact V-Cycle (Classical & Learned-SPD) and On-Demand Tier-1 PCG.

Key properties:
  - Bypasses the N <= 64 dense 3N x 3N Cholesky shortcut so small HOI scenes run an honest 2-level 6-DOF V-cycle.
  - ``apply_learned_spd_vcycle`` is strictly symmetric (<1e-12), strictly SPD, strictly O(3)-equivariant when
    ``s_c[c] = (s_{c,t} I_3, s_{c,r} I_3)``, 100% differentiable w.r.t. ``(omega_v, s_c)``, and reduces to the
    exact classical V-cycle when ``omega_v == smooth_omega`` and ``s_c == 1``.
  - ``solve_tier1_pcg`` reuses the already-assembled ``DynamicContactSAAMGSolver`` (0 extra AMG builds) for
    on-demand ``n_cg=3`` L-BFGS + PCG escalation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .dynamic_contact_amg import (
    DynamicContactPack,
    DynamicContactSAAMGSolver,
    build_dynamic_contact_surrogate,
)
from .sa_amg import ExactCliqueTopology, _skew


@dataclass
class HonestAMGBundle:
    """Honest 2-level 6-DOF solver plus cached differentiable smoother & coarse diagnostics."""

    solver: DynamicContactSAAMGSolver
    surrogate: dict[str, Any]
    abd_inv12: torch.Tensor | None      # (B, 12, 12) float64
    ac_diag_6: torch.Tensor             # (C_top, 6) float64
    p_max: int
    omega_max: float
    contact_active: bool
    has_dyn_contact: bool


@torch.no_grad()
def populate_iterative_2level_fields(
    solver: DynamicContactSAAMGSolver,
    live_positions: torch.Tensor | None,
    *,
    enable_stiff_contact_reagg: bool = True,
    reagg_strength_thresh: float = 0.25,
) -> torch.Tensor:
    """Populate honest 2-level iterative SA-AMG fields on small N <= 64 scenes (no dense Cholesky shortcut).

    Returns ``ac_diag_6`` of shape ``(C_top, 6)`` float64.
    """
    dev = solver.dev
    if solver._l_dense is None and solver._l_dense_f32 is None:
        assert solver.l_ac is not None
        return solver.l_ac.square().sum(dim=-1).reshape(solver.c_cnt, 6).clamp_min(1e-12)

    n = solver.n
    topo = solver.topo
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)

    has_stencils = (
        solver.st_nodes is not None
        and solver.st_weights is not None
        and solver.st_k33 is not None
        and int(solver.st_nodes.shape[0]) > 0
    )
    has_dyn_edges = (
        solver.e_u is not None
        and solver.e_v is not None
        and solver.e_k33 is not None
        and int(solver.e_u.shape[0]) > 0
    )
    has_abd_pairs = (
        solver.abd_pair_nodes is not None
        and solver.abd_pair_h24 is not None
        and int(solver.abd_pair_nodes.shape[0]) > 0
    )

    solver._l_dense = None
    solver._l_dense_f32 = None
    solver._h_dense_f64 = None
    solver._dense_inv_sqrt_dof = None
    solver.abd_chain_l = None
    solver.abd_chain_inv = None
    solver.abd_chain_nodes_flat = None
    solver.abd_l12 = None

    if solver.abd_h12 is not None and topo.num_cliques > 0:
        b_clq = topo.num_cliques
        d12_base = solver.abd_h12.clone()
        for s in range(4):
            n_s = topo.clique_nodes[:, s]
            d12_base[:, 3 * s : 3 * s + 3, 3 * s : 3 * s + 3] += (
                solver.m_d[n_s, None, None] * eye3[None] + solver.k_contact_rem[n_s]
            )
        if solver.joint_k.numel() > 0:
            w4 = topo.joint_w5[:, :4]
            ww = solver.joint_k[:, None, None] * (w4[:, :, None] * w4[:, None, :])
            j12 = torch.einsum("jkl,ab->jkalb", ww, eye3).reshape(-1, 12, 12)
            d12_base.index_add_(0, topo.joint_cid, j12)
        if solver.abd_extra_h12 is not None:
            d12_base = d12_base + solver.abd_extra_h12

        # Keep 4 * b_clq < n so chain smoother never inverts an entire all-rigid system directly
        use_abd_chain = (1 < b_clq <= 16) and (has_stencils or has_abd_pairs) and (4 * b_clq < n)
        if use_abd_chain:
            node_to_clq = torch.full((n,), -1, dtype=torch.long, device=dev)
            node_to_slot = torch.zeros((n,), dtype=torch.long, device=dev)
            node_to_clq[topo.clique_nodes] = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None].expand(b_clq, 4)
            node_to_slot[topo.clique_nodes] = torch.arange(4, dtype=torch.long, device=dev)[None, :].expand(b_clq, 4)
            n_abd = 4 * b_clq
            d_chain_4b = torch.zeros((n_abd * n_abd, 3, 3), dtype=torch.float64, device=dev)
            d12_44 = d12_base.reshape(b_clq, 4, 3, 4, 3).permute(0, 1, 3, 2, 4)
            ar_b = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None, None] * 4
            ar_4 = torch.arange(4, dtype=torch.long, device=dev)
            row_b = ar_b + ar_4[None, :, None]
            col_b = ar_b + ar_4[None, None, :]
            d_chain_4b.index_add_(0, (row_b * n_abd + col_b).reshape(-1), d12_44.reshape(-1, 3, 3))
            if has_stencils and solver.st_nodes is not None and solver.st_weights is not None and solver.st_k33 is not None:
                st_c = node_to_clq[solver.st_nodes]
                st_s = node_to_slot[solver.st_nodes]
                w_abd = torch.where(st_c >= 0, solver.st_weights, torch.zeros_like(solver.st_weights))
                blk_id = st_c.clamp_min(0) * 4 + st_s
                g_st = (w_abd[:, :, None, None, None] * w_abd[:, None, :, None, None]) * solver.st_k33[:, None, None, :, :]
                d_chain_4b.index_add_(0, (blk_id[:, :, None] * n_abd + blk_id[:, None, :]).reshape(-1), g_st.reshape(-1, 3, 3))
            if has_abd_pairs and solver.abd_pair_nodes is not None and solver.abd_pair_h24 is not None:
                m_p = int(solver.abd_pair_nodes.shape[0])
                p_c = node_to_clq[solver.abd_pair_nodes]
                p_s = node_to_slot[solver.abd_pair_nodes]
                p_ok = p_c >= 0
                p_blk = p_c.clamp_min(0) * 4 + p_s
                h24_blk = solver.abd_pair_h24.reshape(m_p, 8, 3, 8, 3).permute(0, 1, 3, 2, 4)
                mask_p = (p_ok[:, :, None] & p_ok[:, None, :]).double()[:, :, :, None, None]
                d_chain_4b.index_add_(0, (p_blk[:, :, None] * n_abd + p_blk[:, None, :]).reshape(-1), (h24_blk * mask_p).reshape(-1, 3, 3))
            dim_c = 12 * b_clq
            d_chain = d_chain_4b.reshape(n_abd, n_abd, 3, 3).permute(0, 2, 1, 3).reshape(dim_c, dim_c)
            d_chain = 0.5 * (d_chain + d_chain.T)
            clq_flat = topo.clique_nodes.reshape(-1)
            free_dof = solver.free_m[clq_flat, 0][:, None].expand(n_abd, 3).reshape(dim_c)
            d_chain = d_chain * (free_dof[:, None] & free_dof[None, :]).double()
            blk_tr_c = (d_chain.diagonal().reshape(n_abd, 3).abs().sum(dim=-1, keepdim=True) / 3.0).clamp_min(1e-12)
            reg_c = torch.where(
                free_dof,
                (1e-6 * blk_tr_c).expand(n_abd, 3).reshape(dim_c),
                torch.ones(dim_c, dtype=torch.float64, device=dev),
            )
            d_chain.diagonal().add_(reg_c)
            l_ch, info_ch = torch.linalg.cholesky_ex(d_chain)
            eye_ch = torch.eye(dim_c, dtype=torch.float64, device=dev)
            solver.abd_chain_l = torch.where(info_ch != 0, eye_ch, l_ch).contiguous()
            solver.abd_chain_nodes_flat = clq_flat.contiguous()
            solver.abd_chain_inv = torch.cholesky_solve(eye_ch, solver.abd_chain_l).contiguous()
        else:
            d12 = d12_base
            if solver.abd_stencil_h12 is not None:
                d12 = d12 + solver.abd_stencil_h12
            if has_abd_pairs and solver.abd_pair_nodes is not None and solver.abd_pair_h24 is not None:
                node_to_clq = torch.full((n,), -1, dtype=torch.long, device=dev)
                node_to_slot = torch.zeros((n,), dtype=torch.long, device=dev)
                node_to_clq[topo.clique_nodes] = torch.arange(b_clq, dtype=torch.long, device=dev)[:, None].expand(b_clq, 4)
                node_to_slot[topo.clique_nodes] = torch.arange(4, dtype=torch.long, device=dev)[None, :].expand(b_clq, 4)
                m_p = int(solver.abd_pair_nodes.shape[0])
                p_c = node_to_clq[solver.abd_pair_nodes]
                p_s = node_to_slot[solver.abd_pair_nodes]
                h24_blk = solver.abd_pair_h24.reshape(m_p, 8, 3, 8, 3).permute(0, 1, 3, 2, 4)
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
            solver.abd_l12 = torch.where((info12 != 0)[:, None, None], eye12.expand_as(l12), l12)

    c_cnt = topo.C_top
    f2c = topo.f2c_top
    if enable_stiff_contact_reagg and (has_stencils or has_dyn_edges) and c_cnt > 1:
        f2c = solver._stiff_contact_reaggregate(f2c, c_cnt, solver.d_v, reagg_strength_thresh=reagg_strength_thresh)
    solver.c_cnt = c_cnt
    solver.f2c = f2c

    if live_positions is not None and int(live_positions.shape[0]) == n:
        x_l = live_positions.detach().double()
        cnt_c = torch.zeros(c_cnt, dtype=torch.float64, device=dev)
        sum_x = torch.zeros((c_cnt, 3), dtype=torch.float64, device=dev)
        cnt_c.index_add_(0, f2c, torch.ones(n, dtype=torch.float64, device=dev))
        sum_x.index_add_(0, f2c, x_l)
        cm_l = sum_x / cnt_c.clamp_min(1.0)[:, None]
        if topo.num_cliques > 0:
            cm_l[f2c[topo.clique_nodes[:, 0]]] = x_l[topo.clique_nodes[:, 0]]
        r_live = x_l - cm_l[f2c]
    else:
        r_live = topo.r_rest.clone()
    b_i = torch.zeros((n, 3, 6), dtype=torch.float64, device=dev)
    b_i[:, :, :3] = eye3[None]
    b_i[:, :, 3:] = -_skew(r_live)
    solver.b_i = b_i * solver.free_m[:, :, None].double()
    solver.b_i_t = solver.b_i.transpose(-1, -2)

    a_blk = torch.zeros((c_cnt * c_cnt, 6, 6), dtype=torch.float64, device=dev)
    ci = torch.arange(c_cnt, device=dev)
    d_mc = solver.m_d[:, None, None] * eye3[None] + solver.k_contact_rem
    a_diag = torch.zeros((c_cnt, 6, 6), dtype=torch.float64, device=dev)
    a_diag.index_add_(0, f2c, torch.bmm(solver.b_i_t, torch.bmm(d_mc, solver.b_i)))
    a_blk[ci * c_cnt + ci] = a_diag

    if topo.u_e.numel() > 0:
        bu, bv = solver.b_i[topo.u_e], solver.b_i[topo.v_e]
        cu, cv = f2c[topo.u_e], f2c[topo.v_e]
        wbu, wbv = torch.bmm(solver.w_e, bu), torch.bmm(solver.w_e, bv)
        a_blk.index_add_(0, cu * c_cnt + cu, torch.bmm(bu.transpose(-1, -2), wbu))
        a_blk.index_add_(0, cv * c_cnt + cv, torch.bmm(bv.transpose(-1, -2), wbv))
        cross_uv = -torch.bmm(bu.transpose(-1, -2), wbv)
        a_blk.index_add_(0, cu * c_cnt + cv, cross_uv)
        a_blk.index_add_(0, cv * c_cnt + cu, cross_uv.transpose(-1, -2))
    if solver.joint_k.numel() > 0:
        c_clq = f2c[topo.clique_nodes[topo.joint_cid, 0]]
        c_ext = f2c[topo.joint_v]
        b_anc = (topo.joint_w5[:, :4, None, None] * solver.b_i[topo.clique_nodes[topo.joint_cid]]).sum(dim=1)
        b_ext = solver.b_i[topo.joint_v]
        kj = solver.joint_k[:, None, None]
        a_blk.index_add_(0, c_clq * c_cnt + c_clq, kj * torch.bmm(b_anc.transpose(-1, -2), b_anc))
        a_blk.index_add_(0, c_ext * c_cnt + c_ext, kj * torch.bmm(b_ext.transpose(-1, -2), b_ext))
        cross_j = -kj * torch.bmm(b_anc.transpose(-1, -2), b_ext)
        a_blk.index_add_(0, c_clq * c_cnt + c_ext, cross_j)
        a_blk.index_add_(0, c_ext * c_cnt + c_clq, cross_j.transpose(-1, -2))
    if topo.num_cliques > 0 and (solver.abd_h12 is not None or solver.abd_extra_h12 is not None):
        h12_ac = torch.zeros((topo.num_cliques, 12, 12), dtype=torch.float64, device=dev)
        if solver.abd_h12 is not None:
            h12_ac = h12_ac + solver.abd_h12
        if solver.abd_extra_h12 is not None:
            h12_ac = h12_ac + solver.abd_extra_h12
        b_clq_12x6 = solver.b_i[topo.clique_nodes].reshape(topo.num_cliques, 12, 6)
        ac_clq = torch.bmm(b_clq_12x6.transpose(-1, -2), torch.bmm(h12_ac, b_clq_12x6))
        c_b = f2c[topo.clique_nodes[:, 0]]
        a_blk.index_add_(0, c_b * c_cnt + c_b, ac_clq)
    if has_stencils and solver.st_nodes is not None and solver.st_weights is not None and solver.st_k33 is not None:
        if dev.type == "cuda":
            from ..kernels.dynamic_contact import _launch_wp, dc_assemble_coarse_stencils_kernel

            _launch_wp(
                dc_assemble_coarse_stencils_kernel,
                int(solver.st_nodes.shape[0]),
                [
                    solver.st_nodes.contiguous(),
                    solver.st_weights.contiguous(),
                    solver.st_k33.contiguous(),
                    solver.b_i.contiguous(),
                    f2c.contiguous(),
                    int(solver.st_nodes.shape[1]),
                    c_cnt,
                    a_blk,
                ],
                dev,
            )
        else:
            b_st = solver.b_i[solver.st_nodes]
            u_st = solver.st_weights[:, :, None, None] * b_st
            v_st = torch.einsum("mab,msbc->msac", solver.st_k33, u_st)
            g_st = torch.einsum("msac,mtad->mstcd", u_st, v_st)
            c_st = f2c[solver.st_nodes]
            a_blk.index_add_(0, (c_st[:, :, None] * c_cnt + c_st[:, None, :]).reshape(-1), g_st.reshape(-1, 6, 6))
    if has_dyn_edges and solver.e_u is not None and solver.e_v is not None and solver.e_k33 is not None:
        bu, bv = solver.b_i[solver.e_u], solver.b_i[solver.e_v]
        cu, cv = f2c[solver.e_u], f2c[solver.e_v]
        kbu, kbv = torch.bmm(solver.e_k33, bu), torch.bmm(solver.e_k33, bv)
        a_blk.index_add_(0, cu * c_cnt + cu, torch.bmm(bu.transpose(-1, -2), kbu))
        a_blk.index_add_(0, cv * c_cnt + cv, torch.bmm(bv.transpose(-1, -2), kbv))
        cross_e = -torch.bmm(bu.transpose(-1, -2), kbv)
        a_blk.index_add_(0, cu * c_cnt + cv, cross_e)
        a_blk.index_add_(0, cv * c_cnt + cu, cross_e.transpose(-1, -2))
    if has_abd_pairs and solver.abd_pair_nodes is not None and solver.abd_pair_h24 is not None:
        m_p = int(solver.abd_pair_nodes.shape[0])
        b_p = solver.b_i[solver.abd_pair_nodes]
        ba, bb = b_p[:, :4].reshape(m_p, 12, 6), b_p[:, 4:].reshape(m_p, 12, 6)
        ca, cb = f2c[solver.abd_pair_nodes[:, 0]], f2c[solver.abd_pair_nodes[:, 4]]
        haa, hab = solver.abd_pair_h24[:, :12, :12], solver.abd_pair_h24[:, :12, 12:]
        hba, hbb = solver.abd_pair_h24[:, 12:, :12], solver.abd_pair_h24[:, 12:, 12:]
        a_blk.index_add_(0, ca * c_cnt + ca, torch.bmm(ba.transpose(-1, -2), torch.bmm(haa, ba)))
        a_blk.index_add_(0, cb * c_cnt + cb, torch.bmm(bb.transpose(-1, -2), torch.bmm(hbb, bb)))
        a_blk.index_add_(0, ca * c_cnt + cb, torch.bmm(ba.transpose(-1, -2), torch.bmm(hab, bb)))
        a_blk.index_add_(0, cb * c_cnt + ca, torch.bmm(bb.transpose(-1, -2), torch.bmm(hba, ba)))

    ac = a_blk.reshape(c_cnt, c_cnt, 6, 6).permute(0, 2, 1, 3).reshape(6 * c_cnt, 6 * c_cnt)
    ac = 0.5 * (ac + ac.T)
    blk_tr = (ac.diagonal().reshape(2 * c_cnt, 3).abs().sum(dim=-1, keepdim=True) / 3.0).clamp_min(1e-12)
    reg_ac = (1e-6 * blk_tr).clamp_min(1e-8).expand(-1, 3).reshape(6 * c_cnt)
    ac.diagonal().add_(reg_ac)
    l_ac, info_ac = torch.linalg.cholesky_ex(ac)
    eye_c = torch.eye(6 * c_cnt, dtype=torch.float64, device=dev)
    solver.l_ac = torch.where(info_ac != 0, eye_c, l_ac)
    solver.l_ac_inv = torch.cholesky_solve(eye_c, solver.l_ac).contiguous()
    return ac.diagonal().reshape(c_cnt, 6).clamp_min(1e-12).clone()


@torch.no_grad()
def build_honest_amg_bundle(
    h6: torch.Tensor,
    inertia_diag: torch.Tensor,
    pinned: torch.Tensor,
    sa_state: Any,
    cand: torch.Tensor,
    contact_pack: DynamicContactPack | None,
    *,
    contact_mult: float = 50.0,
) -> HonestAMGBundle:
    """Build an honest 2-level 6-DOF DynamicContactSAAMGSolver with differentiable smoother caches."""
    topo: ExactCliqueTopology = sa_state.topo
    ref_axes = sa_state.prev_axes
    if topo.num_cliques > 0:
        x_l = cand.detach().double()
        q0_l = x_l[topo.clique_nodes[:, 0]]
        ax_list = [
            (x_l[topo.clique_nodes[:, k + 1]] - q0_l)
            / (x_l[topo.clique_nodes[:, k + 1]] - q0_l).norm(dim=-1, keepdim=True).clamp_min(1e-12)
            for k in range(3)
        ]
        ref_axes = torch.stack(ax_list, dim=1)

    cand_f32 = cand.detach().float()
    surr = build_dynamic_contact_surrogate(
        h6.detach().float(),
        sa_state.k_rest_tr,
        inertia_diag,
        topo,
        ref_axes,
        contact_pack=contact_pack,
        contact_mult=float(contact_mult),
        live_positions=cand_f32,
        step_in_frame=sa_state.step_in_frame,
    )
    solver = DynamicContactSAAMGSolver(
        inertia_diag,
        pinned,
        topo,
        surr,
        live_positions=cand_f32,
        enable_stiff_contact_reagg=True,
        reagg_strength_thresh=0.25,
    )
    ac_diag_6 = populate_iterative_2level_fields(
        solver,
        live_positions=cand_f32,
        enable_stiff_contact_reagg=True,
        reagg_strength_thresh=0.25,
    )

    abd_inv12: torch.Tensor | None = None
    if solver.abd_l12 is not None and topo.num_cliques > 0:
        eye12 = torch.eye(12, dtype=torch.float64, device=solver.dev)[None].expand_as(solver.abd_l12)
        abd_inv12 = torch.cholesky_solve(eye12, solver.abd_l12).contiguous()

    has_st = solver.st_nodes is not None and int(solver.st_nodes.shape[0]) > 0
    p_max = int(surr.get("max_blocks_per_stencil", 4)) if has_st else 2
    omega_max = 1.9 / float(p_max)

    contact_active = bool(surr["contact_active"].item())
    has_dyn_contact = contact_pack is not None and (
        has_st
        or (surr["e_u"] is not None and int(surr["e_u"].shape[0]) > 0)
        or (surr["abd_extra_h12"] is not None)
    )
    return HonestAMGBundle(
        solver=solver,
        surrogate=surr,
        abd_inv12=abd_inv12,
        ac_diag_6=ac_diag_6,
        p_max=p_max,
        omega_max=omega_max,
        contact_active=contact_active,
        has_dyn_contact=has_dyn_contact,
    )


def block_smooth_differentiable(bundle: HonestAMGBundle, r: torch.Tensor) -> torch.Tensor:
    """Apply symmetric SPD block-diagonal inverse ``D_blk^{-1}`` to ``r (N, 3)`` float64 (differentiable)."""
    solver = bundle.solver
    out = torch.bmm(solver.d_v_inv, r.unsqueeze(-1)).squeeze(-1)
    if solver.abd_chain_inv is not None and solver.abd_chain_nodes_flat is not None:
        nf = solver.abd_chain_nodes_flat
        dim_c = int(solver.abd_chain_inv.shape[0])
        rc = r[nf].reshape(dim_c)
        xc = (solver.abd_chain_inv @ rc).reshape(dim_c // 3, 3)
        out = out.index_copy(0, nf, xc)
    elif bundle.abd_inv12 is not None and solver.topo.num_cliques > 0:
        b_clq = solver.topo.num_cliques
        rc = r[solver.topo.clique_nodes].reshape(b_clq, 12, 1)
        xc = torch.bmm(bundle.abd_inv12, rc).reshape(b_clq * 4, 3)
        out = out.index_copy(0, solver.topo.clique_nodes.reshape(-1), xc)
    return out.masked_fill(~solver.free_m, 0.0)


def apply_learned_spd_vcycle(
    bundle: HonestAMGBundle,
    rhs: torch.Tensor,
    *,
    omega_v: torch.Tensor | None = None,
    s_c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply 1 single provably-SPD symmetric 2-level 6-DOF V-cycle ``M_theta @ rhs`` (0 inner PCG).

    Mathematical Guarantee:
      Let ``S_theta(v) = D_omega^{1/2} D_blk^{-1} D_omega^{1/2} v`` with ``0 < omega_i <= 1.9 / p_max``,
      and ``C_theta = P (D_c^{1/2} A_c^{-1} D_c^{1/2}) P^T`` with ``D_c = diag(s_c) > 0``.
      Then pre-smooth -> coarse-solve -> post-smooth equals:
          ``M_theta = S_theta (2 I - A S_theta) + (I - S_theta A) C_theta (I - A S_theta)``
      which is strictly symmetric, strictly SPD, O(3)-equivariant when ``s_c[c] = (s_{c,t} I_3, s_{c,r} I_3)``,
      identical to the classical V-cycle when ``omega_v == smooth_omega`` and ``s_c == 1``, and differentiable.
    """
    solver = bundle.solver
    r = rhs.to(dtype=torch.float64).masked_fill(~solver.free_m, 0.0)

    if omega_v is not None:
        w_s = omega_v.to(dtype=torch.float64).clamp(min=1e-4, max=bundle.omega_max).sqrt()[:, None]

        def _smooth(v: torch.Tensor) -> torch.Tensor:
            return (w_s * block_smooth_differentiable(bundle, w_s * v)).masked_fill(~solver.free_m, 0.0)
    else:
        om = float(solver.smooth_omega)

        def _smooth(v: torch.Tensor) -> torch.Tensor:
            return (om * block_smooth_differentiable(bundle, v)).masked_fill(~solver.free_m, 0.0)

    # 1. Pre-smooth
    x0 = _smooth(r)
    # 2. Residual & 6-DOF restriction
    ax0 = solver.spmv_batched(x0.unsqueeze(-1)).squeeze(-1)
    res1 = r - ax0
    assert solver.b_i_t is not None and solver.b_i is not None and solver.f2c is not None
    r_loc = torch.bmm(solver.b_i_t, res1.unsqueeze(-1)).squeeze(-1)
    rc = torch.zeros((solver.c_cnt, 6), dtype=torch.float64, device=solver.dev)
    rc = rc.index_add(0, solver.f2c, r_loc)

    # 3. Coupled 6-DOF coarse SPD solve: D_c^{1/2} A_c^{-1} D_c^{1/2} rc
    l_ac_inv = solver.l_ac_inv
    assert l_ac_inv is not None
    if s_c is not None:
        sc_s = s_c.to(dtype=torch.float64).clamp(min=1e-3, max=16.0).sqrt()
        rc_mod = (sc_s * rc).reshape(6 * solver.c_cnt)
        ec = sc_s * (l_ac_inv @ rc_mod).reshape(solver.c_cnt, 6)
    else:
        ec = (l_ac_inv @ rc.reshape(6 * solver.c_cnt)).reshape(solver.c_cnt, 6)

    # 4. Prolongation
    dx_c = torch.bmm(solver.b_i, ec[solver.f2c].unsqueeze(-1)).squeeze(-1)
    x1 = (x0 + dx_c).masked_fill(~solver.free_m, 0.0)

    # 5. Post-smooth
    ax1 = solver.spmv_batched(x1.unsqueeze(-1)).squeeze(-1)
    res2 = r - ax1
    x2 = (x1 + _smooth(res2)).masked_fill(~solver.free_m, 0.0)
    return x2


@torch.no_grad()
def solve_pcg_batched(
    solver: DynamicContactSAAMGSolver,
    rhs: torch.Tensor,
    *,
    n_cg: int = 3,
) -> torch.Tensor:
    """Fast honest 2-level 6-DOF PCG (``n_cg`` iters) reusing already-built ``solver`` (0 extra AMG builds)."""
    b_clean = rhs.double().masked_fill(~solver.free_m[:, :, None], 0.0)
    if solver.dev.type == "cuda":
        return solver._solve_batched_warp(b_clean, n_cg=int(n_cg))
    return solver.solve_batched(b_clean, n_cg=int(n_cg))


@torch.no_grad()
def solve_tier1_pcg(
    bundle: HonestAMGBundle,
    g_f64: torch.Tensor,
    secant_s: list[torch.Tensor],
    secant_y: list[torch.Tensor],
    *,
    n_cg: int = 3,
    init_step: float = 0.65,
) -> tuple[torch.Tensor, int, int]:
    """On-demand Tier-1 L-BFGS + DynamicContactSAAMG PCG (``n_cg=3``, 0 extra AMG builds).

    Returns ``(p_tier1 [N, 3] float64, pcg_iters, pcg_col_iters)``.
    """
    solver = bundle.solver
    dev = solver.dev
    free_m = solver.free_m
    g_c = g_f64.detach().double().masked_fill(~free_m, 0.0)

    d_tr = ((solver.d_v[:, 0, 0].abs() + solver.d_v[:, 1, 1].abs() + solver.d_v[:, 2, 2].abs()) / 3.0).clamp_min(1e-12)
    free_1d = free_m[:, 0]
    sec_limited = False
    if bool(free_1d.any()):
        ratio = float((d_tr[free_1d].amax() / d_tr[free_1d].amin().clamp_min(1e-12)).item())
        sec_limited = ratio > 1e7

    m = min(len(secant_s), len(secant_y))
    if m > 0 and not sec_limited:
        q = g_c.clone()
        rhos: list[torch.Tensor] = []
        for s_j, y_j in zip(secant_s[:m], secant_y[:m]):
            sy = (s_j * y_j).sum()
            if float(sy.item()) > 1e-24:
                rhos.append(1.0 / sy.clamp_min(1e-24))
            else:
                rhos.append(torch.zeros((), dtype=torch.float64, device=dev))
        alphas: list[torch.Tensor] = [torch.zeros((), dtype=torch.float64, device=dev)] * m
        for i in range(m - 1, -1, -1):
            a_i = rhos[i] * (secant_s[i] * q).sum()
            alphas[i] = a_i
            q = q - a_i * secant_y[i]

        y_last = secant_y[m - 1]
        s_last = secant_s[m - 1]
        rhs_2 = torch.stack((q, y_last), dim=-1)
        sol_2 = solve_pcg_batched(solver, rhs_2, n_cg=n_cg)
        pcg_iters = int(n_cg)
        pcg_col_iters = 2 * int(n_cg)

        r0 = sol_2[:, :, 0]
        hy_last = sol_2[:, :, 1]
        yhy = float((y_last * hy_last).sum().item())
        sy_last = float((s_last * y_last).sum().item())
        gamma_max = 1.0 if bundle.has_dyn_contact else 0.75
        if yhy > 1e-24 and sy_last > 1e-24:
            gamma = min(max(sy_last / yhy, 0.15), gamma_max)
        else:
            gamma = init_step

        r_vec = gamma * r0
        for i in range(m):
            b_i = rhos[i] * (secant_y[i] * r_vec).sum()
            r_vec = r_vec + secant_s[i] * (alphas[i] - b_i)
        p_t1 = -r_vec
    else:
        sol_1 = solve_pcg_batched(solver, g_c.unsqueeze(-1), n_cg=n_cg)[:, :, 0]
        pcg_iters = int(n_cg)
        pcg_col_iters = int(n_cg)
        gamma = 1.0 if bundle.has_dyn_contact else init_step
        p_t1 = -gamma * sol_1

    if float((p_t1 * g_c).sum().item()) >= 0.0:
        p_t1 = -init_step * torch.bmm(solver.d_v_inv, g_c.unsqueeze(-1)).squeeze(-1)

    return p_t1.masked_fill(~free_m, 0.0), pcg_iters, pcg_col_iters


__all__ = [
    "HonestAMGBundle",
    "apply_learned_spd_vcycle",
    "block_smooth_differentiable",
    "build_honest_amg_bundle",
    "populate_iterative_2level_fields",
    "solve_pcg_batched",
    "solve_tier1_pcg",
]
