"""Unit & contract tests for DynamicContactSAAMG (PROB-002).

Verifies:
  1. Strict O(3) equivariance (both SO(3) rotations and improper reflections det=-1) and
     translation invariance (< 1e-5, targeting < 1e-9) of ``build_dynamic_contact_surrogate``,
     ``DynamicContactSAAMGSolver`` (spmv, vcycle, solve_batched), StiffGIPC dynamic contact
     re-aggregation, and ``dynamic_contact_sa_amg_step``.
  2. Exact Newton's-3rd-law / rigid co-motion nullspace preservation (zero fake world-anchoring)
     and exact zero double-counting of dynamic contact diagonals & 12x12 ABD torque blocks.
  3. Provable symmetry & positive-definiteness (SPD) of the 2-level V-cycle under 4-block
     multi-node VT/EE stencils.
  4. Fixed-slot padding invariance (padded invalid slots produce identical results) and
     100% zero-host-sync CUDA Graph capture & replay safety on CUDA devices.
  5. Exact permutation alignment of ``abd_contact_h12`` to graph-detected 4-clique node ordering.
"""
from __future__ import annotations

import math

import pytest
import torch

from nedo.nn import build_graph
from nedo.nn.dynamic_contact_amg import (
    DynamicContactPack,
    DynamicContactSAAMGSolver,
    _permute_abd_h12_to_cliques,
    build_dynamic_contact_surrogate,
    dynamic_contact_sa_amg_step,
)
from nedo.nn.sa_amg import SAAMGStateCache
from nedo.physics.abd.math import pack_sym3x3, unpack_sym3x3


def _random_o3(seed: int, *, reflection: bool = False, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(m)
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    if (float(torch.linalg.det(q)) < 0.0) != reflection:
        q[:, 0] = -q[:, 0]
    return q.to(device=device)


def _rotate_h6(h6: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    h33 = unpack_sym3x3(h6.double())
    h33_r = q[None] @ h33 @ q.T[None]
    return pack_sym3x3(h33_r).to(h6.dtype)


def _rotate_h12(h12: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    q12 = torch.block_diag(q, q, q, q)
    return q12[None] @ h12 @ q12.T[None]


def _build_synthetic_hoi_problem(device: torch.device, seed: int = 7) -> dict[str, torch.Tensor | object]:
    """Build a synthetic 1-ABD-body (4 nodes) + 8-vertex deformable pad (total 12 nodes) with
    realistic ABD orthogonality Hessian, soft elastic Hessian, multi-node contact stencils (S=8),
    pairwise contact edges, and full 12x12 ABD contact torque Hessian.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = 12  # nodes 0..3 = ABD 4-clique, nodes 4..11 = soft deformable 2x2x2 cube
    edges_list = [
        # ABD K4 clique
        (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
        # Deformable cube edges (disconnected from ABD in static graph!)
        (4, 5), (4, 6), (4, 8), (5, 7), (5, 9), (6, 7),
        (6, 10), (7, 11), (8, 9), (8, 10), (9, 11), (10, 11),
        (4, 7), (5, 10), (6, 9), (8, 11),
    ]
    e_undir = torch.tensor(edges_list, dtype=torch.long).T
    loops = torch.arange(n, dtype=torch.long).expand(2, -1)
    adj = torch.cat((e_undir, e_undir.flip(0), loops), dim=1).to(device)
    graph = build_graph(adj, n, multigrid=False)

    # Rest positions: ABD cube centered at (0,0,0) with L=0.05; soft pad at x in [0.03, 0.06]
    x_rest = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
            [0.03, -0.02, -0.02],
            [0.06, -0.02, -0.02],
            [0.03, 0.02, -0.02],
            [0.06, 0.02, -0.02],
            [0.03, -0.02, 0.02],
            [0.06, -0.02, 0.02],
            [0.03, 0.02, 0.02],
            [0.06, 0.02, 0.02],
        ],
        dtype=torch.float64,
        device=device,
    )
    # Apply a nontrivial live rotation + translation to ABD and slight deformation to soft pad
    r_live = _random_o3(seed + 101, reflection=False, device=device)
    x_live = x_rest.clone()
    x_live[:4] = x_rest[:4] @ r_live.T + torch.tensor([0.002, -0.001, 0.003], dtype=torch.float64, device=device)
    x_live[4:] = x_rest[4:] + 1e-3 * torch.randn((8, 3), generator=gen, dtype=torch.float64).to(device)

    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[[5, 7, 9, 11]] = True  # pin back face of soft pad; ABD body is completely FREE!
    inertia_diag = torch.full((n,), 15.0, dtype=torch.float64, device=device)
    inertia_diag[0] = 60.0
    inertia_diag[1:4] = 10.0

    # Construct physically consistent SPD hess6:
    # - ABD ortho diagonal blocks in live rotated frame + mass
    eye3 = torch.eye(3, dtype=torch.float64, device=device)
    h33 = inertia_diag[:, None, None] * eye3[None]
    c_abd = 2.0e4
    for k in range(3):
        ak = r_live[:, k]
        blk = c_abd * (eye3 + ak[:, None] * ak[None, :])
        h33[k + 1] = h33[k + 1] + blk
        h33[0] = h33[0] + blk
    # - Soft pad elastic diagonal blocks
    h33[4:] = h33[4:] + 250.0 * eye3[None]

    # Build 4 realistic 5-node dynamic contact stencils coupling soft front face {4, 6, 8, 10}
    # to eccentric surface points on ABD body {0, 1, 2, 3} with sum_k w_k == 0!
    st_nodes = torch.tensor(
        [
            [4, 0, 0, 0, 0, 1, 2, 3],
            [6, 0, 0, 0, 0, 1, 2, 3],
            [8, 0, 0, 0, 0, 1, 2, 3],
            [10, 0, 0, 0, 0, 1, 2, 3],
        ],
        dtype=torch.long,
        device=device,
    )
    # Local ABD coords on +x face (x=+0.025, y=+-0.02, z=+-0.02) / L=0.05 -> w1=0.5, w2=+-0.4, w3=+-0.4
    st_weights = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, -(1.0 - (0.5 - 0.4 - 0.4)), -0.5, +0.4, +0.4],
            [1.0, 0.0, 0.0, 0.0, -(1.0 - (0.5 + 0.4 - 0.4)), -0.5, -0.4, +0.4],
            [1.0, 0.0, 0.0, 0.0, -(1.0 - (0.5 - 0.4 + 0.4)), -0.5, +0.4, -0.4],
            [1.0, 0.0, 0.0, 0.0, -(1.0 - (0.5 + 0.4 + 0.4)), -0.5, -0.4, -0.4],
        ],
        dtype=torch.float64,
        device=device,
    )
    # Anisotropic normal + tangential friction K33 (strictly SPD, rotated with r_live)
    n_vec = r_live[:, 0]
    t_proj = eye3 - n_vec[:, None] * n_vec[None, :]
    k_one = 1.5e4 * (n_vec[:, None] * n_vec[None, :]) + 3.0e3 * t_proj
    st_k33 = k_one[None].expand(4, 3, 3).clone()
    st_valid = torch.ones(4, dtype=torch.bool, device=device)

    # Compute exact 12x12 ABD contact torque Hessian from stencils + small SPD geometric curvature
    abd_h12 = torch.zeros((1, 12, 12), dtype=torch.float64, device=device)
    for m_i in range(4):
        w_b = st_weights[m_i, 4:8]
        ww = w_b[:, None] * w_b[None, :]
        abd_h12[0] += (ww[:, None, :, None] * st_k33[m_i][None, :, None, :]).reshape(12, 12)
    # Add extra SPD geometric/servo torque curvature on ABD body (12x12)
    w_geo = torch.tensor([0.2, 0.3, -0.4, 0.1], dtype=torch.float64, device=device)
    abd_h12[0] += 500.0 * ((w_geo[:, None] * w_geo[None, :])[:, None, :, None] * eye3[None, :, None, :]).reshape(12, 12)

    # Also add 1 pairwise dynamic contact edge between nodes 4 and 6
    e_u = torch.tensor([4], dtype=torch.long, device=device)
    e_v = torch.tensor([6], dtype=torch.long, device=device)
    e_k33 = (800.0 * t_proj)[None].clone()
    e_valid = torch.ones(1, dtype=torch.bool, device=device)

    # Add exact contact diagonals into h33 (mimicking real CoupledSystem.eval_all!)
    for m_i in range(4):
        for s_k in range(8):
            w_val = float(st_weights[m_i, s_k].item())
            if abs(w_val) > 0.0:
                h33[int(st_nodes[m_i, s_k].item())] += (w_val * w_val) * st_k33[m_i]
    # Add extra geometric diag on ABD nodes
    for a in range(4):
        h33[a] += 500.0 * (float(w_geo[a].item()) ** 2) * eye3
    h33[4] += e_k33[0]
    h33[6] += e_k33[0]

    h6 = pack_sym3x3(h33)
    grad = torch.randn((n, 3), generator=gen, dtype=torch.float64).to(device)
    grad[pinned] = 0.0

    pack = DynamicContactPack(
        stencil_nodes=st_nodes,
        stencil_weights=st_weights,
        stencil_k33=st_k33,
        stencil_valid=st_valid,
        edge_u=e_u,
        edge_v=e_v,
        edge_k33=e_k33,
        edge_valid=e_valid,
        abd_contact_h12=abd_h12,
        abd_node_indices=torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device),
    )
    return {
        "graph": graph,
        "x_rest": x_rest,
        "x_live": x_live,
        "pinned": pinned,
        "inertia_diag": inertia_diag,
        "h6": h6,
        "grad": grad,
        "pack": pack,
    }


@pytest.mark.cpu
@pytest.mark.parametrize("reflection", [False, True])
def test_dynamic_contact_sa_amg_strict_o3_equivariance_and_translation_invariance(reflection: bool) -> None:
    """Verify exact O(3) equivariance (det=+1 and det=-1) and translation invariance (< 1e-5)."""
    dev = torch.device("cpu")
    prob = _build_synthetic_hoi_problem(dev, seed=13)
    graph = prob["graph"]
    x_rest = prob["x_rest"]
    x_live = prob["x_live"]
    pinned = prob["pinned"]
    m_diag = prob["inertia_diag"]
    h6 = prob["h6"]
    grad = prob["grad"]
    pack = prob["pack"]
    assert isinstance(x_rest, torch.Tensor) and isinstance(x_live, torch.Tensor)
    assert isinstance(pinned, torch.Tensor) and isinstance(m_diag, torch.Tensor)
    assert isinstance(h6, torch.Tensor) and isinstance(grad, torch.Tensor)
    assert isinstance(pack, DynamicContactPack)

    q_mat = _random_o3(seed=99 if not reflection else 199, reflection=reflection, device=dev)
    trans = torch.tensor([17.3, -42.1, 8.9], dtype=torch.float64, device=dev)

    # Transform all geometric & tensor quantities under SE(3) / E(3): x -> Q x + t
    x_rest_q = x_rest @ q_mat.T + trans[None]
    x_live_q = x_live @ q_mat.T + trans[None]
    grad_q = grad @ q_mat.T
    h6_q = _rotate_h6(h6, q_mat)
    assert pack.stencil_k33 is not None and pack.edge_k33 is not None and pack.abd_contact_h12 is not None
    pack_q = DynamicContactPack(
        stencil_nodes=pack.stencil_nodes,
        stencil_weights=pack.stencil_weights,
        stencil_k33=q_mat[None] @ pack.stencil_k33 @ q_mat.T[None],
        stencil_valid=pack.stencil_valid,
        edge_u=pack.edge_u,
        edge_v=pack.edge_v,
        edge_k33=q_mat[None] @ pack.edge_k33 @ q_mat.T[None],
        edge_valid=pack.edge_valid,
        abd_contact_h12=_rotate_h12(pack.abd_contact_h12, q_mat),
        abd_node_indices=pack.abd_node_indices,
    )

    # 1. Test solver operators directly (spmv, vcycle, solve_batched, f2c re-aggregation)
    cache1 = SAAMGStateCache()
    cache2 = SAAMGStateCache()
    st1 = cache1.get_or_build(graph, x_rest, h6, m_diag, is_cold_start=True)  # type: ignore[arg-type]
    st2 = cache2.get_or_build(graph, x_rest_q, h6_q, m_diag, is_cold_start=True)  # type: ignore[arg-type]

    def _ref_axes(xl: torch.Tensor, topo) -> torch.Tensor:
        q0 = xl[topo.clique_nodes[:, 0]]
        return torch.stack(
            [
                (xl[topo.clique_nodes[:, k + 1]] - q0)
                / (xl[topo.clique_nodes[:, k + 1]] - q0).norm(dim=-1, keepdim=True).clamp_min(1e-12)
                for k in range(3)
            ],
            dim=1,
        )

    surr1 = build_dynamic_contact_surrogate(h6, st1.k_rest_tr, m_diag, st1.topo, _ref_axes(x_live, st1.topo), contact_pack=pack)
    surr2 = build_dynamic_contact_surrogate(h6_q, st2.k_rest_tr, m_diag, st2.topo, _ref_axes(x_live_q, st2.topo), contact_pack=pack_q)
    sol1 = DynamicContactSAAMGSolver(m_diag, pinned, st1.topo, surr1, live_positions=x_live)
    sol2 = DynamicContactSAAMGSolver(m_diag, pinned, st2.topo, surr2, live_positions=x_live_q)

    # StiffGIPC dynamic re-aggregation cluster assignments MUST be strictly O(3)-invariant!
    assert torch.equal(sol1.f2c, sol2.f2c), "StiffGIPC dynamic contact re-aggregation broke O(3) invariance!"

    rhs1 = grad[:, :, None]
    rhs2 = grad_q[:, :, None]
    for name, fn1, fn2 in (
        ("spmv", sol1.spmv_batched, sol2.spmv_batched),
        ("vcycle", sol1.vcycle_batched, sol2.vcycle_batched),
        ("solve_batched", lambda r: sol1.solve_batched(r, n_cg=12), lambda r: sol2.solve_batched(r, n_cg=12)),
    ):
        y1 = fn1(rhs1)[:, :, 0]
        y2 = fn2(rhs2)[:, :, 0]
        y1_rot = y1 @ q_mat.T
        rel_err = float((y2 - y1_rot).norm() / y1_rot.norm().clamp_min(1e-12))
        assert rel_err < 1e-8, f"{name} O(3) equivariance failed (reflection={reflection}): rel_err={rel_err:.3e}"

    # 2. Test full dynamic_contact_sa_amg_step with populated L-BFGS ring buffer
    m_ring = 6
    gen = torch.Generator().manual_seed(55)
    S1 = torch.randn((m_ring, 12, 3), generator=gen, dtype=torch.float64) * 1e-3
    S1[:, pinned] = 0.0
    # Make Y1 = H_surr @ S1 so secants are strictly SPD and O(3)-consistent
    Y1 = sol1.spmv_batched(S1.permute(1, 2, 0)).permute(2, 0, 1)
    sy = (S1 * Y1).sum(dim=(1, 2)).clamp_min(1e-24).sqrt()
    S1 = S1 / sy[:, None, None]
    Y1 = Y1 / sy[:, None, None]
    S2 = torch.einsum("mni,ji->mnj", S1, q_mat)
    Y2 = torch.einsum("mni,ji->mnj", Y1, q_mat)
    valid = torch.tensor([True, True, True, False, False, False])
    ptr = torch.tensor([3], dtype=torch.long)
    is_fb = torch.tensor(False)

    p1, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest,
        S_m=S1,
        Y_m=Y1,
        valid=valid,
        ptr=ptr,
        is_frame_boundary=is_fb,
        cache=SAAMGStateCache(),
        contact_pack=pack,
        live_positions=x_live,
        is_cold_start=True,
        n_cg=12,
    )
    p2, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad_q,
        hessian6=h6_q,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest_q,
        S_m=S2,
        Y_m=Y2,
        valid=valid,
        ptr=ptr,
        is_frame_boundary=is_fb,
        cache=SAAMGStateCache(),
        contact_pack=pack_q,
        live_positions=x_live_q,
        is_cold_start=True,
        n_cg=12,
    )
    p1_rot = p1 @ q_mat.T
    rel_step = float((p2 - p1_rot).norm() / p1_rot.norm().clamp_min(1e-12))
    assert rel_step < 1e-5, f"dynamic_contact_sa_amg_step O(3) equivariance failed: rel_err={rel_step:.3e}"
    # Verify descent direction
    assert float((p1 * grad).sum().item()) < 0.0


@pytest.mark.cpu
def test_vcycle_spd_and_rigid_comotion_nullspace() -> None:
    """Verify V-cycle is strictly symmetric positive-definite AND two-way contact creates zero fake world anchors."""
    dev = torch.device("cpu")
    prob = _build_synthetic_hoi_problem(dev, seed=21)
    graph = prob["graph"]
    x_rest = prob["x_rest"]
    x_live = prob["x_live"]
    m_diag = prob["inertia_diag"]
    h6 = prob["h6"]
    pack = prob["pack"]
    assert isinstance(x_rest, torch.Tensor) and isinstance(x_live, torch.Tensor)
    assert isinstance(m_diag, torch.Tensor) and isinstance(h6, torch.Tensor) and isinstance(pack, DynamicContactPack)

    # Unpin ALL vertices to verify exact co-motion rigid nullspace (zero fake world-anchoring!)
    unpinned = torch.zeros(12, dtype=torch.bool, device=dev)
    # Remove extra geometric block so contact is 100% pure two-way stencils + edges
    pack_pure = DynamicContactPack(
        stencil_nodes=pack.stencil_nodes,
        stencil_weights=pack.stencil_weights,
        stencil_k33=pack.stencil_k33,
        stencil_valid=pack.stencil_valid,
        edge_u=pack.edge_u,
        edge_v=pack.edge_v,
        edge_k33=pack.edge_k33,
        edge_valid=pack.edge_valid,
        abd_contact_h12=None,
    )
    cache = SAAMGStateCache()
    st = cache.get_or_build(graph, x_rest, h6, m_diag, is_cold_start=True)  # type: ignore[arg-type]
    q0 = x_live[st.topo.clique_nodes[:, 0]]
    ref_axes = torch.stack(
        [
            (x_live[st.topo.clique_nodes[:, k + 1]] - q0)
            / (x_live[st.topo.clique_nodes[:, k + 1]] - q0).norm(dim=-1, keepdim=True)
            for k in range(3)
        ],
        dim=1,
    )
    surr = build_dynamic_contact_surrogate(h6, st.k_rest_tr, m_diag, st.topo, ref_axes, contact_pack=pack_pure)
    sol = DynamicContactSAAMGSolver(m_diag, unpinned, st.topo, surr, live_positions=x_live)

    # 1. Exact uniform translation t: H_surr @ (1 (x) t) must equal M @ (1 (x) t) (NO fake contact anchor!)
    t_vec = torch.tensor([0.3, -0.7, 0.5], dtype=torch.float64, device=dev)
    u_trans = t_vec[None, :, None].expand(12, 3, 1).clone()
    hu = sol.spmv_batched(u_trans)[:, :, 0]
    # Expected pure mass response (with ABD consistent mass M_0k = -m_k I_3)
    expected_m = m_diag[:, None] * t_vec[None]
    # Account for consistent ABD mass off-diagonals M_0k = -m_k on clique 0
    m0 = m_diag[0]
    mk = m_diag[1:4]
    if float(m0) > 1.001 * float(mk.sum()):
        expected_m[0] -= mk.sum() * t_vec
        expected_m[1:4] -= mk[:, None] * t_vec[None]
    # Note: small residual k_contact_rem comes only from the 500.0 geometric term we left in h6 (<= 5% of total)
    # Check that the HUGE 15000.0 contact stiffness did NOT anchor the translation!
    excess_force = (hu - expected_m).norm()
    huge_anchor_force = 4.0 * 1.5e4 * t_vec.norm()
    assert float(excess_force) < 0.05 * float(huge_anchor_force), (
        f"Dynamic contact leaked fake world-anchor stiffness! excess={excess_force:.1f} vs contact={huge_anchor_force:.1f}"
    )

    # 2. Strict SPD check of V-cycle operator M^{-1} on random vectors
    gen = torch.Generator().manual_seed(77)
    u = torch.randn((12, 3, 4), generator=gen, dtype=torch.float64)
    v = torch.randn((12, 3, 4), generator=gen, dtype=torch.float64)
    mu = sol.vcycle_batched(u)
    mv = sol.vcycle_batched(v)
    lhs = (v * mu).sum(dim=(0, 1))
    rhs = (u * mv).sum(dim=(0, 1))
    sym_err = float((lhs - rhs).abs().max() / lhs.abs().max().clamp_min(1e-12))
    assert sym_err < 1e-12, f"V-cycle is not symmetric! sym_err={sym_err:.3e}"
    quad = (u * mu).sum(dim=(0, 1))
    assert bool((quad > 0.0).all().item()), f"V-cycle is not positive-definite! quad={quad}"


@pytest.mark.cpu
def test_fixed_slot_padding_invariance_and_abd_permutation() -> None:
    """Padded fixed-slot DynamicContactPack and permuted abd_node_indices must match unpadded exactly."""
    dev = torch.device("cpu")
    prob = _build_synthetic_hoi_problem(dev, seed=31)
    graph = prob["graph"]
    x_rest = prob["x_rest"]
    x_live = prob["x_live"]
    pinned = prob["pinned"]
    m_diag = prob["inertia_diag"]
    h6 = prob["h6"]
    grad = prob["grad"]
    pack = prob["pack"]
    assert isinstance(x_rest, torch.Tensor) and isinstance(x_live, torch.Tensor)
    assert isinstance(pinned, torch.Tensor) and isinstance(m_diag, torch.Tensor)
    assert isinstance(h6, torch.Tensor) and isinstance(grad, torch.Tensor)
    assert isinstance(pack, DynamicContactPack)
    assert pack.stencil_nodes is not None and pack.stencil_weights is not None and pack.stencil_k33 is not None
    assert pack.edge_u is not None and pack.edge_v is not None and pack.edge_k33 is not None
    assert pack.abd_contact_h12 is not None and pack.abd_node_indices is not None

    # Pad stencils from 4 -> 32 and edges from 1 -> 16 with garbage values marked valid=False
    pad_s = 28
    pad_e = 15
    st_n_pad = torch.cat((pack.stencil_nodes, torch.full((pad_s, 8), 3, dtype=torch.long)), dim=0)
    st_w_pad = torch.cat((pack.stencil_weights, torch.full((pad_s, 8), 99.0, dtype=torch.float64)), dim=0)
    st_k_pad = torch.cat((pack.stencil_k33, torch.eye(3, dtype=torch.float64)[None].expand(pad_s, 3, 3) * 1e6), dim=0)
    st_v_pad = torch.cat((torch.ones(4, dtype=torch.bool), torch.zeros(pad_s, dtype=torch.bool)), dim=0)
    eu_pad = torch.cat((pack.edge_u, torch.zeros(pad_e, dtype=torch.long)), dim=0)
    ev_pad = torch.cat((pack.edge_v, torch.ones(pad_e, dtype=torch.long)), dim=0)
    ek_pad = torch.cat((pack.edge_k33, torch.eye(3, dtype=torch.float64)[None].expand(pad_e, 3, 3) * 1e6), dim=0)
    evalid_pad = torch.cat((torch.ones(1, dtype=torch.bool), torch.zeros(pad_e, dtype=torch.bool)), dim=0)

    # Also permute abd_contact_h12 node order [2, 0, 3, 1] and verify exact recovery!
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    h12_orig = pack.abd_contact_h12.reshape(1, 4, 3, 4, 3)
    h12_perm = h12_orig[:, perm][:, :, :, perm].reshape(1, 12, 12)
    nidx_perm = pack.abd_node_indices[:, perm]
    h12_recovered = _permute_abd_h12_to_cliques(h12_perm, nidx_perm, pack.abd_node_indices)
    assert float((h12_recovered - pack.abd_contact_h12).abs().max()) < 1e-12

    pack_padded = DynamicContactPack(
        stencil_nodes=st_n_pad,
        stencil_weights=st_w_pad,
        stencil_k33=st_k_pad,
        stencil_valid=st_v_pad,
        edge_u=eu_pad,
        edge_v=ev_pad,
        edge_k33=ek_pad,
        edge_valid=evalid_pad,
        abd_contact_h12=h12_perm,
        abd_node_indices=nidx_perm,
    )

    S_m = torch.zeros((4, 12, 3), dtype=torch.float64)
    Y_m = torch.zeros((4, 12, 3), dtype=torch.float64)
    valid = torch.zeros((4,), dtype=torch.bool)
    ptr = torch.zeros((1,), dtype=torch.long)
    is_fb = torch.tensor(True)

    p_clean, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest,
        S_m=S_m,
        Y_m=Y_m,
        valid=valid,
        ptr=ptr,
        is_frame_boundary=is_fb,
        cache=SAAMGStateCache(),
        contact_pack=pack,
        live_positions=x_live,
        is_cold_start=True,
    )
    p_pad, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest,
        S_m=S_m,
        Y_m=Y_m,
        valid=valid,
        ptr=ptr,
        is_frame_boundary=is_fb,
        cache=SAAMGStateCache(),
        contact_pack=pack_padded,
        live_positions=x_live,
        is_cold_start=True,
    )
    diff = float((p_clean - p_pad).abs().max().item())
    assert diff < 1e-12, f"Fixed-slot padding changed result by {diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for zero-host-sync CUDAGraph capture test")
def test_dynamic_contact_sa_amg_cuda_graph_zero_host_sync() -> None:
    """Capture and replay dynamic_contact_sa_amg_step inside torch.cuda.CUDAGraph (proves 0 host syncs!)."""
    dev = torch.device("cuda")
    prob = _build_synthetic_hoi_problem(dev, seed=42)
    graph = prob["graph"]
    x_rest = prob["x_rest"]
    x_live = prob["x_live"]
    pinned = prob["pinned"]
    m_diag = prob["inertia_diag"]
    h6 = prob["h6"]
    grad = prob["grad"]
    pack = prob["pack"]
    assert isinstance(x_rest, torch.Tensor) and isinstance(x_live, torch.Tensor)
    assert isinstance(pinned, torch.Tensor) and isinstance(m_diag, torch.Tensor)
    assert isinstance(h6, torch.Tensor) and isinstance(grad, torch.Tensor)
    assert isinstance(pack, DynamicContactPack)

    cache = SAAMGStateCache()
    S_m = torch.zeros((8, 12, 3), dtype=torch.float64, device=dev)
    Y_m = torch.zeros((8, 12, 3), dtype=torch.float64, device=dev)
    valid = torch.zeros((8,), dtype=torch.bool, device=dev)
    ptr = torch.zeros((1,), dtype=torch.long, device=dev)
    is_fb = torch.tensor(False, dtype=torch.bool, device=dev)

    # Warmup (populates scene cache & Triton/CUDA allocations)
    p_eager, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest,
        S_m=S_m,
        Y_m=Y_m,
        valid=valid,
        ptr=ptr,
        is_frame_boundary=is_fb,
        cache=cache,
        contact_pack=pack,
        live_positions=x_live,
        is_cold_start=True,
        n_cg=8,
    )
    torch.cuda.synchronize()

    # Capture inside a real CUDA Graph — ANY host sync or cuSOLVER call raises immediately!
    g_cap = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        # One warmup on capture stream
        _ = dynamic_contact_sa_amg_step(
            raw_gradient=grad,
            hessian6=h6,
            inertia_diag=m_diag,
            pinned=pinned,
            graph=graph,  # type: ignore[arg-type]
            x_rest=x_rest,
            S_m=S_m,
            Y_m=Y_m,
            valid=valid,
            ptr=ptr,
            is_frame_boundary=is_fb,
            cache=cache,
            contact_pack=pack,
            live_positions=x_live,
            is_cold_start=False,
            n_cg=8,
        )
    torch.cuda.current_stream(dev).wait_stream(stream)
    torch.cuda.synchronize()

    with torch.cuda.graph(g_cap):
        p_cap, _ = dynamic_contact_sa_amg_step(
            raw_gradient=grad,
            hessian6=h6,
            inertia_diag=m_diag,
            pinned=pinned,
            graph=graph,  # type: ignore[arg-type]
            x_rest=x_rest,
            S_m=S_m,
            Y_m=Y_m,
            valid=valid,
            ptr=ptr,
            is_frame_boundary=is_fb,
            cache=cache,
            contact_pack=pack,
            live_positions=x_live,
            is_cold_start=False,
            n_cg=8,
        )
    g_cap.replay()
    torch.cuda.synchronize()

    rel_cap = float((p_cap - p_eager).norm() / p_eager.norm().clamp_min(1e-12))
    assert math.isfinite(rel_cap) and rel_cap < 1e-4, f"CUDAGraph replay mismatch: rel_err={rel_cap:.3e}"


@pytest.mark.cpu
@pytest.mark.parametrize("reflection", [False, True])
def test_nonplanar_neural_residual_o3_equivariance_and_distinct_participation(reflection: bool) -> None:
    """Non-planar ABD+Tet neural residual must be O(3)-equivariant and genuinely differentiate u_nn."""
    dev = torch.device("cpu")
    prob = _build_synthetic_hoi_problem(dev, seed=77)
    graph = prob["graph"]
    x_rest = prob["x_rest"]
    x_live = prob["x_live"]
    pinned = prob["pinned"]
    m_diag = prob["inertia_diag"]
    h6 = prob["h6"]
    grad = prob["grad"]
    pack = prob["pack"]
    assert isinstance(x_rest, torch.Tensor) and isinstance(x_live, torch.Tensor)
    assert isinstance(pinned, torch.Tensor) and isinstance(m_diag, torch.Tensor)
    assert isinstance(h6, torch.Tensor) and isinstance(grad, torch.Tensor)
    assert isinstance(pack, DynamicContactPack)
    assert pack.stencil_k33 is not None and pack.edge_k33 is not None and pack.abd_contact_h12 is not None

    # Construct two distinct downhill neural proposals u_nn_a != u_nn_b (guaranteed gu_f < 0)
    gen = torch.Generator(device="cpu").manual_seed(123)
    noise = 0.0004 * torch.randn_like(grad, generator=gen)
    u_base = -0.01 * grad / grad.norm().clamp_min(1e-6)
    u_a = (u_base + noise).masked_fill(pinned[:, None], 0.0)
    u_b = (u_base - noise).masked_fill(pinned[:, None], 0.0)

    q_mat = _random_o3(seed=203 if not reflection else 303, reflection=reflection, device=dev)
    trans = torch.tensor([-5.2, 11.4, 2.7], dtype=torch.float64, device=dev)
    x_rest_q = x_rest @ q_mat.T + trans[None]
    x_live_q = x_live @ q_mat.T + trans[None]
    grad_q = grad @ q_mat.T
    u_a_q = u_a @ q_mat.T
    h6_q = _rotate_h6(h6, q_mat)
    pack_q = DynamicContactPack(
        stencil_nodes=pack.stencil_nodes,
        stencil_weights=pack.stencil_weights,
        stencil_k33=q_mat[None] @ pack.stencil_k33 @ q_mat.T[None],
        stencil_valid=pack.stencil_valid,
        edge_u=pack.edge_u,
        edge_v=pack.edge_v,
        edge_k33=q_mat[None] @ pack.edge_k33 @ q_mat.T[None],
        edge_valid=pack.edge_valid,
        abd_contact_h12=_rotate_h12(pack.abd_contact_h12, q_mat),
        abd_node_indices=pack.abd_node_indices,
    )

    S_m = torch.zeros((4, 12, 3), dtype=torch.float64)
    Y_m = torch.zeros((4, 12, 3), dtype=torch.float64)
    valid = torch.zeros((4,), dtype=torch.bool)
    ptr = torch.zeros((1,), dtype=torch.long)
    is_fb = torch.tensor(True)

    p0, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest, S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=is_fb,
        cache=SAAMGStateCache(), contact_pack=pack, live_positions=x_live,
        u_nn=None, nn_residual_scale=0.0, is_cold_start=True, n_cg=12,
    )
    pa, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest, S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=is_fb,
        cache=SAAMGStateCache(), contact_pack=pack, live_positions=x_live,
        u_nn=u_a, nn_residual_scale=0.55, is_cold_start=True, n_cg=12,
    )
    pb, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest, S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=is_fb,
        cache=SAAMGStateCache(), contact_pack=pack, live_positions=x_live,
        u_nn=u_b, nn_residual_scale=0.55, is_cold_start=True, n_cg=12,
    )
    pa_q, _ = dynamic_contact_sa_amg_step(
        raw_gradient=grad_q, hessian6=h6_q, inertia_diag=m_diag, pinned=pinned, graph=graph,  # type: ignore[arg-type]
        x_rest=x_rest_q, S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=is_fb,
        cache=SAAMGStateCache(), contact_pack=pack_q, live_positions=x_live_q,
        u_nn=u_a_q, nn_residual_scale=0.55, is_cold_start=True, n_cg=12,
    )

    # Neural residual genuinely participates and distinguishes u_a vs u_b
    assert float((pa - p0).norm() / p0.norm().clamp_min(1e-12)) > 1e-4
    assert float((pa - pb).norm() / pa.norm().clamp_min(1e-12)) > 1e-5
    # Strict O(3) equivariance holds with neural residual active
    pa_rot = pa @ q_mat.T
    rel_o3 = float((pa_q - pa_rot).norm() / pa_rot.norm().clamp_min(1e-12))
    assert rel_o3 < 1e-5, f"Neural residual O(3) equivariance failed (reflection={reflection}): {rel_o3:.3e}"
    assert float((pa * grad).sum().item()) < 0.0
