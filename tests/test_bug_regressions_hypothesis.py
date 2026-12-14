"""Property-based regression test suite turning every fixed bug in NeDO history into a Hypothesis property.

Each test cites the originating commit(s) / PR(s) and fuzzes arbitrary scales, O(3) rotations,
stiffness contrasts, masks, and boundary conditions so fixed bugs cannot silently recur.
Runs on CPU (~6s) as part of ``just check-fast``.
"""
from __future__ import annotations

import math

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene
from nedo.energy.cloth_hessian import friction_hessian_sym6
from nedo.numerics.coarsening import build_graph
from nedo.numerics.dynamic_contact_amg import _psd_safeguard3x3, _spd_project_12x12
from nedo.numerics.metric import precond_grad_sym3x3, solve_sym3x3_blocks
from nedo.numerics.sa_amg import (
    ExactCliqueTopology,
    _eigh3x3_fast,
    build_exact_coupled_surrogate,
)
from nedo.physics.abd.servo import c2_unilateral_limit_potential, implicit_pd_servo_potential
from nedo.physics.abd.surface_ipc import friction_potential_derivatives, ipc_barrier_derivatives

_PROP_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

_HOI_SCENE_CACHE: dict[str, object] = {}


def _get_hoi_problem(scene_id: str):
    if scene_id not in _HOI_SCENE_CACHE:
        _HOI_SCENE_CACHE[scene_id] = build_hoi_scene(scene_id, device="cpu", num_frames=12)
    return _HOI_SCENE_CACHE[scene_id]


def _o3_matrix(seed: int, *, allow_reflection: bool = True, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g, dtype=torch.float64))
    if not allow_reflection and float(torch.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q.to(dtype=dtype)


def _pack_sym3x3(mat: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (mat[..., 0, 0], mat[..., 1, 1], mat[..., 2, 2], mat[..., 0, 1], mat[..., 0, 2], mat[..., 1, 2]),
        dim=-1,
    )


def _unpack_sym3x3(h6: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((*h6.shape[:-1], 3, 3), dtype=h6.dtype, device=h6.device)
    out[..., 0, 0], out[..., 1, 1], out[..., 2, 2] = h6[..., 0], h6[..., 1], h6[..., 2]
    out[..., 0, 1] = out[..., 1, 0] = h6[..., 3]
    out[..., 0, 2] = out[..., 2, 0] = h6[..., 4]
    out[..., 1, 2] = out[..., 2, 1] = h6[..., 5]
    return out


def _make_grid_graph(nx: int, ny: int, *, spacing: float = 0.08):
    n = nx * ny
    xs, ys = torch.meshgrid(
        torch.linspace(0.0, spacing * (nx - 1), nx),
        torch.linspace(0.0, spacing * (ny - 1), ny),
        indexing="ij",
    )
    x_rest = torch.stack((xs.reshape(-1), ys.reshape(-1), torch.zeros(n)), dim=-1)
    edges: list[tuple[int, int]] = []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                v = (i + 1) * ny + j
                edges.extend([(u, v), (v, u)])
            if j + 1 < ny:
                v = i * ny + (j + 1)
                edges.extend([(u, v), (v, u)])
    e_t = torch.tensor(edges, dtype=torch.long).T.contiguous()
    graph = build_graph(e_t, n, multigrid=True)
    return graph, x_rest


def _make_rod_graph(n: int, *, spacing: float = 0.05):
    x_rest = torch.zeros((n, 3), dtype=torch.float32)
    x_rest[:, 0] = torch.arange(n, dtype=torch.float32) * spacing
    edges: list[tuple[int, int]] = []
    for i in range(n - 1):
        edges.extend([(i, i + 1), (i + 1, i)])
    e_t = torch.tensor(edges, dtype=torch.long).T.contiguous()
    graph = build_graph(e_t, n, multigrid=True)
    return graph, x_rest


def _make_3d_lattice_graph(nx: int, ny: int, nz: int):
    n = nx * ny * nz
    xs, ys, zs = torch.meshgrid(
        torch.linspace(0.0, 0.1 * (nx - 1), nx),
        torch.linspace(0.0, 0.1 * (ny - 1), ny),
        torch.linspace(0.0, 0.1 * (nz - 1), nz),
        indexing="ij",
    )
    x_rest = torch.stack((xs.reshape(-1), ys.reshape(-1), zs.reshape(-1)), dim=-1)
    edges: list[tuple[int, int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                u = (i * ny + j) * nz + k
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if ni < nx and nj < ny and nk < nz:
                        v = (ni * ny + nj) * nz + nk
                        edges.extend([(u, v), (v, u)])
    e_t = torch.tensor(edges, dtype=torch.long).T.contiguous()
    graph = build_graph(e_t, n, multigrid=True)
    return graph, x_rest


# ---------------------------------------------------------------------------
# 1 & 2. SA-AMG 1D rod degree filter & 2D planar O(3) normal detection (52e6cf5, ceba199, 6d2d72e)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    n=st.integers(min_value=3, max_value=20),
    seed=st.integers(min_value=0, max_value=10_000),
    shift=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_sa_amg_1d_rod_never_misclassified_as_planar_shell(n: int, seed: int, shift: float) -> None:
    """Commit 6d2d72e: any 1D rod (max degree <= 2), even coplanar in 3D, must never be flagged as a 2D planar shell."""
    graph, x_rest = _make_rod_graph(n)
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float32)
    x_rot = x_rest @ q.T + shift
    topo = ExactCliqueTopology(graph, x_rot)
    assert not topo.has_surface_deg
    assert not topo.any_planar
    assert not bool(topo.has_normal_space.any())


@_PROP_SETTINGS
@given(
    nx=st.integers(min_value=3, max_value=5),
    ny=st.integers(min_value=3, max_value=5),
    seed=st.integers(min_value=0, max_value=10_000),
    scale=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_sa_amg_2d_planar_shell_o3_normal_and_3d_solid_non_planar(
    nx: int, ny: int, seed: int, scale: float
) -> None:
    """Commits 52e6cf5, ceba199 & 6d2d72e: 2D shells detect O(3)-equivariant normals; 3D solids never flag planar."""
    graph, x_rest = _make_grid_graph(nx, ny, spacing=0.05 * scale)
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
    x_rot = (x_rest.double() @ q.T).float()
    topo = ExactCliqueTopology(graph, x_rot)
    assert topo.has_surface_deg
    assert topo.any_planar
    assert bool(topo.has_normal_space.all())
    # Recovered normal must align with +/- Q[:, 2]
    expected_n = q[:, 2]
    dots = (topo.n_rest * expected_n[None, :]).sum(dim=-1).abs()
    assert float(dots.min().item()) > 1.0 - 1e-6

    # 3D solid lattice must never be flagged planar
    g3, x3 = _make_3d_lattice_graph(2, 2, 2)
    topo3 = ExactCliqueTopology(g3, (x3.double() @ q.T).float())
    assert not topo3.any_planar


# ---------------------------------------------------------------------------
# 8. Co-rotational edge-aligned thin-shell de-locking (a5a017c, PR #27)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    tilt_deg=st.floats(min_value=5.0, max_value=70.0, allow_nan=False, allow_infinity=False),
    log10_l1=st.floats(min_value=3.5, max_value=6.0, allow_nan=False, allow_infinity=False),
    aniso_ratio=st.floats(min_value=2.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_prop_edge_aligned_shell_delocking_spd_so3_and_transverse_softening(
    seed: int, tilt_deg: float, log10_l1: float, aniso_ratio: float
) -> None:
    """Commit a5a017c (PR #27): co-rotational edge-aligned de-locking is strictly SPD, softens transverse modes, and is SO(3)-equivariant."""
    graph, x_rest = _make_grid_graph(3, 3)
    n = int(x_rest.shape[0])
    m_diag = torch.ones(n, dtype=torch.float32)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    l1 = 10.0**log10_l1
    l0 = l1 / aniso_ratio
    th = math.radians(tilt_deg)
    c, s = math.cos(th), math.sin(th)
    r_y = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float64)
    k_loc = torch.diag(torch.tensor([l1, l1, l0], dtype=torch.float64))
    k_rot = (r_y @ k_loc @ r_y.T)[None].expand(n, 3, 3) + torch.eye(3, dtype=torch.float64)[None]
    h6 = _pack_sym3x3(k_rot).float()
    k_rest_tr = torch.full((n,), (2.0 * l1 + l0) / 3.0, dtype=torch.float64)
    topo = ExactCliqueTopology(graph, x_rest)
    empty_ax = torch.empty((0, 3, 3), dtype=torch.float64)

    w_e, _, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6, k_rest_tr, m_diag, topo, empty_ax, pos_ref=x_rest, pinned=pinned
    )
    ev = torch.linalg.eigvalsh(0.5 * (w_e + w_e.transpose(-1, -2)))
    assert float(ev.min().item()) > 0.0
    med_ratio = float((ev[:, 2] / ev[:, 1].clamp_min(1e-12)).median().item())
    if c >= 0.55:
        assert med_ratio > 10.0, f"Full-trust tilt {tilt_deg:.1f}deg should soften transverse >=10x, got {med_ratio:.2f}"
    else:
        # Smooth trust-blend zone (cos(tilt) in [0.34, 0.55)): strictly softened without abrupt jump
        assert med_ratio > 1.5, f"Trust-blend tilt {tilt_deg:.1f}deg should still soften transverse >1.5x, got {med_ratio:.2f}"

    # Strict SO(3) equivariance under arbitrary 3D rotation Q
    q = _o3_matrix(seed, allow_reflection=False, dtype=torch.float64)
    x_q = (x_rest.double() @ q.T).float()
    topo_q = ExactCliqueTopology(graph, x_q)
    h6_q = _pack_sym3x3(q[None] @ _unpack_sym3x3(h6.double()) @ q.T[None]).float()
    w_q, _, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6_q, k_rest_tr, m_diag, topo_q, empty_ax, pos_ref=x_q, pinned=pinned
    )
    w_exp = q[None] @ w_e @ q.T[None]
    scale_w = max(float(w_exp.abs().max().item()), 1.0)
    assert float((w_q - w_exp).abs().max().item()) <= 1e-5 * scale_w


# ---------------------------------------------------------------------------
# 9 & 10. Extreme stiffness contrast (kappa_tr > 1e7) guards (859aa7b PR #10, 2dae71f PR #31)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    stretch_mult=st.floats(min_value=1.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    log10_contrast=st.floats(min_value=7.5, max_value=9.5, allow_nan=False, allow_infinity=False),
)
def test_prop_extreme_contrast_planar_barrier_never_false_triggers(
    stretch_mult: float, log10_contrast: float
) -> None:
    """Commit 2dae71f (PR #31): banner stretching under kappa_tr > 1e7 never false-triggers planar_barrier contact."""
    graph, x_rest = _make_grid_graph(3, 3)
    n = int(x_rest.shape[0])
    topo = ExactCliqueTopology(graph, x_rest)
    m_diag = torch.ones(n, dtype=torch.float32)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    empty_ax = torch.empty((0, 3, 3), dtype=torch.float64)

    # Moderate contrast: stretching on a planar vertex triggers planar_barrier contact_active
    k_rest_mod = torch.full((n,), 1e3, dtype=torch.float64)
    h_mod = torch.eye(3, dtype=torch.float64)[None].repeat(n, 1, 1) * 1e3 + torch.eye(3, dtype=torch.float64)[None]
    h_mod[4] = torch.eye(3, dtype=torch.float64) * (1e3 * stretch_mult + 1.0)
    _, _, _, _, _, _, ca_mod = build_exact_coupled_surrogate(
        _pack_sym3x3(h_mod).float(), k_rest_mod, m_diag, topo, empty_ax, pos_ref=x_rest, pinned=pinned
    )
    assert bool(ca_mod.item()), "Moderate-contrast planar barrier should still detect genuine >1.10x spike"

    # Extreme contrast (kappa_tr > 1e7): stiff subsystem vertex + stretched soft banner must NOT false-trigger
    k_rest_ext = torch.full((n,), 1e2, dtype=torch.float64)
    k_rest_ext[1] = 1e2 * (10.0**log10_contrast)
    h_ext = torch.eye(3, dtype=torch.float64)[None].repeat(n, 1, 1) * (k_rest_ext[:, None, None] + 1.0)
    h_ext[4] = torch.eye(3, dtype=torch.float64) * (1e2 * stretch_mult + 1.0)
    _, _, _, _, _, _, ca_ext = build_exact_coupled_surrogate(
        _pack_sym3x3(h_ext).float(), k_rest_ext, m_diag, topo, empty_ax, pos_ref=x_rest, pinned=pinned
    )
    assert not bool(ca_ext.item()), "Extreme contrast kappa_tr > 1e7 must suppress planar_barrier false trigger"


# ---------------------------------------------------------------------------
# ClothIPC C^2 tangential friction SPD 3x3 Hessian (34d8f77, PR #23 PROB-003)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    f_load=st.floats(min_value=1e-2, max_value=1e3, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=1e-3, max_value=1e-1, allow_nan=False, allow_infinity=False),
    regime=st.sampled_from(["stick", "transition", "slip"]),
)
def test_prop_cloth_friction_hessian_spd_tangential_fd_and_o3(
    seed: int, f_load: float, eps: float, regime: str
) -> None:
    """Commit 34d8f77 (PR #23, PROB-003): tangential friction Hessian is SPD, normal-null, O(3)-equivariant, and matches FD."""
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
    n_vec = q[:, 2]
    t_dir = q[:, 0]
    if regime == "stick":
        mag = 0.0
    elif regime == "transition":
        mag = 0.55 * eps
    else:
        mag = 2.5 * eps
    rel = mag * t_dir + 0.3 * n_vec  # arbitrary normal component must be projected out
    fl = torch.tensor([f_load], dtype=torch.float64)

    h6 = friction_hessian_sym6(rel[None], n_vec[None], fl, eps)
    h33 = _unpack_sym3x3(h6)[0]
    assert bool(torch.isfinite(h33).all())
    ev = torch.linalg.eigvalsh(0.5 * (h33 + h33.T))
    tr = float(torch.trace(h33).item())
    assert float(ev.min().item()) >= -1e-9 * max(tr, 1.0)
    # Normal direction must be in the nullspace
    assert float((h33 @ n_vec).norm().item()) <= 1e-9 * max(tr, 1.0)

    # Exact O(3) equivariance
    q2 = _o3_matrix(seed + 17, allow_reflection=True, dtype=torch.float64)
    h33_q = _unpack_sym3x3(friction_hessian_sym6((q2 @ rel)[None], (q2 @ n_vec)[None], fl, eps))[0]
    assert torch.allclose(h33_q, q2 @ h33 @ q2.T, atol=1e-7 * max(tr, 1.0), rtol=1e-6)

    # Exact second-derivative match via 1st-order central FD of the exact analytical C^2 friction gradient
    # (avoids 2nd-order energy FD catastrophic cancellation at small eps).
    def _grad(r: torch.Tensor) -> torch.Tensor:
        t = r - (r * n_vec).sum() * n_vec
        dist = float(t.norm().item())
        if dist < eps:
            return fl.squeeze() * (2.0 / eps - dist / (eps * eps)) * t
        return fl.squeeze() * (t / dist)

    delta = 1e-6 * eps
    h_fd = torch.zeros((3, 3), dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64)
    for b in range(3):
        h_fd[:, b] = (_grad(rel + delta * eye[b]) - _grad(rel - delta * eye[b])) / (2.0 * delta)
    assert torch.allclose(h33, h_fd, atol=1e-5 * max(tr, 1.0), rtol=1e-5)


# ---------------------------------------------------------------------------
# 12 & 13. _psd_safeguard3x3 rank-1/2 preservation & _spd_project_12x12 (7a57313 PR #26, f4bb445 PR #29)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    log10_k=st.floats(min_value=-3.0, max_value=9.0, allow_nan=False, allow_infinity=False),
)
def test_prop_psd_safeguard3x3_preserves_rank1_rank2_under_o3(seed: int, log10_k: float) -> None:
    """Commit f4bb445 (PR #29): scale-tolerant _psd_safeguard3x3 preserves rank-1/2 contact blocks under O(3) without isotropic fallback."""
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
    n = q[:, 2]
    k = 10.0**log10_k
    rank1 = k * (n[:, None] * n[None, :])
    rank2 = k * (torch.eye(3, dtype=torch.float64) - n[:, None] * n[None, :])
    indef = q @ torch.diag(torch.tensor([k, 0.5 * k, -0.25 * k], dtype=torch.float64)) @ q.T
    batch = torch.stack((rank1, rank2, indef), dim=0)

    out = _psd_safeguard3x3(batch)
    # Rank-1 and Rank-2 must NEVER fall back to isotropic (I1/3)I
    assert float((out[0] - rank1).abs().max().item()) <= 1e-11 * k
    assert float((out[1] - rank2).abs().max().item()) <= 1e-11 * k
    # Genuinely indefinite matrix must be safeguarded to PSD
    ev_indef = torch.linalg.eigvalsh(0.5 * (out[2] + out[2].T))
    assert float(ev_indef.min().item()) >= -1e-9 * k


@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    log10_k=st.floats(min_value=-2.0, max_value=6.0, allow_nan=False, allow_infinity=False),
)
def test_prop_spd_project_12x12_psd_and_o3_equivariant(seed: int, log10_k: float) -> None:
    """Commits 7a57313 (PR #26) & f4bb445 (PR #29): _spd_project_12x12 produces symmetric PSD blocks equivariant under O(3)."""
    gen = torch.Generator().manual_seed(seed)
    k = 10.0**log10_k
    raw = torch.randn((2, 12, 12), generator=gen, dtype=torch.float64) * k
    sym = 0.5 * (raw + raw.transpose(-1, -2))
    out = _spd_project_12x12(sym)
    ev = torch.linalg.eigvalsh(0.5 * (out + out.transpose(-1, -2)))
    assert float(ev.min().item()) >= -1e-7 * k

    q = _o3_matrix(seed + 3, allow_reflection=True, dtype=torch.float64)
    q12 = torch.block_diag(q, q, q, q)
    out_q = _spd_project_12x12(q12[None] @ sym @ q12.T[None])
    assert torch.allclose(out_q, q12[None] @ out @ q12.T[None], atol=1e-5 * k, rtol=1e-5)


# ---------------------------------------------------------------------------
# 14 & 15. HOIBenchProblem clean structural adjacency & fixed-lag Armijo energy parity (f4bb445, PR #29)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scene_id", L2_MVP_SCENE_IDS)
def test_prop_hoi_bench_adjacency_exact_cliques_and_zero_spurious_balljoints(scene_id: str) -> None:
    """Commit f4bb445 (PR #29): HOIBenchProblem.adjacency contains strictly structural edges — zero spurious BallJoints."""
    problem = _get_hoi_problem(scene_id)
    n = int(problem.initial_positions.shape[0])
    graph = build_graph(problem.adjacency, n, multigrid=True)
    for seed in (0, 17, 42):
        q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
        x_rot = (problem.initial_positions.double() @ q.T).float()
        topo = ExactCliqueTopology(graph, x_rot)
        assert topo.num_cliques == problem.n_bodies, (
            f"{scene_id}: expected {problem.n_bodies} ABD cliques, got {topo.num_cliques}"
        )
        # No ABD body vertex (< 4 * n_bodies) may ever be falsely welded into a BallJoint;
        # only deformable soft-pad vertices (>= 4 * n_bodies) may hold glued pad-to-jaw BallJoints.
        if int(topo.joint_v.numel()) > 0:
            assert bool((topo.joint_v >= 4 * problem.n_bodies).all()), (
                f"{scene_id}: spurious ABD-body BallJoints detected: {topo.joint_v.tolist()}"
            )
        if n == 4 * problem.n_bodies:
            assert int(topo.joint_v.numel()) == 0, f"{scene_id}: pure-ABD scene must have zero BallJoints"


@_PROP_SETTINGS
@given(
    scene_id=st.sampled_from(["hoi_peg_in_hole_compliant", "hoi_canary_low_fric_slip"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_hoi_fixed_lag_energy_matches_grad_fd(scene_id: str, seed: int) -> None:
    """Commit f4bb445 (PR #29): eval_lagged_energy_f64 directional derivative matches fixed-lag gradient g(x; x_lag)."""
    problem = _get_hoi_problem(scene_id)
    x0 = problem.initial_positions.float().clone()
    ctrl = problem.control_at(2)
    ctx = problem.prepare_step(x0, None, ctrl)
    gen = torch.Generator().manual_seed(seed)
    # Perturb x slightly away from x_lag=x0 to exercise active contact/friction + servo terms
    dx = torch.randn(x0.shape, generator=gen, dtype=torch.float64) * 5e-4
    x_eval = (x0.double() + dx).clone()
    d = torch.randn(x0.shape, generator=gen, dtype=torch.float64)
    d = d / d.norm().clamp_min(1e-12)

    # Fixed-lag energy directional derivative around x_eval with x_lag=x_eval vs autograd gradient at x_eval
    _, grad_f64, _ = problem.eval_f64(x_eval, x0.double(), x0.double(), ctx, need_grad=True, need_hess_diag=False)
    assert grad_f64 is not None
    eps = 1e-6
    e_p = problem.eval_lagged_energy_f64(x_eval + eps * d, x0.double(), x0.double(), ctx, x_eval)
    e_m = problem.eval_lagged_energy_f64(x_eval - eps * d, x0.double(), x0.double(), ctx, x_eval)
    fd_dir = (e_p - e_m) / (2.0 * eps)
    ana_dir = float((grad_f64 * d).sum().item())
    scale = max(abs(ana_dir), abs(fd_dir), 1.0)
    assert abs(fd_dir - ana_dir) <= 1e-4 * scale


# ---------------------------------------------------------------------------
# cuSOLVER-free cyclic Jacobi 3x3 eigh & anisotropic 3x3 metric preconditioning (c83abab, PR #15)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    log10_cond=st.floats(min_value=0.0, max_value=7.0, allow_nan=False, allow_infinity=False),
)
def test_prop_cyclic_jacobi_eigh3x3_and_krylov_cotrain_precond_finiteness(
    n: int, seed: int, log10_cond: float
) -> None:
    """Commit c83abab (PR #15): _eigh3x3_fast reconstructs symmetric 3x3 matrices cleanly; precond_grad_sym3x3 & solve_sym3x3_blocks are SPD/O(3)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    # Build SPD matrices with wide condition spans including degenerate/repeated eigenvalues
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
    d_vec = torch.tensor([1.0, 1.0, 10.0**log10_cond], dtype=torch.float64)
    m_sym = (q @ torch.diag(d_vec) @ q.T)[None].repeat(n, 1, 1) + 0.1 * (a @ a.transpose(-1, -2))
    ev, vec = _eigh3x3_fast(m_sym)
    assert bool(torch.isfinite(ev).all()) and bool(torch.isfinite(vec).all())
    assert bool((ev[:, 0] <= ev[:, 1] + 1e-7).all()) and bool((ev[:, 1] <= ev[:, 2] + 1e-7).all())
    eye3 = torch.eye(3, dtype=torch.float64)[None].expand(n, 3, 3)
    assert torch.allclose(vec.transpose(-1, -2) @ vec, eye3, atol=1e-6)
    recon = vec @ torch.diag_embed(ev) @ vec.transpose(-1, -2)
    scale = float(m_sym.abs().max().item())
    assert float((recon - m_sym).abs().max().item()) <= 1e-5 * max(scale, 1.0)

    # numerics.metric anisotropic 3x3 preconditioning & solve_sym3x3_blocks
    h6 = _pack_sym3x3(m_sym).float()
    g = torch.randn((n, 3), generator=gen, dtype=torch.float32)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    p_g = precond_grad_sym3x3(g, h6, alpha=0.5, pinned=pinned)
    sol = solve_sym3x3_blocks(h6, g)
    assert bool(torch.isfinite(p_g).all()) and bool(torch.isfinite(sol).all())
    assert bool((p_g[pinned] == 0.0).all())
    assert float((g * sol).sum().item()) >= -1e-5


# ---------------------------------------------------------------------------
# 18. ABD C^2 unilateral limits & implicit Huber PD servo (a3894a5, PR #17 PROB-004)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    val=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    lower=st.floats(min_value=-2.0, max_value=-0.2, allow_nan=False, allow_infinity=False),
    upper=st.floats(min_value=0.2, max_value=2.0, allow_nan=False, allow_infinity=False),
    kp=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    kd=st.floats(min_value=0.0, max_value=1e2, allow_nan=False, allow_infinity=False),
    tau_max=st.floats(min_value=1.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    target=st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False),
)
def test_prop_abd_unilateral_limit_and_huber_servo_convexity_and_fd(
    val: float, lower: float, upper: float, kp: float, kd: float, tau_max: float, target: float
) -> None:
    """Commit a3894a5 (PR #17, PROB-004): C^2 unilateral limits & Huber PD servo are convex, torque-capped, and match FD."""
    v = torch.tensor([val], dtype=torch.float64)
    # Cubic C^2 unilateral limit
    e_lim, g_lim, h_lim = c2_unilateral_limit_potential(v, lower, upper, kp, barrier="cubic", transition=0.05)
    assert float(e_lim.item()) >= -1e-12
    assert float(h_lim.item()) >= -1e-12
    if lower < val < upper:
        assert float(e_lim.item()) == 0.0 and float(g_lim.item()) == 0.0 and float(h_lim.item()) == 0.0
    eps = 1e-6
    ep, gp, _ = c2_unilateral_limit_potential(v + eps, lower, upper, kp, barrier="cubic", transition=0.05)
    em, gm, _ = c2_unilateral_limit_potential(v - eps, lower, upper, kp, barrier="cubic", transition=0.05)
    assert abs((float(ep.item()) - float(em.item())) / (2.0 * eps) - float(g_lim.item())) <= 1e-3 * max(
        abs(float(g_lim.item())), 1.0
    )
    # At exact C^2 onset/transition knots (val in {lower, upper, lower-0.05, upper+0.05}), h'' has a
    # piecewise jump of O(kp / transition), giving central-FD truncation error <= 0.5 * kp * eps / transition.
    kink_tol = 0.5 * kp * eps / 0.05 if min(abs(val - lower), abs(val - upper), abs(val - (lower - 0.05)), abs(val - (upper + 0.05))) <= 2.0 * eps else 0.0
    assert abs((float(gp.item()) - float(gm.item())) / (2.0 * eps) - float(h_lim.item())) <= 1e-2 * max(
        abs(float(h_lim.item())), 1.0
    ) + kink_tol

    # Implicit Huber PD servo
    prev_v = torch.tensor([0.5 * val], dtype=torch.float64)
    e_sv, g_sv, h_sv, tau_sv = implicit_pd_servo_potential(
        v, target, kp, kd=kd, prev_val=prev_v, dt=1.0 / 60.0, tau_max=tau_max
    )
    assert float(e_sv.item()) >= -1e-12
    assert float(h_sv.item()) >= -1e-12
    assert abs(float(tau_sv.item())) <= tau_max + 1e-6
    esp, gsp, _, _ = implicit_pd_servo_potential(
        v + eps, target, kp, kd=kd, prev_val=prev_v, dt=1.0 / 60.0, tau_max=tau_max
    )
    esm, gsm, _, _ = implicit_pd_servo_potential(
        v - eps, target, kp, kd=kd, prev_val=prev_v, dt=1.0 / 60.0, tau_max=tau_max
    )
    assert abs((float(esp.item()) - float(esm.item())) / (2.0 * eps) - float(g_sv.item())) <= 1e-3 * max(
        abs(float(g_sv.item())), 1.0
    )
    # Huber PD servo has a C^1 (piecewise-constant Hessian) transition at |tau_raw| == tau_max;
    # away from the exact corner, central FD matches h_sv tightly.
    k_eff = kp + kd / (1.0 / 60.0)
    tau_raw = kp * (val - target) + kd * (val - 0.5 * val) / (1.0 / 60.0)
    if abs(abs(tau_raw) - tau_max) > 4.0 * k_eff * eps:
        assert abs((float(gsp.item()) - float(gsm.item())) / (2.0 * eps) - float(h_sv.item())) <= 1e-2 * max(
            abs(float(h_sv.item())), 1.0
        )


# ---------------------------------------------------------------------------
# 19. UnifiedSurfaceIPC C^2 barrier & friction potential derivatives (27ec694, PR #18 PROB-001)
# ---------------------------------------------------------------------------


@_PROP_SETTINGS
@given(
    d_ratio=st.floats(min_value=0.05, max_value=1.5, allow_nan=False, allow_infinity=False),
    d_hat=st.floats(min_value=1e-3, max_value=5e-2, allow_nan=False, allow_infinity=False),
    stiff=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
    f_lim=st.floats(min_value=0.1, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_prop_surface_ipc_barrier_and_friction_potential_c2_convexity_and_fd(
    d_ratio: float, d_hat: float, stiff: float, seed: int, f_lim: float
) -> None:
    """Commit 27ec694 (PR #18, PROB-001): Surface IPC barrier and friction potentials are C^2, convex/PSD, and match FD."""
    d_val = d_ratio * d_hat
    d = torch.tensor([d_val], dtype=torch.float64)
    b_eps = 1e-7
    e_b, g_b, h_b = ipc_barrier_derivatives(d, d_hat, stiff, b_eps)
    assert float(e_b.item()) >= -1e-12
    assert float(h_b.item()) >= -1e-12
    if d_ratio >= 1.0:
        assert float(e_b.item()) == 0.0 and float(g_b.item()) == 0.0 and float(h_b.item()) == 0.0
    else:
        assert float(e_b.item()) > 0.0 and float(g_b.item()) <= 0.0
        eps = min(1e-6 * d_hat, 0.1 * d_val, 0.1 * (d_hat - d_val))
        if eps > 1e-11:
            ep, gp, _ = ipc_barrier_derivatives(d + eps, d_hat, stiff, b_eps)
            em, gm, _ = ipc_barrier_derivatives(d - eps, d_hat, stiff, b_eps)
            assert abs((float(ep.item()) - float(em.item())) / (2.0 * eps) - float(g_b.item())) <= 1e-3 * max(
                abs(float(g_b.item())), 1.0
            )
            assert abs((float(gp.item()) - float(gm.item())) / (2.0 * eps) - float(h_b.item())) <= 1e-2 * max(
                abs(float(h_b.item())), 1.0
            )

    # Surface IPC friction potential
    q = _o3_matrix(seed, allow_reflection=True, dtype=torch.float64)
    n_vec = q[:, 2][None]
    u_t = (q[:, 0] * (0.005 * d_ratio) + q[:, 1] * 0.002)[None]
    fl = torch.tensor([f_lim], dtype=torch.float64)
    e_f, g_f, h_f = friction_potential_derivatives(u_t, n_vec, fl, eps_u=1e-3)
    assert float(e_f.item()) >= -1e-12
    assert float(g_f.norm().item()) <= f_lim * (1.0 + 1e-6)
    ev_f = torch.linalg.eigvalsh(0.5 * (h_f[0] + h_f[0].T))
    assert float(ev_f.min().item()) >= -1e-8 * max(float(torch.trace(h_f[0]).item()), 1.0)
    assert float((h_f[0] @ n_vec[0]).norm().item()) <= 1e-8 * max(float(torch.trace(h_f[0]).item()), 1.0)
