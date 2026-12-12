"""Property-based regression test suite turning every fixed bug in NeDO history into a Hypothesis property.

Each test cites the originating commit(s) / PR(s) and fuzzes arbitrary scales, O(3) rotations,
stiffness contrasts, masks, and boundary conditions so fixed bugs cannot silently recur.
Runs on CPU (~6s) as part of ``just check-fast``.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene
from nedo.energy.cloth_hessian import friction_hessian_sym6
from nedo.nn.dynamic_contact_amg import _psd_safeguard3x3, _spd_project_12x12
from nedo.nn.multigrid import MIN_LOG_SCALE, MultigridOptimizer
from nedo.nn.nonlinear_krylov_proto import powell_damped_secant, quad_cubic_step_length
from nedo.nn.sa_amg import (
    ExactCliqueTopology,
    SAAMGStateCache,
    _eigh3x3_fast,
    build_exact_coupled_surrogate,
    sa_amg_lbfgs_step,
)
from nedo.physics.abd.servo import c2_unilateral_limit_potential, implicit_pd_servo_potential
from nedo.physics.abd.surface_ipc import friction_potential_derivatives, ipc_barrier_derivatives
from nedo.state import History
from nedo.train.multiphysics.krylov_cotrain import precond_grad_sym3x3, solve_sym3x3_blocks

_AUTORESEARCH_DIR = str(Path(__file__).resolve().parents[1] / "scripts" / "research")
if _AUTORESEARCH_DIR not in sys.path:
    sys.path.insert(0, _AUTORESEARCH_DIR)
import autoresearch as _ar  # noqa: E402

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
    graph = MultigridOptimizer().build_graph(e_t, n)
    return graph, x_rest


def _make_rod_graph(n: int, *, spacing: float = 0.05):
    x_rest = torch.zeros((n, 3), dtype=torch.float32)
    x_rest[:, 0] = torch.arange(n, dtype=torch.float32) * spacing
    edges: list[tuple[int, int]] = []
    for i in range(n - 1):
        edges.extend([(i, i + 1), (i + 1, i)])
    e_t = torch.tensor(edges, dtype=torch.long).T.contiguous()
    graph = MultigridOptimizer().build_graph(e_t, n)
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
    graph = MultigridOptimizer().build_graph(e_t, n)
    return graph, x_rest


# ---------------------------------------------------------------------------
# 1. Step-scale FP32 underflow & SA-AMG log_scale drift guard (d858433, 973bdb1)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    raw_log_scale=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    max_log_scale=st.floats(min_value=-4.0, max_value=6.0, allow_nan=False, allow_infinity=False),
)
def test_prop_step_scale_fp32_underflow_and_clamp_bounds(raw_log_scale: float, max_log_scale: float) -> None:
    """Commits d858433 & 973bdb1: clamped log_scale never underflows exp() to 0.0 in FP32 or drifts above cap."""
    net = MultigridOptimizer(width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0).eval()
    net.max_log_scale = max_log_scale
    ls = torch.full((1, 1, 3), raw_log_scale, dtype=torch.float32)
    clamped = net._clamp_scale(ls)
    exp_s = torch.exp(clamped)
    assert bool(torch.isfinite(clamped).all())
    assert bool(torch.isfinite(exp_s).all())
    assert float(clamped.min().item()) >= MIN_LOG_SCALE - 1e-6
    assert float(clamped.max().item()) <= max_log_scale + 1e-6
    assert float(exp_s.min().item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Momentum conservation: dG noise floor & external-force latch (135d627, 1ff698a, 92adcc3)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    forced_axis=st.integers(min_value=0, max_value=2),
    ext_mult=st.floats(min_value=8.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    tiny_noise=st.floats(min_value=0.0, max_value=1e-6, allow_nan=False, allow_infinity=False),
    is_boundary=st.booleans(),
)
def test_prop_momentum_dg_noise_floor_and_real_external_force_latch(
    n: int,
    seed: int,
    forced_axis: int,
    ext_mult: float,
    tiny_noise: float,
    is_boundary: bool,
) -> None:
    """Commits 135d627, 1ff698a & 92adcc3: tiny dG noise never latches ext_force_seen; real external force latches only off frame boundaries."""
    gen = torch.Generator().manual_seed(seed)
    inertia = torch.ones((n,), dtype=torch.float32) * 2.0
    pinned = torch.zeros((n,), dtype=torch.bool)

    g_raw = torch.randn((1, n, 3), generator=gen)
    g_raw = g_raw - g_raw.mean(dim=1, keepdim=True)
    s_prev = torch.randn((1, n, 3), generator=gen) * 0.02 + 0.05
    # Pure internal step + tiny numerical noise below noise floor
    g_prev_clean = g_raw - inertia[None, :, None] * s_prev
    g_noisy = g_raw.clone()
    g_noisy[:, 0, :] += tiny_noise
    u_in = torch.randn((1, n, 3), generator=gen) * 0.05
    hist_clean = History(
        last_gradient=g_prev_clean,
        last_update=s_prev,
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        ext_force_seen=torch.zeros((3,), dtype=torch.bool),
    )
    _, ext_noisy = MultigridOptimizer._apply_momentum_conservation_single(
        u_in, g_noisy, inertia, pinned, history=hist_clean, is_frame_boundary=torch.tensor(False)
    )
    assert ext_noisy is not None
    assert not bool(ext_noisy.any()), f"Tiny noise {tiny_noise} falsely latched ext_force_seen={ext_noisy}"

    # Scale external force strictly above the 5 * dP_abs and dG noise floor thresholds
    dp_abs = (inertia[:, None] * s_prev[0].abs()).sum(dim=0)
    ext_force = ext_mult * float(dp_abs.max().item()) + 1.0 + 0.05 * float(g_raw[0].abs().sum().item())

    # 1-axis unilateral external force (e.g. ground plane) must NOT permanently latch ext_force_seen,
    # while skipping momentum projection on forced_axis.
    g_uni = g_raw.clone()
    g_uni[:, :, forced_axis] += ext_force / float(n)
    u_uni, ext_uni = MultigridOptimizer._apply_momentum_conservation_single(
        u_in, g_uni, inertia, pinned, history=hist_clean, is_frame_boundary=torch.tensor(is_boundary)
    )
    assert ext_uni is not None and bool(torch.isfinite(u_uni).all())
    assert not bool(ext_uni.any()), "1-axis unilateral contact must not permanently latch ext_force_seen"
    if not is_boundary:
        assert float((u_uni[:, :, forced_axis] - u_in[:, :, forced_axis]).abs().max().item()) < 1e-6

    # Multi-axis bilateral world constraint (>=2 axes simultaneously) must latch ONLY when not on frame boundary
    other_axis = (forced_axis + 1) % 3
    free_axis = (forced_axis + 2) % 3
    g_multi = g_uni.clone()
    g_multi[:, :, other_axis] += ext_force / float(n)
    u_multi, ext_multi = MultigridOptimizer._apply_momentum_conservation_single(
        u_in, g_multi, inertia, pinned, history=hist_clean, is_frame_boundary=torch.tensor(is_boundary)
    )
    assert ext_multi is not None and bool(torch.isfinite(u_multi).all())
    if is_boundary:
        assert not bool(ext_multi.any())
    else:
        assert bool(ext_multi[forced_axis].item()) and bool(ext_multi[other_axis].item())
        assert not bool(ext_multi[free_axis].item())


# ---------------------------------------------------------------------------
# 3. Krylov empty-buffer cross-frame leak & K>m wraparound (82b6844)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    m=st.integers(min_value=2, max_value=6),
    nv=st.integers(min_value=6, max_value=20),
    seed=st.integers(min_value=0, max_value=10_000),
    ptr_idx=st.integers(min_value=0, max_value=10),
)
def test_prop_krylov_empty_buffer_no_cross_frame_leak_and_wraparound(
    m: int, nv: int, seed: int, ptr_idx: int
) -> None:
    """Commit 82b6844: invalid ring-buffer slots never leak into u_sub, and K>m wraparound never amplifies residual."""
    torch.manual_seed(seed)
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0, hessian_features="diag3x3", krylov_dim=m
    ).eval()
    pinned = torch.zeros(nv, dtype=torch.bool)
    pinned[0] = True
    g = torch.randn((1, nv, 3), dtype=torch.float32)
    g[:, pinned] = 0.0
    h6 = torch.zeros((nv, 6), dtype=torch.float32)
    h6[:, :3] = 100.0

    # Poisoned garbage in S_m, Y_m with valid=False must produce zero u_sub and untouched g_rem
    hist = History(
        last_gradient=g.clone(),
        last_update=torch.zeros_like(g),
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        krylov_s=torch.randn((m, nv, 3), dtype=torch.float64) * 1e3,
        krylov_y=torch.randn((m, nv, 3), dtype=torch.float64) * 1e5,
        krylov_valid=torch.zeros((m,), dtype=torch.bool),
        krylov_ptr=torch.tensor([ptr_idx % m], dtype=torch.long),
    )
    _, _, valid_out, _, _, _, _, u_sub, g_rem, d_inv_sqrt = net._krylov_prepare_single(
        g, pinned, hist, positions=None, hessian6=h6
    )
    assert not bool(valid_out.any())
    assert float(u_sub.abs().max().item()) == 0.0
    assert torch.allclose(g_rem, g[0].double().masked_fill(pinned[:, None], 0.0), atol=1e-12)

    # K > m wraparound: push m+3 steps and verify non-amplification on every step
    stiff = torch.linspace(10.0, 500.0, nv, dtype=torch.float64)
    h6[:, :3] = stiff.float()[:, None]
    x = torch.randn((nv, 3), dtype=torch.float64) * 0.05
    x[pinned] = 0.0
    for _step in range(m + 3):
        g_cur = (stiff[:, None] * x).float()[None]
        s_m, y_m, v_m, ptr_m, _, _, _, u_sub, g_rem, d_inv_sqrt = net._krylov_prepare_single(
            g_cur, pinned, hist, positions=None, hessian6=h6
        )
        assert bool(torch.isfinite(u_sub).all()) and bool(torch.isfinite(g_rem).all())
        assert float(u_sub.abs().max().item()) <= 0.04 + 1e-12
        g_d = float((d_inv_sqrt * g_cur[0].double().masked_fill(pinned[:, None], 0.0)).norm().item())
        gr_d = float((d_inv_sqrt * g_rem).norm().item())
        assert gr_d <= g_d * (1.0 + 1e-6) + 1e-12
        step_dx = (-0.01 * g_cur[0].double() / stiff[:, None]).masked_fill(pinned[:, None], 0.0)
        x = x + step_dx
        hist = History(
            last_gradient=g_cur,
            last_update=step_dx.float()[None],
            log_scale=torch.zeros((1, 1, 3)),
            latent=None,
            krylov_s=s_m,
            krylov_y=y_m,
            krylov_valid=v_m,
            krylov_ptr=ptr_m,
        )


# ---------------------------------------------------------------------------
# 4. Krylov stale asymmetric eviction & exact SPD Galerkin descent (b87d988, 794c46d, c0cc81a, 56a7630)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    nv=st.integers(min_value=8, max_value=20),
    seed=st.integers(min_value=0, max_value=10_000),
    log10_scale=st.floats(min_value=-2.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_krylov_spd_galerkin_descends_and_scale_invariant(nv: int, seed: int, log10_scale: float) -> None:
    """Commits c0cc81a, 794c46d & 56a7630: clean SPD secant subspace produces scale-invariant Galerkin descent."""
    torch.manual_seed(seed)
    m = 4
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0, hessian_features="diag3x3", krylov_dim=m
    ).eval()
    pinned = torch.zeros(nv, dtype=torch.bool)
    pinned[0] = True
    stiff = torch.linspace(1.0, 20.0, nv, dtype=torch.float64) * (10.0**log10_scale)
    h6 = torch.zeros((nv, 6), dtype=torch.float32)
    h6[:, :3] = stiff.float()[:, None]

    # Build 3 exact H-orthogonal secant pairs spanning the error x_err
    s_raw = torch.randn((3, nv, 3), dtype=torch.float64) * 1e-3
    s_raw[:, pinned] = 0.0
    s_m = torch.zeros((m, nv, 3), dtype=torch.float64)
    y_m = torch.zeros((m, nv, 3), dtype=torch.float64)
    for i in range(3):
        yi = s_raw[i] * stiff[:, None]
        inv_h = (s_raw[i] * yi).sum().clamp_min(1e-24).rsqrt()
        s_m[i] = s_raw[i] * inv_h
        y_m[i] = yi * inv_h
    coeffs = torch.tensor([0.3, -0.2, 0.15], dtype=torch.float64)
    x_err = (coeffs[:, None, None] * s_raw).sum(dim=0)
    g = (x_err * stiff[:, None]).float()[None]
    # Nonzero in-frame previous step consistent with the SPD quadratic so frame-boundary reset does not wipe valid
    s_prev = (0.1 * s_raw[0]).float()[None]
    g_prev = ((x_err - 0.1 * s_raw[0]) * stiff[:, None]).float()[None]
    valid = torch.tensor([True, True, True, False], dtype=torch.bool)
    hist = History(
        last_gradient=g_prev,
        last_update=s_prev,
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        krylov_s=s_m,
        krylov_y=y_m,
        krylov_valid=valid,
        krylov_ptr=torch.tensor([3], dtype=torch.long),
    )
    _, _, _, _, _, _, _, u_sub, g_rem, d_inv_sqrt = net._krylov_prepare_single(
        g, pinned, hist, positions=None, hessian6=h6
    )
    assert bool(torch.isfinite(u_sub).all())
    g_d = float((d_inv_sqrt * g[0].double().masked_fill(pinned[:, None], 0.0)).norm().item())
    gr_d = float((d_inv_sqrt * g_rem).norm().item())
    assert gr_d < 0.25 * g_d + 1e-10
    assert float((u_sub * g[0].double()).sum().item()) <= 1e-12


# ---------------------------------------------------------------------------
# 5. Krylov trust-region & posterior overshoot backtrack (9b571cf, 314bc8f, 794c46d, 1c2437c, 56a7630)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    is_boundary=st.booleans(),
    overshoot_mult=st.floats(min_value=2.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_prop_krylov_trust_and_backtrack_frame_boundary_and_retraction(
    n: int, seed: int, is_boundary: bool, overshoot_mult: float
) -> None:
    """Commits 9b571cf, 314bc8f, 794c46d & 1c2437c: backtrack retracts on same-frame valley overshoot and never fires on frame boundary."""
    gen = torch.Generator().manual_seed(seed)
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0, hessian_features="diag3x3", krylov_dim=4
    ).eval()
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True

    s_prev = torch.randn((1, n, 3), generator=gen) * 0.01
    s_prev[:, pinned] = 0.0
    if float(s_prev.norm()) < 1e-5:
        s_prev[0, 1, 0] = 0.01
    # Construct strong valley crossing: g_prev points along -s_prev (downhill), g_cur points along +overshoot_mult * s_prev
    g_prev = -10.0 * s_prev
    g_cur = (10.0 * overshoot_mult) * s_prev
    u_prop = -0.5 * s_prev
    log_scale = torch.zeros((1, 1, 3), dtype=torch.float32)
    hist = History(
        last_gradient=g_prev,
        last_update=s_prev,
        log_scale=log_scale,
        latent=None,
    )
    p_newton = (-0.01 * g_cur[0]).masked_fill(pinned[:, None], 0.0)
    u_out, ls_out, did_bt, _ = net._apply_krylov_trust_and_backtrack_single(
        u_prop,
        log_scale,
        g_cur,
        hist,
        pinned,
        p_newton,
        has_valid_krylov=torch.tensor(False),
        is_frame_boundary=torch.tensor(is_boundary),
    )
    assert bool(torch.isfinite(u_out).all()) and bool(torch.isfinite(ls_out).all())
    assert bool((u_out[:, pinned] == 0.0).all())
    if is_boundary:
        assert not bool(did_bt.item()), "Frame boundary must never trigger backtrack along previous frame's step"
    else:
        assert bool(did_bt.item()), "Strong same-frame valley crossing with >25% gradient spike must backtrack"
        # Retraction points strictly opposite s_prev and never overshoots past -s_prev
        dot_s = float((u_out * s_prev).sum().item())
        assert dot_s < 0.0
        assert float(u_out.norm().item()) <= float(s_prev.norm().item()) * (1.0 + 1e-4)


# ---------------------------------------------------------------------------
# 6 & 7. SA-AMG 1D rod degree filter & 2D planar O(3) normal detection (52e6cf5, ceba199, 6d2d72e)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    log10_contrast=st.floats(min_value=7.5, max_value=9.0, allow_nan=False, allow_infinity=False),
    n_valid=st.integers(min_value=0, max_value=6),
)
def test_prop_extreme_contrast_symmetry_gated_lbfgs_safety(
    seed: int, log10_contrast: float, n_valid: int
) -> None:
    """Commits 859aa7b (PR #10) & 2dae71f (PR #31): under kappa_tr > 1e7, asymmetric shock secants stay finite and descending."""
    torch.manual_seed(seed)
    graph, x_rest = _make_3d_lattice_graph(2, 2, 2)
    n = int(x_rest.shape[0])
    m = 8
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    m_diag = torch.ones(n, dtype=torch.float32)
    stiff = torch.full((n,), 1e2, dtype=torch.float64)
    stiff[1] = 1e2 * (10.0**log10_contrast)
    h6 = torch.zeros((n, 6), dtype=torch.float32)
    h6[:, :3] = (stiff + 1.0).float()[:, None]
    g = torch.randn((n, 3), dtype=torch.float32) * stiff.sqrt().float()[:, None]
    g[pinned] = 0.0

    # Deliberately asymmetric shock secants
    s_m = torch.randn((m, n, 3), dtype=torch.float64) * 1e-3
    y_m = torch.randn((m, n, 3), dtype=torch.float64) * 1e2
    s_m[:, pinned] = 0.0
    y_m[:, pinned] = 0.0
    valid = torch.zeros((m,), dtype=torch.bool)
    if n_valid > 0:
        valid[:n_valid] = True
    cache = SAAMGStateCache()
    u, _ = sa_amg_lbfgs_step(
        raw_gradient=g,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,
        x_rest=x_rest,
        S_m=s_m,
        Y_m=y_m,
        valid=valid,
        ptr=torch.tensor([n_valid % m], dtype=torch.long),
        is_frame_boundary=torch.tensor(False),
        cache=cache,
    )
    assert bool(torch.isfinite(u).all())
    assert bool((u[pinned] == 0.0).all())
    assert float((u.double() * g.double()).sum().item()) <= 1e-8


# ---------------------------------------------------------------------------
# 11. ClothIPC C^2 tangential friction SPD 3x3 Hessian (34d8f77, PR #23 PROB-003)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
@pytest.mark.parametrize("scene_id", L2_MVP_SCENE_IDS)
def test_prop_hoi_bench_adjacency_exact_cliques_and_zero_spurious_balljoints(scene_id: str) -> None:
    """Commit f4bb445 (PR #29): HOIBenchProblem.adjacency contains strictly structural edges — zero spurious BallJoints."""
    problem = _get_hoi_problem(scene_id)
    n = int(problem.initial_positions.shape[0])
    graph = MultigridOptimizer().build_graph(problem.adjacency, n)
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


@pytest.mark.cpu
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
# 16. Negative-curvature-only Powell secant damping & 1D quadratic step (17f55e1, PR #30)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    n=st.integers(min_value=4, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
    damp=st.floats(min_value=0.05, max_value=0.4, allow_nan=False, allow_infinity=False),
)
def test_prop_powell_damped_secant_preserves_spd_and_rescues_indefinite(
    n: int, seed: int, damp: float
) -> None:
    """Commit 17f55e1 (PR #30): powell_damped_secant leaves SPD secants untouched and strictly rescues negative curvature."""
    gen = torch.Generator().manual_seed(seed)
    s = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    if float(s.norm()) < 1e-4:
        s[0, 0] = 1.0
    hs = (torch.rand((n, 1), generator=gen, dtype=torch.float64) + 0.5) * s  # s^T hs > 0

    # Negative-curvature-only mode (damp=0.0, PR #30 fix): ANY valid SPD secant (s^T y > 0) is untouched bit-for-bit
    y_spd = 0.01 * hs + torch.randn((n, 3), generator=gen, dtype=torch.float64) * 1e-4
    if float((s * y_spd).sum()) <= 0.0:
        y_spd = 0.01 * hs
    y_out_nc, sy_nc = powell_damped_secant(s, y_spd, hs, damp=0.0)
    assert torch.equal(y_out_nc, y_spd)
    assert torch.isclose(sy_nc, (s * y_spd).sum(), rtol=1e-12, atol=1e-12)

    # General Powell mode (damp > 0): secants with s^T y >= damp * s^T H s are untouched bit-for-bit
    y_above = (damp + 0.1) * hs
    y_out_ab, sy_ab = powell_damped_secant(s, y_above, hs, damp=damp)
    assert torch.equal(y_out_ab, y_above)
    assert torch.isclose(sy_ab, (s * y_above).sum(), rtol=1e-12, atol=1e-12)

    # Indefinite / negative-curvature secant (s^T y <= 0) must be rescued to s^T y_out >= damp * s^T H s > 0
    y_neg = -0.5 * hs
    y_resc, sy_neg = powell_damped_secant(s, y_neg, hs, damp=damp)
    assert not torch.equal(y_resc, y_neg)
    assert torch.isclose(sy_neg, (s * y_resc).sum(), rtol=1e-10, atol=1e-10)
    assert float(sy_neg.item()) >= damp * float((s * hs).sum().item()) * (1.0 - 1e-6)
    assert float(sy_neg.item()) > 0.0

    # 1D quadratic step length stays strictly inside [alpha_min, alpha_max]
    alpha = quad_cubic_step_length(
        torch.tensor(10.0), torch.tensor(-2.0), torch.tensor(9.5), alpha_min=0.05, alpha_max=3.0
    )
    assert 0.05 <= float(alpha.item()) <= 3.0


# ---------------------------------------------------------------------------
# 17. cuSOLVER-free cyclic Jacobi 3x3 eigh & krylov_cotrain preconditioning (c83abab, PR #15)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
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

    # krylov_cotrain anisotropic 3x3 preconditioning & solve_sym3x3_blocks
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


@pytest.mark.cpu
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


@pytest.mark.cpu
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


# ---------------------------------------------------------------------------
# 20. Tiered Pareto anti-seesaw gate (be930e3, ce5f8e1, PR #13/#14 PROB-005)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    inc_nonlin=st.floats(min_value=2.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    inc_fric=st.floats(min_value=2.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    inc_manip=st.floats(min_value=2.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    inc_contact=st.floats(min_value=1.0, max_value=1.2, allow_nan=False, allow_infinity=False),
    manip_regress_mult=st.floats(min_value=1.15, max_value=3.0, allow_nan=False, allow_infinity=False),
    fric_improve_mult=st.floats(min_value=0.1, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_prop_tiered_pareto_gate_blocks_seesaw_and_allows_valid_wins(
    inc_nonlin: float,
    inc_fric: float,
    inc_manip: float,
    inc_contact: float,
    manip_regress_mult: float,
    fric_improve_mult: float,
) -> None:
    """Commits be930e3 & ce5f8e1 (PR #13/#14, PROB-005): any >10% regression on a non-green group blocks KEEP (no t007 seesaw)."""
    inc_ratios = {
        "nonlin_lowfreq": inc_nonlin,
        "contact_filter": inc_contact,
        "friction_time": inc_fric,
        "manip": inc_manip,
    }
    inc_gm = math.prod(inc_ratios.values()) ** 0.25
    incumbent = _ar.ScoreBreakdown(
        core13_pass_k15=True,
        core13_pass_k30=True,
        core13_violations=0,
        ext10_pass_k15=True,
        ext10_pass_k30=True,
        ext10_violations_k15=0,
        ext10_violations_k30=0,
        ext10_newton_ratios_k30=inc_ratios,
        ext10_newton_parity_gm_k30=inc_gm,
        n_groups_le_2x_newton_k30=1,
        composite_score=inc_gm,
    )

    # Seesaw candidate: hugely improves friction_time so scalar composite_score drops, but regresses manip >10%
    seesaw_ratios = dict(inc_ratios)
    seesaw_ratios["friction_time"] = max(1.0, inc_fric * fric_improve_mult)
    seesaw_ratios["manip"] = inc_manip * manip_regress_mult
    seesaw_gm = math.prod(seesaw_ratios.values()) ** 0.25
    seesaw_cand = _ar.ScoreBreakdown(
        core13_pass_k15=True,
        core13_pass_k30=True,
        core13_violations=0,
        ext10_pass_k15=True,
        ext10_pass_k30=True,
        ext10_violations_k15=0,
        ext10_violations_k30=0,
        ext10_newton_ratios_k30=seesaw_ratios,
        ext10_newton_parity_gm_k30=seesaw_gm,
        n_groups_le_2x_newton_k30=2 if seesaw_ratios["friction_time"] <= 2.0 else 1,
        composite_score=min(seesaw_gm, inc_gm * 0.6),
    )
    viols = _ar.check_tiered_pareto_guard(seesaw_cand, incumbent)
    assert len(viols) >= 1, "Seesaw >10% regression on non-green group must be flagged"
    decision, _, _ = _ar.decide_ratchet(seesaw_cand, incumbent)
    assert decision != "KEEP", f"Seesaw candidate must NEVER be promoted to KEEP (got {decision})"

    # Clean win: strictly improves friction_time >15%, keeps green contact_filter <= 1.5, zero other regression
    win_ratios = dict(inc_ratios)
    win_ratios["contact_filter"] = min(1.45, inc_contact + 0.1)
    win_ratios["friction_time"] = max(1.0, inc_fric * 0.5)
    win_gm = math.prod(win_ratios.values()) ** 0.25
    win_cand = _ar.ScoreBreakdown(
        core13_pass_k15=True,
        core13_pass_k30=True,
        core13_violations=0,
        ext10_pass_k15=True,
        ext10_pass_k30=True,
        ext10_violations_k15=0,
        ext10_violations_k30=0,
        ext10_newton_ratios_k30=win_ratios,
        ext10_newton_parity_gm_k30=win_gm,
        n_groups_le_2x_newton_k30=sum(1 for v in win_ratios.values() if v <= 2.0),
        composite_score=inc_gm * 0.8,
    )
    assert _ar.check_tiered_pareto_guard(win_cand, incumbent) == []
    win_decision, _, _ = _ar.decide_ratchet(win_cand, incumbent)
    assert win_decision == "KEEP"


# ---------------------------------------------------------------------------
# 21. Extreme-contrast (kappa_tr > 1e7) SA-AMG 0.02m step cap (5ab9705, PR #33)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@_PROP_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    log10_contrast=st.floats(min_value=7.5, max_value=9.5, allow_nan=False, allow_infinity=False),
    grad_scale=st.floats(min_value=1e2, max_value=1e5, allow_nan=False, allow_infinity=False),
)
def test_prop_extreme_contrast_sa_amg_step_cap_0p02m(
    seed: int, log10_contrast: float, grad_scale: float
) -> None:
    """Commit 5ab9705 (PR #33): free-vertex kappa_tr > 1e7 caps SA-AMG vertex step norm at <=0.02m even without contact."""
    torch.manual_seed(seed)
    graph, x_rest = _make_3d_lattice_graph(2, 2, 2)
    n = int(x_rest.shape[0])
    m = 4
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0, hessian_features="diag3x3", krylov_dim=m
    ).eval()
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    m_diag = torch.ones(n, dtype=torch.float32)

    stiff = torch.full((n,), 1e2, dtype=torch.float64)
    stiff[1] = 1e2 * (10.0**log10_contrast)
    h6 = torch.zeros((n, 6), dtype=torch.float32)
    h6[:, :3] = (stiff + 1.0).float()[:, None]

    # Large gradient on soft free vertices so unclipped Newton/AMG step far exceeds 0.02m
    g = torch.randn((1, n, 3), dtype=torch.float32) * grad_scale
    g[:, 1] *= 1e-3  # keep stiff vertex moderate
    g[:, pinned] = 0.0
    u_nn = torch.zeros_like(g)
    hist = History(
        last_gradient=g.clone(),
        last_update=torch.zeros_like(g),
        log_scale=torch.zeros((1, 1, 3)),
        latent=None,
        positions=x_rest[None].clone(),
    )
    p_out, _ = net._sa_amg_combine_single(
        u_nn=u_nn,
        raw_gradient=g,
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,
        history=hist,
        S_m=torch.zeros((m, n, 3), dtype=torch.float64),
        Y_m=torch.zeros((m, n, 3), dtype=torch.float64),
        valid=torch.zeros((m,), dtype=torch.bool),
        ptr=torch.zeros((1,), dtype=torch.long),
        is_frame_boundary=torch.tensor(False),
        positions=x_rest[None],
    )
    assert bool(torch.isfinite(p_out).all())
    assert bool((p_out[:, pinned] == 0.0).all())
    max_step = float(p_out[0].norm(dim=-1).amax().item())
    assert max_step <= 0.02 + 1e-5, f"Extreme contrast step norm {max_step:.5f} exceeded 0.02m cap"
