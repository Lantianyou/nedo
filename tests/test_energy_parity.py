"""Cross-implementation parity for duplicated energies (Stable Neo-Hookean tets, ground/friction, IPC barrier).

Every NeDO energy that exists in more than one implementation is evaluated on identical inputs
(seeded random, Hypothesis-fuzzed, and deliberately near-degenerate: inverted / flattened tets,
``d -> 0+``, ``d`` at and just below ``d_hat``, the ``d_min`` branch point) and the implementations
are required to agree to a dtype-appropriate tolerance.

Several implementations live inside the locked exam's transitive import closure (see
``scripts/research/exam_closure.py``) and are frozen, so a disagreement is never "fixed" here: it is
recorded as a ``pytest.mark.xfail(strict=True)`` FINDING whose reason states the exact discrepancy.
A strict xfail turns into a failure the moment someone changes either side, forcing a human review.

Implementations covered
-----------------------
Stable Neo-Hookean (+ inertia, gravity, ground penalty, ground Coulomb friction):
  * ``physics.coupled._tet_energy_f64``                 torch f64, autograd (exam reference energy)
  * ``energy.tet_hessian._snh_energy_grad_f64``         torch f64 analytic energy / grad / block Hessian
  * ``energy.tet_hessian._snh_hvp_f64``                 torch f64 analytic Hessian-vector product
  * ``energy.tet_hessian._tet_eval_het_kernel`` (+ ``_vertex_inertia_ground_kernel``,
    ``_batched_vertex_inertia_ground_kernel``)          Warp f32, used by the learned solver
  * ``energy.tet._tet_energy`` / ``_tet_gradient``      Warp f32, homogeneous material
IPC log-barrier:
  * ``energy.contact.ipc_contact_potential``            Warp f32 ``(phi, -phi')``
  * ``energy.cloth_hessian._ipc_contact_stiffness``     Warp f32 ``phi''``
  * ``physics.abd.surface_ipc.ipc_barrier_derivatives`` torch ``(phi, phi', phi'')``
  * ``numerics.barrier.ipc_barrier_derivatives``        canonical torch copy
  * ``bench_v2.problem._ipc_potential_f64``             locked exam copy ``(phi, -phi')``
  * ``bench_hoi.physics_hoi.ipc_normal_stiffness_f64``  torch ``phi''``
  * ``physics.abd.servo._c2_log_barrier_one_sided``     torch pure barrier (no continuation)
  * ``nn.fused.batched_hoi._ipc_barrier_val_grad_hess`` Warp f32, absolute gap clamp
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from examples.scenes import _cuboid_tets
from nedo.bench_hoi.physics_hoi import ipc_normal_stiffness_f64
from nedo.bench_v2.problem import _ipc_potential_f64
from nedo.energy.cloth_hessian import _ipc_contact_stiffness
from nedo.energy.contact import ipc_contact_potential
from nedo.energy.tet import _tet_energy, _tet_gradient
from nedo.energy.tet_hessian import (
    _batched_vertex_inertia_ground_kernel,
    _snh_energy_grad_f64,
    _snh_hvp_f64,
    _tet_eval_het_kernel,
    _vertex_inertia_ground_kernel,
    compute_tet_dm_and_volume,
)
from nedo.nn.fused.batched_hoi import _ipc_barrier_val_grad_hess
from nedo.numerics.barrier import ipc_barrier_derivatives as canonical_ipc_barrier
from nedo.physics.abd.servo import _c2_log_barrier_one_sided
from nedo.physics.abd.surface_ipc import ipc_barrier_derivatives as surface_ipc_barrier
from nedo.physics.coupled import _tet_energy_f64

_HAS_CUDA = torch.cuda.is_available()
WARP_DEVICES = [
    pytest.param("cpu", id="warp-cpu"),
    pytest.param("cuda", id="warp-cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(not _HAS_CUDA, reason="CUDA")]),
]
_FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """``max|a - b| / max(max|b|, tiny)`` in float64."""
    a64, b64 = a.double(), b.double()
    return float((a64 - b64).abs().max() / b64.abs().max().clamp_min(1e-300))


def _assert_close(a: torch.Tensor, b: torch.Tensor, *, rtol: float, atol: float | torch.Tensor, what: str) -> None:
    a64, b64 = a.double(), b.double()
    err = (a64 - b64).abs()
    bound = atol + rtol * b64.abs()
    worst = int(torch.argmax(err - bound))
    assert bool((err <= bound).all()), (
        f"{what}: max abs err {float(err.max()):.3e}, max rel err {_rel_err(a, b):.3e}; worst idx {worst}: "
        f"{float(a64.reshape(-1)[worst])!r} vs {float(b64.reshape(-1)[worst])!r} (rtol={rtol:.1e})"
    )


# =============================================================================================
# Stable Neo-Hookean tets + inertia / gravity / ground / friction
# =============================================================================================


def _tet_problem(
    *,
    seed: int,
    mode: str = "generic",
    friction: float = 0.0,
    friction_eps: float = 0.01,
    ground: bool = True,
    dtype: torch.dtype = torch.float64,
) -> SimpleNamespace:
    """Small heterogeneous SNH problem; ``mode`` in {generic, inverted, flat, rest}.

    The bottom layer penetrates the ground (``ground_y = 0``, radius 2 mm) and the ``current`` positions
    are tangentially offset so ground vertices sit in both the stick (< eps) and slip (> eps) regimes.
    """
    g = torch.Generator().manual_seed(seed)
    rest_np, tets_np = _cuboid_tets(3, 2, 2, 0.05)
    rest = torch.as_tensor(rest_np, dtype=torch.float64)
    tets = torch.as_tensor(tets_np, dtype=torch.int64)
    n, m = len(rest), len(tets)
    dm_inv, vol = compute_tet_dm_and_volume(rest, tets)
    young = torch.where(torch.arange(m) % 2 == 0, 1e5, 1e7).double()
    nu = torch.linspace(0.30, 0.495, m, dtype=torch.float64)
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
    density = torch.linspace(500.0, 2000.0, m, dtype=torch.float64)
    mass = torch.zeros(n, dtype=torch.float64)
    for c in range(4):
        mass.index_add_(0, tets[:, c], vol * density / 4.0)

    a = torch.eye(3, dtype=torch.float64) + 0.15 * torch.randn((3, 3), generator=g, dtype=torch.float64)
    x = rest @ a.T + 0.004 * torch.randn((n, 3), generator=g, dtype=torch.float64)
    if mode == "inverted":
        x[:, 0] = -x[:, 0]  # det F < 0 for every tet
    elif mode == "flat":
        x[:, 2] = 1e-4 * x[:, 2]  # nearly zero-volume current configuration
    elif mode == "rest":
        x = rest.clone()
    x[:, 1] += 0.001 - x[:, 1].min()  # lowest vertex 1 mm above the ground: inside the 2 mm penalty band
    inertial = x + 0.003 * torch.randn((n, 3), generator=g, dtype=torch.float64)
    slip = 4e-4 * torch.rand((n,), generator=g, dtype=torch.float64)  # eps = 0.01 / 60 = 1.67e-4
    theta = 2.0 * math.pi * torch.rand((n,), generator=g, dtype=torch.float64)
    current = x.clone()
    current[:, 0] -= slip * torch.cos(theta)
    current[:, 2] -= slip * torch.sin(theta)

    p = SimpleNamespace(
        x=x.to(dtype), inertial=inertial.to(dtype), current=current.to(dtype), tets=tets,
        dm_inv=dm_inv.to(dtype), volume=vol.to(dtype), tet_mu=mu.to(dtype), tet_lam=lam.to(dtype),
        vertex_mass=mass.to(dtype), dt=1.0 / 60.0, gravity=9.81, has_ground=ground, ground_y=0.0,
        ground_radius=0.002, ground_k=5000.0, friction=friction, friction_eps=friction_eps,
    )
    return p


def _as_f64(p: SimpleNamespace) -> SimpleNamespace:
    """Same problem with every tensor promoted to float64 (keeps f32-rounded values bit-for-bit)."""
    q = SimpleNamespace(**vars(p))
    for k, v in vars(p).items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            setattr(q, k, v.double())
    return q


def _coupled_energy(p: SimpleNamespace, x: torch.Tensor) -> torch.Tensor:
    return _tet_energy_f64(p, x, p.inertial, p.current)


def _snh(p: SimpleNamespace, x: torch.Tensor | None = None):
    return _snh_energy_grad_f64(
        p.x if x is None else x, p.inertial, p.current, p.tets, p.dm_inv, p.volume, p.tet_mu, p.tet_lam,
        p.vertex_mass, p.dt, p.gravity, p.has_ground, p.ground_y, p.ground_radius, p.ground_k,
        friction=p.friction, friction_eps=p.friction_eps,
    )


def _autograd_energy_grad(p: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
    x = p.x.detach().clone().requires_grad_(True)
    e = _coupled_energy(p, x)
    (g,) = torch.autograd.grad(e, x)
    return e.detach(), g


def _autograd_hessian(p: SimpleNamespace) -> torch.Tensor:
    n = len(p.x)
    h = torch.autograd.functional.hessian(lambda flat: _coupled_energy(p, flat.reshape(n, 3)), p.x.reshape(-1))
    return h.reshape(n, 3, n, 3)


def _diag_blocks_h6(h: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(h.shape[0])
    b = h[idx, :, idx, :]  # (n, 3, 3)
    return torch.stack((b[:, 0, 0], b[:, 1, 1], b[:, 2, 2], b[:, 0, 1], b[:, 0, 2], b[:, 1, 2]), dim=-1)


TET_MODES = ["generic", "inverted", "flat", "rest"]


@pytest.mark.parametrize("mode", TET_MODES)
@pytest.mark.parametrize("friction", [0.0, 0.5])
def test_snh_energy_coupled_vs_tet_hessian(mode: str, friction: float) -> None:
    """``coupled._tet_energy_f64`` and ``tet_hessian._snh_energy_grad_f64`` agree on the energy (f64)."""
    p = _tet_problem(seed=11, mode=mode, friction=friction)
    e_c = _coupled_energy(p, p.x)
    e_t, _, _, _ = _snh(p)
    _assert_close(e_t, e_c, rtol=1e-12, atol=0.0, what=f"SNH energy ({mode}, friction={friction})")


@pytest.mark.parametrize("mode", TET_MODES)
def test_snh_gradient_matches_autograd_of_coupled_energy(mode: str) -> None:
    """Without friction the analytic gradient equals autograd of the exam's f64 energy."""
    p = _tet_problem(seed=12, mode=mode, friction=0.0)
    _, g_ref = _autograd_energy_grad(p)
    _, g, _, _ = _snh(p)
    _assert_close(g, g_ref, rtol=1e-10, atol=1e-10 * float(g_ref.abs().max()), what=f"SNH grad ({mode})")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING snh-friction-grad: tet_hessian._snh_energy_grad_f64 (and the Warp _vertex_inertia_ground_kernel) "
        "omit d(E_fric)/dy. Their friction energy uses the *current* normal load f_lim = mu * k * pen(y)^2 "
        "(same as coupled._tet_energy_f64) but the gradient treats the load as lagged, so for penetrating "
        "vertices with friction > 0 the y-gradient differs from autograd of the energy by "
        "mu * 2k * pen * phi(|u_t|). The learned solver's gradient is thus inconsistent with the exam energy."
    ),
)
def test_snh_friction_gradient_matches_autograd_of_coupled_energy() -> None:
    p = _tet_problem(seed=13, friction=0.5)
    _, g_ref = _autograd_energy_grad(p)
    _, g, _, _ = _snh(p)
    _assert_close(g, g_ref, rtol=1e-10, atol=1e-10 * float(g_ref.abs().max()), what="SNH+friction grad")


@pytest.mark.parametrize("mode", TET_MODES)
def test_snh_block_hessian_matches_autograd_diagonal_blocks(mode: str) -> None:
    """The 3x3 vertex blocks of ``_snh_energy_grad_f64`` are the exact Hessian diagonal blocks (no friction).

    For SNH, ``det F`` is affine in any single vertex position, so the diagonal blocks really are exact
    (``vol * (mu |w_a|^2 I + lam (C w_a)(C w_a)^T)``) even for inverted tets.
    """
    p = _tet_problem(seed=14, mode=mode, friction=0.0)
    h_ref = _diag_blocks_h6(_autograd_hessian(p))
    _, _, h6, _ = _snh(p)
    _assert_close(h6, h_ref, rtol=1e-10, atol=1e-10 * float(h_ref.abs().max()), what=f"SNH block Hessian ({mode})")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING snh-friction-h6: _snh_energy_grad_f64's 'exact' block Hessian adds s = f_lim/|u_t| to both "
        "tangential diagonal entries in slip (exact: s * (I - t t^T), rank-1 deficient) and drops the "
        "load-dependence cross terms d2E_fric/dx dy; it is a PSD preconditioner, not the exact Hessian."
    ),
)
def test_snh_friction_block_hessian_matches_autograd() -> None:
    p = _tet_problem(seed=15, friction=0.5)
    h_ref = _diag_blocks_h6(_autograd_hessian(p))
    _, _, h6, _ = _snh(p)
    _assert_close(h6, h_ref, rtol=1e-8, atol=1e-8 * float(h_ref.abs().max()), what="SNH+friction block Hessian")


@pytest.mark.parametrize("mode", TET_MODES)
def test_snh_hvp_matches_autograd_hvp(mode: str) -> None:
    """``_snh_hvp_f64`` equals the autograd Hessian-vector product of the coupled energy (no friction)."""
    p = _tet_problem(seed=16, mode=mode, friction=0.0)
    v = torch.randn(p.x.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    n = len(p.x)
    _, hv_ref = torch.autograd.functional.hvp(
        lambda flat: _coupled_energy(p, flat.reshape(n, 3)), p.x.reshape(-1), v.reshape(-1)
    )
    _, _, _, cache = _snh(p)
    hv = _snh_hvp_f64(
        v, p.x, cache, p.tets, p.dm_inv, p.volume, p.tet_mu, p.tet_lam, p.has_ground, p.ground_y,
        p.ground_radius, p.ground_k, current=p.current, dt=p.dt, friction=p.friction, friction_eps=p.friction_eps,
    )
    hv_ref = hv_ref.reshape(n, 3)
    _assert_close(hv, hv_ref, rtol=1e-9, atol=1e-9 * float(hv_ref.abs().max()), what=f"SNH HVP ({mode})")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING snh-friction-zero-eps: with friction_eps = 0 and 0 < |u_t| <= 1e-12, coupled._tet_energy_f64 "
        "treats the vertex as frictionless (in_slip requires |u_t|^2 > 1e-24 -> zero tangential gradient) while "
        "tet_hessian._snh_energy_grad_f64 / the Warp kernel apply the full Coulomb force f_lim * u_t/|u_t| "
        "(in_slip requires only |u_t| > 0)."
    ),
)
def test_snh_zero_eps_friction_tiny_slip_gradients_agree() -> None:
    p = _tet_problem(seed=17, friction=0.6, friction_eps=0.0)
    p.current = p.x.clone()
    p.current[:, 0] -= 1e-13
    _, g_ref = _autograd_energy_grad(p)
    _, g, _, _ = _snh(p)
    tangential = [0, 2]
    _assert_close(g[:, tangential], g_ref[:, tangential], rtol=1e-8, atol=1e-12, what="zero-eps tangential grad")


# ---- Warp float32 kernels vs the float64 references ---------------------------------------------


def _warp_eval(p32: SimpleNamespace, device: str, *, batched_vertex: bool = False, with_tets: bool = True):
    """Run the learned-solver Warp kernels exactly as ``HeterogeneousTetSystem.eval_all`` does.

    The tet kernel scatters with ``wp.atomic_add``; on CUDA the summation order (hence the last bits of
    ``grad``/``hess6``) is not deterministic, so only ``with_tets=False`` results are bitwise reproducible.
    """
    wp.init()
    dev = torch.device(device)
    n, m = len(p32.x), len(p32.tets)

    def t(v):
        return v.to(dev).contiguous()

    x, inert, cur = t(p32.x), t(p32.inertial), t(p32.current)
    v_e = torch.empty(n, device=dev)
    t_e = torch.empty(m, device=dev)
    grad = torch.empty((n, 3), device=dev)
    hess6 = torch.empty((n, 6), device=dev)
    v3 = wp.vec3
    if batched_vertex:
        ones = torch.ones(n, device=dev)
        wp.launch(
            _batched_vertex_inertia_ground_kernel, n, device=device,
            inputs=[
                wp.from_torch(x, dtype=v3), wp.from_torch(inert, dtype=v3), wp.from_torch(cur, dtype=v3),
                wp.from_torch(t(p32.vertex_mass)), wp.from_torch(ones * p32.dt), wp.from_torch(ones * p32.gravity),
                wp.from_torch(torch.full((n,), int(p32.has_ground), dtype=torch.int32, device=dev)),
                wp.from_torch(ones * p32.ground_y), p32.ground_radius, p32.ground_k, 1, 1, 1,
                wp.from_torch(v_e), wp.from_torch(grad, dtype=v3), wp.from_torch(hess6),
            ],
        )
    else:
        wp.launch(
            _vertex_inertia_ground_kernel, n, device=device,
            inputs=[
                wp.from_torch(x, dtype=v3), wp.from_torch(inert, dtype=v3), wp.from_torch(cur, dtype=v3),
                wp.from_torch(t(p32.vertex_mass)), p32.dt, p32.gravity, int(p32.has_ground), p32.ground_y,
                p32.ground_radius, p32.ground_k, p32.friction, p32.friction_eps, 1, 1, 1,
                wp.from_torch(v_e), wp.from_torch(grad, dtype=v3), wp.from_torch(hess6),
            ],
        )
    if with_tets:
        wp.launch(
            _tet_eval_het_kernel, m, device=device,
            inputs=[
                wp.from_torch(x, dtype=v3), wp.from_torch(t(p32.tets).to(torch.int32)),
                wp.from_torch(t(p32.dm_inv), dtype=wp.mat33), wp.from_torch(t(p32.volume)),
                wp.from_torch(t(p32.tet_mu)), wp.from_torch(t(p32.tet_lam)), 1, 1, 1,
                wp.from_torch(t_e), wp.from_torch(grad, dtype=v3), wp.from_torch(hess6),
            ],
        )
    else:
        t_e.zero_()
    wp.synchronize_device(device)
    return v_e.cpu(), t_e.cpu(), grad.cpu(), hess6.cpu()


# float32 tolerance budget: inputs are the *same* f32-rounded values in both paths, so only arithmetic
# rounding differs (~6e-8 per op). Energies sum terms of mixed sign; we bound the error relative to the
# sum of absolute contributions. Hessian blocks are sums of PSD terms, bounded relative to the largest
# entry. Gradients cancel catastrophically near rest for nearly incompressible tets (lam ~ 3e8): the
# pressure lam * (J - alpha) carries an f32 rounding error ~ eps32 * lam * |J|, so the per-vertex bound is
# a small multiple of eps32 times the gradient computed from absolute values (see ``_f32_grad_scale``).
_EPS32 = float(torch.finfo(torch.float32).eps)
_F32_E_RTOL = 2e-5
_F32_G_RTOL = 2e-5
_F32_G_ULPS = 64.0


def _f32_grad_scale(p: SimpleNamespace) -> torch.Tensor:
    """Per-vertex magnitude of the terms that cancel in the gradient (abs-value version of the f64 gradient)."""
    x = p.x
    i, j, k, l = p.tets.unbind(-1)
    ds = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)
    f = ds @ p.dm_inv
    f0, f1, f2 = f.unbind(-1)
    cof = torch.stack(
        (torch.linalg.cross(f1, f2, dim=-1), torch.linalg.cross(f2, f0, dim=-1), torch.linalg.cross(f0, f1, dim=-1)),
        dim=-1,
    )
    det = (f0 * cof[..., 0]).sum(-1)
    alpha = 1.0 + p.tet_mu / p.tet_lam
    p_abs = p.tet_mu[:, None, None] * f.abs() + (p.tet_lam * (det.abs() + alpha))[:, None, None] * cof.abs()
    h = (p.volume[:, None, None] * p_abs) @ p.dm_inv.abs().transpose(-1, -2)
    scale = torch.zeros_like(x)
    scale.index_add_(0, i, h.sum(-1))
    for idx, col in ((j, 0), (k, 1), (l, 2)):
        scale.index_add_(0, idx, h[:, :, col])
    w = p.vertex_mass / (p.dt * p.dt)
    scale += w[:, None] * (x.abs() + p.inertial.abs()) + (p.vertex_mass * abs(p.gravity))[:, None]
    return scale


def _f32_energy_scale(p: SimpleNamespace) -> float:
    """Magnitude of the terms that cancel in the total energy (f32 rounding error is ~eps32 times this).

    At rest ``0.5 mu (I_C - 3)``, ``0.5 lam (J - alpha)^2`` and ``-0.5 mu^2 / lam`` cancel to ~0 although each
    is O(mu * vol); likewise ``x - inertial`` cancels inside the inertia term.
    """
    x = p.x
    i, j, k, l = p.tets.unbind(-1)
    f = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1) @ p.dm_inv
    det = torch.linalg.det(f)
    inv_c = (f * f).sum(dim=(-2, -1))
    s = (det - 1.0 - p.tet_mu / p.tet_lam).abs()
    e_t = p.volume * (
        0.5 * p.tet_mu * (inv_c + 3.0) + p.tet_lam * s * (det.abs() + 2.0) + 0.5 * p.tet_mu**2 / p.tet_lam
    )
    diff = (x - p.inertial).norm(dim=-1)
    w = p.vertex_mass / (p.dt * p.dt)
    e_v = 0.5 * w * diff * (diff + 2.0 * (x.norm(dim=-1) + p.inertial.norm(dim=-1)))
    e_v = e_v + p.vertex_mass * abs(p.gravity) * x[:, 1].abs()
    return float(e_t.sum() + e_v.sum()) + 1e-30


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("mode", TET_MODES)
@pytest.mark.parametrize("friction", [0.0, 0.5])
def test_warp_het_tet_kernels_match_f64(device: str, mode: str, friction: float) -> None:
    """Warp ``_vertex_inertia_ground_kernel`` + ``_tet_eval_het_kernel`` (f32) vs ``_snh_energy_grad_f64``.

    Energy and gradient are compared with friction on and off; the gradient comparison uses the f64
    analytic gradient (same lagged-load convention as the kernel, see FINDING snh-friction-grad).
    """
    p32 = _tet_problem(seed=21, mode=mode, friction=friction, dtype=torch.float32)
    v_e, t_e, grad, _ = _warp_eval(p32, device)
    e64, g64, _, _ = _snh(_as_f64(p32))
    scale = _f32_energy_scale(_as_f64(p32))
    e32 = v_e.double().sum() + t_e.double().sum()
    assert abs(float(e32 - e64)) <= _F32_G_ULPS * _EPS32 * scale, f"energy {float(e32)!r} vs {float(e64)!r} ({scale=:.3e})"
    atol = _F32_G_ULPS * _EPS32 * _f32_grad_scale(_as_f64(p32)) + 1e-6 * float(g64.abs().max())
    _assert_close(grad, g64, rtol=0.0, atol=atol, what=f"Warp grad ({mode})")


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("mode", TET_MODES)
def test_warp_het_tet_hessian_matches_f64(device: str, mode: str) -> None:
    p32 = _tet_problem(seed=22, mode=mode, friction=0.0, dtype=torch.float32)
    _, _, _, h6 = _warp_eval(p32, device)
    _, _, h64, _ = _snh(_as_f64(p32))
    _assert_close(h6, h64, rtol=0.0, atol=_F32_G_RTOL * float(h64.abs().max()), what=f"Warp hess6 ({mode})")


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING warp-friction-h6: the Warp _vertex_inertia_ground_kernel adds no friction term to hess6 at all "
        "(stick or slip), while _snh_energy_grad_f64 adds f_lim/eps (stick) or f_lim/|u_t| (slip) to xx/zz, so "
        "the learned solver's block-Jacobi preconditioner differs from solve_newton_pcg's when friction > 0."
    ),
)
def test_warp_friction_hessian_matches_f64(device: str) -> None:
    # Isolate the friction contribution: (friction on) - (friction off) for each implementation.
    p32 = _tet_problem(seed=23, friction=0.5, dtype=torch.float32)
    p32_off = _tet_problem(seed=23, friction=0.0, dtype=torch.float32)
    dh32 = _warp_eval(p32, device, with_tets=False)[3].double() - _warp_eval(p32_off, device, with_tets=False)[3].double()
    dh64 = _snh(_as_f64(p32))[2] - _snh(_as_f64(p32_off))[2]
    assert float(dh64.abs().max()) > 0.0  # the scenario really has frictional ground contacts
    _assert_close(dh32, dh64, rtol=1e-5, atol=1e-6 * float(dh64.abs().max()), what="friction part of hess6")


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_batched_vertex_kernel_matches_single_vertex_kernel(device: str) -> None:
    """``_batched_vertex_inertia_ground_kernel`` == ``_vertex_inertia_ground_kernel`` (no friction).

    Bitwise on CPU; within a few f32 ulps on CUDA.
    """
    p32 = _tet_problem(seed=24, friction=0.0, dtype=torch.float32)
    a = _warp_eval(p32, device, with_tets=False)
    b = _warp_eval(p32, device, batched_vertex=True, with_tets=False)
    if device == "cpu":
        for name, xa, xb in zip(("v_e", "t_e", "grad", "hess6"), a, b):
            assert torch.equal(xa, xb), f"{name}: max diff {float((xa - xb).abs().max()):.3e}"
        return
    # NVRTC contracts the two kernels' expressions into FMAs differently: agreement to a few ulps.
    g_atol = 4 * _EPS32 * _f32_grad_scale(_as_f64(p32))
    _assert_close(a[0], b[0], rtol=4 * _EPS32, atol=0.0, what="v_e")
    _assert_close(a[2], b[2], rtol=0.0, atol=g_atol, what="grad")
    _assert_close(a[3], b[3], rtol=4 * _EPS32, atol=0.0, what="hess6")


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("mode", TET_MODES)
def test_warp_homogeneous_tet_kernels_match_f64(device: str, mode: str) -> None:
    """``energy/tet.py`` Warp kernels (single mu/lam) vs the f64 SNH elastic energy and gradient."""
    wp.init()
    p32 = _tet_problem(seed=25, mode=mode, ground=False, dtype=torch.float32)
    mu, lam = 3.2e4, 1.9e5
    p32.tet_mu = torch.full_like(p32.tet_mu, mu)
    p32.tet_lam = torch.full_like(p32.tet_lam, lam)
    p32.vertex_mass = torch.zeros_like(p32.vertex_mass)  # isolate the elastic term
    dev = torch.device(device)
    x = p32.x.to(dev).contiguous()
    m = len(p32.tets)
    values = torch.empty(m, device=dev)
    grad = torch.zeros_like(x)
    common = [
        wp.from_torch(x, dtype=wp.vec3), wp.from_torch(p32.tets.to(dev, torch.int32).contiguous()),
        wp.from_torch(p32.dm_inv.to(dev).contiguous(), dtype=wp.mat33), wp.from_torch(p32.volume.to(dev).contiguous()),
        mu, lam,
    ]
    wp.launch(_tet_energy, m, inputs=[*common, wp.from_torch(values)], device=device)
    wp.launch(_tet_gradient, m, inputs=[*common, wp.from_torch(grad, dtype=wp.vec3)], device=device)
    wp.synchronize_device(device)
    p64 = _as_f64(p32)
    p64.gravity = 0.0
    e64, g64, _, _ = _snh(p64)
    e32 = values.cpu().double()
    assert abs(float(e32.sum() - e64)) <= _F32_G_ULPS * _EPS32 * _f32_energy_scale(p64)
    atol = _F32_G_ULPS * _EPS32 * _f32_grad_scale(p64) + 1e-6 * float(g64.abs().max())
    _assert_close(grad.cpu(), g64, rtol=0.0, atol=atol, what=f"tet.py grad ({mode})")


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA")
def test_heterogeneous_tet_system_eval_all_matches_kernels() -> None:
    """``HeterogeneousTetSystem.eval_all`` (CUDA wrapper) equals the raw kernel launch sequence.

    Bitwise for the deterministic vertex energies; up to atomic-add reordering for grad/hess6.
    """
    from nedo.energy.tet_hessian import HeterogeneousTetSystem

    p32 = _tet_problem(seed=26, mode="generic", friction=0.5, dtype=torch.float32)
    dev = torch.device("cuda")
    rest_np, tets_np = _cuboid_tets(3, 2, 2, 0.05)
    density = torch.linspace(500.0, 2000.0, len(p32.tets))
    sys = HeterogeneousTetSystem(
        torch.as_tensor(rest_np, dtype=torch.float32, device=dev), p32.tets.to(dev),
        tet_mu=p32.tet_mu.to(dev), tet_lam=p32.tet_lam.to(dev), tet_density=density.to(dev), dt=p32.dt,
        gravity=p32.gravity, has_ground=True, ground_y=p32.ground_y, ground_radius=p32.ground_radius,
        ground_k=p32.ground_k, friction=p32.friction, friction_eps=p32.friction_eps,
    )
    p32.dm_inv, p32.volume, p32.vertex_mass = sys.dm_inv.cpu(), sys.volume.cpu(), sys.vertex_mass.cpu()
    e, g, h6 = sys.eval_all(p32.x.to(dev), p32.inertial.to(dev), p32.current.to(dev), need_hess=True)
    v_e, t_e, grad, hess6 = _warp_eval(p32, "cuda")
    assert e is not None and g is not None and h6 is not None
    assert abs(float(e.cpu().double() - (v_e.sum() + t_e.sum()).double())) <= 4 * _EPS32 * _f32_energy_scale(_as_f64(p32))
    g_atol = 4 * _EPS32 * _f32_grad_scale(_as_f64(p32))
    _assert_close(g.cpu(), grad, rtol=0.0, atol=g_atol, what="eval_all grad")
    _assert_close(h6.cpu(), hess6, rtol=0.0, atol=16 * _EPS32 * float(hess6.abs().max()), what="eval_all hess6")


# =============================================================================================
# IPC log-barrier
# =============================================================================================

# Exactly representable in float32 so the Warp kernels see the same parameters as the f64 references.
D_HAT = 2.0**-10  # ~0.98 mm
STIFF = 8192.0
BARRIER_EPS = 2.0**-7  # d_min = 2^-17
D_MIN = BARRIER_EPS * D_HAT


def _barrier_samples(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Distances covering every branch and the near-degenerate corners."""
    pts = [
        torch.logspace(-12, 0, 400, dtype=torch.float64) * D_HAT,  # d -> 0+ up to d_hat
        torch.linspace(-0.5, 2.0, 301, dtype=torch.float64) * D_HAT,  # negative, inactive (d >= d_hat)
        torch.tensor(
            [0.0, D_MIN, D_MIN * (1 - 1e-6), D_MIN * (1 + 1e-6), D_HAT, D_HAT * (1 - 1e-6), D_HAT * (1 - 1e-3),
             D_HAT * (1 + 1e-6), 1e-30, -1e-30],
            dtype=torch.float64,
        ),
    ]
    return torch.cat(pts).to(dtype)


def test_canonical_barrier_is_bitwise_surface_ipc() -> None:
    """``numerics.barrier`` is a verbatim copy of the frozen ``surface_ipc`` barrier."""
    for dtype in (torch.float64, torch.float32):
        d = _barrier_samples(dtype)
        for params in ((D_HAT, STIFF, BARRIER_EPS), (1e-3, 1e4, 1e-2), (2e-3, 3.0, 1e-3), (0.0, 1.0, 0.1), (1e-3, 0.0, 0.1)):
            for a, b in zip(canonical_ipc_barrier(d, *params), surface_ipc_barrier(d, *params)):
                assert torch.equal(a, b), f"{dtype} {params}: max diff {float((a - b).abs().max()):.3e}"


@pytest.mark.parametrize("params", [(D_HAT, STIFF, BARRIER_EPS), (1e-3, 1e4, 1e-2), (2e-3, 3.0, 1e-3)])
def test_surface_ipc_barrier_matches_exam_ipc_potential(params: tuple[float, float, float]) -> None:
    """``surface_ipc`` (phi, phi') vs the locked exam's ``_ipc_potential_f64`` (phi, load = -phi')."""
    d = _barrier_samples()
    phi, dphi, _ = surface_ipc_barrier(d, *params)
    val, load = _ipc_potential_f64(d, *params)
    _assert_close(phi, val, rtol=1e-13, atol=1e-300, what="phi")
    _assert_close(-dphi, load, rtol=1e-13, atol=1e-300, what="phi'")


@_FAST
@given(
    u=st.floats(min_value=-0.5, max_value=0.999999, allow_nan=False),
    log_eps=st.floats(min_value=-4.0, max_value=-1.0),
)
def test_barrier_derivatives_are_consistent(u: float, log_eps: float) -> None:
    """phi' and phi'' of the canonical barrier are the autograd derivatives of phi and phi' (C^2)."""
    d_hat, k, eps = 1e-3, 1e4, 10.0**log_eps
    d = torch.tensor([u * d_hat], dtype=torch.float64, requires_grad=True)
    phi, dphi, d2phi = canonical_ipc_barrier(d, d_hat, k, eps)
    (g1,) = torch.autograd.grad(phi.sum(), d, create_graph=True)
    (g2,) = torch.autograd.grad(dphi.sum(), d)
    _assert_close(g1.detach(), dphi.detach(), rtol=1e-11, atol=1e-9, what="d phi / dd")
    _assert_close(g2, d2phi.detach(), rtol=1e-11, atol=1e-6, what="d phi' / dd")


def test_barrier_is_c2_at_d_min() -> None:
    d = torch.tensor([D_MIN * (1 - 1e-12), D_MIN, D_MIN * (1 + 1e-12)], dtype=torch.float64)
    for arr in canonical_ipc_barrier(d, D_HAT, STIFF, BARRIER_EPS):
        assert _rel_err(arr[[0, 2]], arr[[1, 1]]) < 1e-9


def test_bench_hoi_normal_stiffness_matches_canonical() -> None:
    d = _barrier_samples()
    for params in ((D_HAT, STIFF, BARRIER_EPS), (1e-3, 1e4, 1e-2), (2e-3, 3.0, 1e-3), (-1.0, 1.0, 0.1)):
        _assert_close(
            ipc_normal_stiffness_f64(d, *params), canonical_ipc_barrier(d, *params)[2], rtol=1e-14, atol=0.0,
            what=f"physics_hoi phi'' {params}",
        )


def test_servo_one_sided_barrier_matches_canonical_above_d_min() -> None:
    """``servo._c2_log_barrier_one_sided`` with ``k = stiffness / 3`` equals the canonical barrier on [d_min, d_hat).

    Below ``d_min`` it is a pure barrier by design (no continuation; ``+inf`` for ``d <= 0``).
    """
    d = _barrier_samples()
    k = torch.full_like(d, STIFF / 3.0)
    e, d1, d2 = _c2_log_barrier_one_sided(d, k, torch.full_like(d, D_HAT), torch.ones_like(d, dtype=torch.bool))
    phi, dphi, d2phi = canonical_ipc_barrier(d, D_HAT, STIFF, BARRIER_EPS)
    sel = d >= D_MIN
    # Algebraically identical; servo writes phi'' as 2 ln r + 3 - 2/r - 1/r^2, which cancels as d -> d_hat,
    # so the absolute error is bounded relative to the largest active value.
    for got, ref, name in ((e, phi, "e"), (d1, dphi, "e'"), (d2, d2phi, "e''")):
        _assert_close(got[sel], ref[sel], rtol=1e-12, atol=1e-13 * float(ref[sel].abs().max()), what=f"servo {name}")
    assert bool(torch.isinf(e[d <= 0.0]).all())


@wp.kernel
def _ipc_warp_probe(
    d: wp.array(dtype=float),
    radius: float,
    stiffness: float,
    barrier_eps: float,
    val: wp.array(dtype=float),
    load: wp.array(dtype=float),
    stiff: wp.array(dtype=float),
):
    i = wp.tid()
    v, ld = ipc_contact_potential(d[i], radius, stiffness, barrier_eps)
    val[i] = v
    load[i] = ld
    stiff[i] = _ipc_contact_stiffness(d[i], radius, stiffness, barrier_eps)


@wp.kernel
def _hoi_barrier_probe(
    d: wp.array(dtype=float),
    d_hat: float,
    kappa: float,
    eps: float,
    grad: wp.array(dtype=float),
    hess: wp.array(dtype=float),
):
    i = wp.tid()
    g, h = _ipc_barrier_val_grad_hess(d[i], d_hat, kappa, eps)
    grad[i] = g
    hess[i] = h


def _run_ipc_probe(d32: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wp.init()
    d = d32.to(device).contiguous()
    outs = [torch.empty_like(d) for _ in range(3)]
    wp.launch(
        _ipc_warp_probe, len(d), device=device,
        inputs=[wp.from_torch(d), D_HAT, STIFF, BARRIER_EPS, *(wp.from_torch(o) for o in outs)],
    )
    wp.synchronize_device(device)
    v, ld, s = (o.cpu() for o in outs)
    return v, ld, s


def _f32_barrier_tol(ref: torch.Tensor, sel: torch.Tensor) -> float:
    # f32 log/divide rounding (~1e-7 relative) is amplified only by the (pen/d)^2 term near d -> 0;
    # a 1e-6 band of the largest active magnitude bounds every branch.
    return 1e-6 * float(ref[sel].abs().max())


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_warp_contact_and_cloth_barrier_match_canonical(device: str) -> None:
    """``contact.ipc_contact_potential`` + ``cloth_hessian._ipc_contact_stiffness`` (Warp f32) vs canonical f64."""
    d32 = _barrier_samples(torch.float32)
    v, ld, s = _run_ipc_probe(d32, device)
    phi, dphi, d2phi = canonical_ipc_barrier(d32.double(), D_HAT, STIFF, BARRIER_EPS)
    sel = torch.ones_like(d32, dtype=torch.bool)
    _assert_close(v, phi, rtol=1e-5, atol=_f32_barrier_tol(phi, sel), what="contact phi")
    _assert_close(ld, -dphi, rtol=1e-5, atol=_f32_barrier_tol(dphi, sel), what="contact load")
    _assert_close(s, d2phi, rtol=1e-5, atol=_f32_barrier_tol(d2phi, sel), what="cloth phi''")


def _run_hoi_probe(d32: torch.Tensor, eps_abs: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    wp.init()
    d = d32.to(device).contiguous()
    grad, hess = torch.empty_like(d), torch.empty_like(d)
    wp.launch(
        _hoi_barrier_probe, len(d), device=device,
        inputs=[wp.from_torch(d), D_HAT, STIFF / 3.0, eps_abs, wp.from_torch(grad), wp.from_torch(hess)],
    )
    wp.synchronize_device(device)
    return grad.cpu(), hess.cpu()


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_batched_hoi_barrier_matches_canonical_above_floor(device: str) -> None:
    """``batched_hoi`` barrier with ``kappa = stiffness / 3`` == canonical (phi', phi'') on [eps, d_hat)."""
    d32 = _barrier_samples(torch.float32)
    grad, hess = _run_hoi_probe(d32, D_MIN, device)
    _, dphi, d2phi = canonical_ipc_barrier(d32.double(), D_HAT, STIFF, BARRIER_EPS)
    sel = d32.double() >= D_MIN
    _assert_close(grad[sel], dphi[sel], rtol=1e-5, atol=_f32_barrier_tol(dphi, sel), what="hoi phi'")
    _assert_close(hess[sel], d2phi[sel], rtol=1e-5, atol=_f32_barrier_tol(d2phi, sel), what="hoi phi''")


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING hoi-barrier-floor: nn/fused/batched_hoi._ipc_barrier_val_grad_hess clamps the gap at an absolute "
        "eps (default barrier_eps=1e-5 m) and returns the barrier derivatives at eps below it: constant phi' and "
        "phi'' instead of the canonical C^2 continuation (phi' = -(l0 + k0 (d_min - d))). Contact force stops "
        "growing below eps and phi'' is not d(phi')/dd there; it also takes kappa (= stiffness / 3) and an "
        "absolute floor where every other implementation takes stiffness and a relative barrier_eps."
    ),
)
def test_batched_hoi_barrier_matches_canonical_below_floor(device: str) -> None:
    d32 = _barrier_samples(torch.float32)
    grad, _ = _run_hoi_probe(d32, D_MIN, device)
    _, dphi, _ = canonical_ipc_barrier(d32.double(), D_HAT, STIFF, BARRIER_EPS)
    sel = d32.double() < D_MIN
    _assert_close(grad[sel], dphi[sel], rtol=1e-5, atol=_f32_barrier_tol(dphi, sel), what="hoi phi' below floor")
