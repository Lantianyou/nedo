"""Cross-implementation parity for symmetric 3x3 solves, small eigensolvers, and canonical ``nedo.numerics``.

Every duplicated small-matrix solver and eigensolver in NeDO is evaluated on identical inputs
(seeded random, Hypothesis-fuzzed, and near-degenerate: ill-conditioned SPD, repeated eigenvalues,
indefinite/singular blocks, extreme scales) and checked against ``torch.linalg.{solve,eigh}`` as well
as pairwise across implementations.

Exam-integrity rule: modules inside the locked exam's transitive import closure
(``scripts/research/exam_closure.py``) are never altered for parity; genuine discrepancies are
documented as ``pytest.mark.xfail(strict=True)`` FINDINGs.

Implementations covered
-----------------------
Symmetric 3x3 solve:
  * ``physics.abd.math.solve_sym3x3_blocks``         torch f32/f64, scale-normalized cofactors
  * ``energy.tet_hessian.solve_sym3x3``              torch f32/f64, scale-normalized cofactors
  * ``numerics.sym3.solve_sym3x3``                   canonical torch copy (bitwise)
  * ``numerics.sym3.solve_sym3x3_fallback``          canonical torch f64, unnormalized cofactors + diag fallback
  * ``numerics.warp_sym3.solve_sym3x3_f64_wp``       canonical Warp f64 registers -> f32 ``wp.vec3`` + diag fallback

Small symmetric eigensolvers:
  * ``numerics.sa_amg._eigh3x3_jacobi``              torch 3x3 cyclic Jacobi (ascending)
  * ``numerics.sym3.eigh3x3_jacobi``                 canonical torch copy (bitwise)
  * ``numerics.sa_amg._eigh3x3_fast``                torch 3x3 (cuSOLVER eager / Jacobi capture)
  * ``numerics.sa_amg._eigh_sym_jacobi``             torch batched DxD cyclic Jacobi (unsorted)
  * ``numerics.sym3.eigh_sym_jacobi``                canonical torch copy (bitwise)
  * ``kernels.dynamic_contact.dc_eigh3x3_warp``      Warp f64 3x3 symmetric eigensolver (CPU & CUDA)
  * ``kernels.dynamic_contact.spd_project_9x9_batched_wp``  CUDA Warp 9x9 PSD projection vs ``sa_amg._spd_project_small``
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import warp as wp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nedo.energy.tet_hessian import solve_sym3x3 as tet_solve_sym3x3
from nedo.kernels.dynamic_contact import dc_eigh3x3_warp
from nedo.numerics.sa_amg import _eigh3x3_fast, _eigh3x3_jacobi, _eigh_sym_jacobi, _spd_project_small
from nedo.numerics.sym3 import (
    eigh3x3_jacobi as canonical_eigh3x3_jacobi,
)
from nedo.numerics.sym3 import (
    eigh_sym_jacobi as canonical_eigh_sym_jacobi,
)
from nedo.numerics.sym3 import (
    pack_sym3x3 as canonical_pack_sym3x3,
)
from nedo.numerics.sym3 import (
    solve_sym3x3 as canonical_solve_sym3x3,
)
from nedo.numerics.sym3 import (
    solve_sym3x3_fallback as canonical_solve_sym3x3_fallback,
)
from nedo.numerics.sym3 import (
    unpack_sym3x3 as canonical_unpack_sym3x3,
)
from nedo.numerics.warp_sym3 import solve_sym3x3_f64_wp as canonical_warp_solve_sym3x3
from nedo.physics.abd.math import (
    pack_sym3x3 as abd_pack_sym3x3,
)
from nedo.physics.abd.math import (
    solve_sym3x3_blocks as abd_solve_sym3x3_blocks,
)
from nedo.physics.abd.math import (
    unpack_sym3x3 as abd_unpack_sym3x3,
)

_EPS32 = float(torch.finfo(torch.float32).eps)

WARP_DEVICES = [
    pytest.param("cpu", id="warp-cpu"),
    pytest.param("cuda", id="warp-cuda", marks=pytest.mark.cuda),
]
_FAST = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


# =============================================================================================
# Helpers
# =============================================================================================


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    return float((a64 - b64).abs().max() / b64.abs().max().clamp_min(1e-300))


def _assert_close(a: torch.Tensor, b: torch.Tensor, *, rtol: float, atol: float, what: str) -> None:
    a64, b64 = a.double(), b.double()
    err = (a64 - b64).abs()
    bound = atol + rtol * b64.abs()
    worst = int(torch.argmax(err - bound))
    assert bool((err <= bound).all()), (
        f"{what}: max abs err {float(err.max()):.3e}, max rel err {_rel_err(a, b):.3e}; worst idx {worst}: "
        f"{float(a64.reshape(-1)[worst])!r} vs {float(b64.reshape(-1)[worst])!r} (rtol={rtol:.1e}, atol={atol:.1e})"
    )


def _make_spd_sym3(
    n: int,
    *,
    seed: int,
    cond: float = 10.0,
    scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(h6 (n, 6), A (n, 3, 3))`` SPD symmetric 3x3 matrices with controlled condition number & scale."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((n, 3, 3), generator=g, dtype=torch.float64))
    u = torch.rand((n,), generator=g, dtype=torch.float64)
    lam = torch.stack(
        (
            torch.ones(n, dtype=torch.float64),
            cond ** (0.5 * u),
            torch.full((n,), float(cond), dtype=torch.float64),
        ),
        dim=-1,
    ) * float(scale)
    a = (q * lam[:, None, :]) @ q.transpose(-1, -2)
    a = 0.5 * (a + a.transpose(-1, -2))
    h6 = canonical_pack_sym3x3(a)
    return h6.to(dtype), a.to(dtype)


def _make_sym_batch(
    b: int,
    d: int,
    *,
    seed: int,
    mode: str = "generic",
    scale: float = 1.0,
    cond: float = 10.0,
) -> torch.Tensor:
    """Return symmetric float64 matrices ``(b, d, d)`` for mode in {generic, repeated, illcond, indefinite, zero, identity}."""
    g = torch.Generator().manual_seed(seed)
    if mode == "zero":
        return torch.zeros((b, d, d), dtype=torch.float64)
    if mode == "identity":
        return torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(b, d, d).clone() * scale
    q, _ = torch.linalg.qr(torch.randn((b, d, d), generator=g, dtype=torch.float64))
    if mode == "generic":
        m = torch.randn((b, d, d), generator=g, dtype=torch.float64)
        a = 0.5 * (m + m.transpose(-1, -2)) * scale
        return a
    if mode == "repeated":
        # Half the eigenvalues repeated identically, remainder distinct.
        half = max(1, d // 2)
        lam = torch.cat(
            (
                torch.full((b, half), 2.5, dtype=torch.float64),
                torch.linspace(-1.5, 4.0, d - half, dtype=torch.float64).unsqueeze(0).expand(b, -1),
            ),
            dim=-1,
        ) * scale
    elif mode == "illcond":
        lam = torch.logspace(0.0, float(torch.log10(torch.tensor(cond))), d, dtype=torch.float64)
        lam = lam.unsqueeze(0).expand(b, -1) * scale
    elif mode == "indefinite":
        lam = torch.linspace(-5.0, 5.0, d, dtype=torch.float64).unsqueeze(0).expand(b, -1) * scale
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    a = (q * lam[:, None, :]) @ q.transpose(-1, -2)
    return 0.5 * (a + a.transpose(-1, -2))


def _check_eigh_invariants(
    a: torch.Tensor,
    evals: torch.Tensor,
    evecs: torch.Tensor,
    *,
    eval_rtol: float,
    eval_atol: float,
    recon_rtol: float,
    ortho_atol: float,
    expect_sorted: bool = False,
    what: str = "eigh",
) -> None:
    """Verify sorted eigenvalues vs ``torch.linalg.eigh``, reconstruction ``V diag(lam) V^T == A``, and ``V^T V == I``."""
    a64 = 0.5 * (a.double() + a.double().transpose(-1, -2))
    ev64 = evals.double()
    v64 = evecs.double()
    if a64.ndim == 2:
        a64 = a64.unsqueeze(0)
        ev64 = ev64.unsqueeze(0)
        v64 = v64.unsqueeze(0)

    ev_ref, _ = torch.linalg.eigh(a64)
    if expect_sorted:
        assert bool((ev64[..., :-1] <= ev64[..., 1:] + 1e-12 * ev64.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)).all()), (
            f"{what}: eigenvalues not sorted ascending"
        )
        ev_cmp = ev64
    else:
        ev_cmp = torch.sort(ev64, dim=-1).values

    scale = float(ev_ref.abs().max())
    _assert_close(ev_cmp, ev_ref, rtol=eval_rtol, atol=eval_atol + eval_rtol * scale, what=f"{what} evals")

    recon = (v64 * ev64[:, None, :]) @ v64.transpose(-1, -2)
    frob_a = torch.linalg.matrix_norm(a64, ord="fro").clamp_min(1e-300)
    frob_err = torch.linalg.matrix_norm(recon - a64, ord="fro") / frob_a
    # For zero matrix, check absolute reconstruction norm directly.
    is_zero = torch.linalg.matrix_norm(a64, ord="fro") == 0.0
    rel_worst = float(torch.where(is_zero, torch.linalg.matrix_norm(recon, ord="fro"), frob_err).max())
    assert rel_worst <= recon_rtol, f"{what}: reconstruction error {rel_worst:.3e} > {recon_rtol:.1e}"

    d = a64.shape[-1]
    eye = torch.eye(d, dtype=torch.float64, device=a64.device).unsqueeze(0)
    ortho_err = float(torch.linalg.matrix_norm(v64.transpose(-1, -2) @ v64 - eye, ord="fro").max())
    assert ortho_err <= ortho_atol, f"{what}: orthogonality error {ortho_err:.3e} > {ortho_atol:.1e}"


# =============================================================================================
# 0. Exam import-closure isolation guard
# =============================================================================================


def test_canonical_numerics_and_repointed_callers_outside_exam_closure() -> None:
    """Non-exam solver/network/training/HOI callers and Warp numerics must stay strictly outside the locked exam closure."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "research" / "exam_closure.py"
    spec = importlib.util.spec_from_file_location("exam_closure", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    closed, edges = mod.closure()

    assert "nedo.bench_v2" in closed and "nedo.eval" in closed
    for forbidden in (
        "nedo.numerics.warp_barrier",
        "nedo.numerics.warp_sym3",
        "nedo.bench_hoi",
        "nedo.bench_hoi.physics_hoi",
        "nedo.solver",
        "nedo.solver.unified",
        "nedo.network",
        "nedo.network.npco",
        "nedo.train",
    ):
        assert forbidden not in closed, f"{forbidden} unexpectedly entered the exam import closure!"
    # Locked exam physics/energy modules must never import nedo.numerics directly.
    for src, dst, scope in edges:
        if src.startswith(("nedo.bench_v2.", "nedo.eval.", "nedo.energy.", "nedo.physics.")):
            assert not dst.startswith("nedo.numerics"), (
                f"Locked/exam physics module {src} [{scope}] directly imports {dst}!"
            )


# =============================================================================================
# 1. Symmetric 3x3 solve parity (5+ implementations)
# =============================================================================================


def test_pack_unpack_sym3x3_bitwise_parity() -> None:
    g = torch.Generator().manual_seed(101)
    for dtype in (torch.float32, torch.float64):
        m = torch.randn((32, 3, 3), generator=g, dtype=dtype)
        m = 0.5 * (m + m.transpose(-1, -2))
        p_can = canonical_pack_sym3x3(m)
        p_abd = abd_pack_sym3x3(m)
        assert torch.equal(p_can, p_abd)
        u_can = canonical_unpack_sym3x3(p_can)
        u_abd = abd_unpack_sym3x3(p_abd)
        assert torch.equal(u_can, u_abd)
        assert torch.equal(u_can, m)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e6, 1e15, 1e25])
@pytest.mark.parametrize("cond", [5.0, 1e4])
def test_sym3_scale_normalized_triplets_bitwise(dtype: torch.dtype, scale: float, cond: float) -> None:
    """``numerics.sym3.solve_sym3x3`` == ``physics.abd.math.solve_sym3x3_blocks`` == ``energy.tet_hessian.solve_sym3x3``."""
    h6, a = _make_spd_sym3(64, seed=201, cond=cond, scale=scale, dtype=dtype)
    rhs = torch.randn((64, 3), generator=torch.Generator().manual_seed(202), dtype=dtype) * scale

    x_can = canonical_solve_sym3x3(h6, rhs)
    x_abd = abd_solve_sym3x3_blocks(h6, rhs)
    x_tet = tet_solve_sym3x3(h6, rhs)

    assert torch.equal(x_can, x_abd), f"canonical vs abd max diff: {float((x_can - x_abd).abs().max()):.3e}"
    assert torch.equal(x_can, x_tet), f"canonical vs tet max diff: {float((x_can - x_tet).abs().max()):.3e}"
    assert bool(torch.isfinite(x_can).all()), f"non-finite output at scale={scale}, dtype={dtype}"

    # Verify accuracy against torch.linalg.solve on the regularized system (A + (reg_rel * scale_diag + eps) I) x = rhs.
    # Cramer's-rule cofactors have condition-squared rounding O(cond^2 * eps64); at cond=1e4 that is ~1e-8.
    if dtype == torch.float64:
        tr = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-12)
        reg = 1e-6 * tr + 1e-12
        a_reg = a + reg[:, None, None] * torch.eye(3, dtype=torch.float64)
        x_ref = torch.linalg.solve(a_reg, rhs)
        tol = 1e-11 if cond <= 10.0 else 1e-8
        _assert_close(x_can, x_ref, rtol=tol, atol=tol * float(x_ref.abs().max()), what=f"sym3 vs linalg scale={scale}")


def test_sym3_ill_conditioned_spd_accuracy_f64() -> None:
    """Ill-conditioned SPD 3x3 (cond=1e6, reg_rel=0.0) matches ``torch.linalg.solve`` within Cramer's O(cond^2 * eps64) bound."""
    h6, a = _make_spd_sym3(64, seed=205, cond=1e6, scale=1.0, dtype=torch.float64)
    rhs = torch.randn((64, 3), generator=torch.Generator().manual_seed(206), dtype=torch.float64)
    x_ref = torch.linalg.solve(a, rhs)

    x_can = canonical_solve_sym3x3(h6, rhs, eps=1e-15, reg_rel=0.0)
    x_fb = canonical_solve_sym3x3_fallback(h6, rhs, eps=1e-15, reg_rel=0.0)
    _assert_close(x_can, x_ref, rtol=1e-4, atol=1e-4 * float(x_ref.abs().max()), what="illcond sym3 vs linalg")
    _assert_close(x_fb, x_ref, rtol=1e-4, atol=1e-4 * float(x_ref.abs().max()), what="illcond fallback vs linalg")


def test_sym3_fallback_is_finite_on_degenerate_blocks() -> None:
    """``numerics.sym3.solve_sym3x3_fallback`` stays finite on zero, indefinite, rank-1, and negative-definite blocks."""
    h6_spd, _ = _make_spd_sym3(32, seed=210, cond=1e5, scale=10.0, dtype=torch.float64)
    h6_edge = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],          # zero block
            [1.0, 1.0, 1.0, 2.0, 0.0, 0.0],          # indefinite (det < 0)
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],          # rank-1 singular
            [-5.0, -2.0, -3.0, 0.1, -0.2, 0.3],      # negative definite
            [1e-12, 1e-12, 1e-12, 0.0, 0.0, 0.0],    # tiny diagonal
        ],
        dtype=torch.float64,
    )
    h6 = torch.cat((h6_spd, h6_edge), dim=0)
    rhs = torch.randn((len(h6), 3), generator=torch.Generator().manual_seed(211), dtype=torch.float64)

    for reg_rel in (1e-4, 1e-5, 0.0):
        got = canonical_solve_sym3x3_fallback(h6, rhs, eps=1e-9, reg_rel=reg_rel)
        assert torch.isfinite(got).all(), f"non-finite output for reg_rel={reg_rel}"


@wp.kernel
def _warp_sym3_probe(
    h6: wp.array2d(dtype=float),
    rhs: wp.array2d(dtype=float),
    out_can: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    h00 = h6[i, 0]
    h11 = h6[i, 1]
    h22 = h6[i, 2]
    h01 = h6[i, 3]
    h02 = h6[i, 4]
    h12 = h6[i, 5]
    r0 = rhs[i, 0]
    r1 = rhs[i, 1]
    r2 = rhs[i, 2]
    out_can[i] = canonical_warp_solve_sym3x3(h00, h11, h22, h01, h02, h12, r0, r1, r2)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_warp_sym3_matches_canonical_fallback(device: str) -> None:
    """``numerics.warp_sym3.solve_sym3x3_f64_wp`` matches ``solve_sym3x3_fallback(eps=1e-9, reg_rel=1e-5)``."""
    wp.init()
    h6_spd, _ = _make_spd_sym3(48, seed=220, cond=1e4, scale=1.0, dtype=torch.float32)
    h6_stiff, _ = _make_spd_sym3(16, seed=221, cond=1e3, scale=1e15, dtype=torch.float32)
    h6_edge = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 2.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [-4.0, -3.0, -2.0, 0.2, 0.1, -0.3],
        ],
        dtype=torch.float32,
    )
    h6 = torch.cat((h6_spd, h6_stiff, h6_edge), dim=0).contiguous()
    rhs = torch.randn((len(h6), 3), generator=torch.Generator().manual_seed(222), dtype=torch.float32)
    rhs[48:64] *= 1e15
    rhs = rhs.contiguous()

    dev = torch.device(device)
    out_can = torch.empty((len(h6), 3), dtype=torch.float32, device=dev)
    wp.launch(
        _warp_sym3_probe,
        len(h6),
        device=device,
        inputs=[
            wp.from_torch(h6.to(dev)),
            wp.from_torch(rhs.to(dev)),
            wp.from_torch(out_can, dtype=wp.vec3),
        ],
    )
    wp.synchronize_device(device)
    can_cpu = out_can.cpu()

    ref64 = canonical_solve_sym3x3_fallback(h6.double(), rhs.double(), eps=1e-9, reg_rel=1e-5)
    _assert_close(can_cpu, ref64, rtol=4 * _EPS32, atol=4 * _EPS32 * float(ref64.abs().max()), what=f"warp sym3 ({device})")


@_FAST
@given(
    log_scale=st.floats(min_value=-4.0, max_value=12.0),
    log_cond=st.floats(min_value=0.0, max_value=5.0),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym3_all_torch_solvers_agree_on_spd_fuzz(log_scale: float, log_cond: float, seed: int) -> None:
    """Fuzzed SPD 3x3 blocks: scale-normalized and fallback torch solvers agree when given the same ``reg_rel``."""
    scale = 10.0**log_scale
    cond = 10.0**log_cond
    h6, a = _make_spd_sym3(8, seed=seed, cond=cond, scale=scale, dtype=torch.float64)
    rhs = torch.randn((8, 3), generator=torch.Generator().manual_seed(seed + 1), dtype=torch.float64) * scale
    x_norm = canonical_solve_sym3x3(h6, rhs, eps=1e-15, reg_rel=1e-6)
    x_fb = canonical_solve_sym3x3_fallback(h6, rhs, eps=1e-15, reg_rel=1e-6)
    _assert_close(x_norm, x_fb, rtol=1e-7, atol=1e-7 * float(x_norm.abs().max()), what="norm vs fallback f64")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING sym3-indefinite-no-fallback: physics.abd.math.solve_sym3x3_blocks and "
        "energy.tet_hessian.solve_sym3x3 clamp det >= 1e-18 with NO diagonal fallback, so on "
        "indefinite 3x3 blocks (det <= 0) they blow up by ~1e18 while numerics.sym3.solve_sym3x3_fallback "
        "and numerics.warp_sym3.solve_sym3x3_f64_wp safely fall back to rhs_i / |a_ii|."
    ),
)
def test_sym3_indefinite_block_matches_fallback() -> None:
    h6 = torch.tensor([[1.0, 1.0, 1.0, 2.0, 0.0, 0.0]], dtype=torch.float64)
    rhs = torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float64)
    x_blk = abd_solve_sym3x3_blocks(h6, rhs, eps=1e-9, reg_rel=1e-4)
    x_fb = canonical_solve_sym3x3_fallback(h6, rhs, eps=1e-9, reg_rel=1e-4)
    _assert_close(x_blk, x_fb, rtol=1e-2, atol=1e-2, what="indefinite 3x3 solve")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING sym3-unnormalized-overflow: numerics.sym3.solve_sym3x3_fallback computes unnormalized cofactors/det, "
        "which overflows float64 when ||H|| >= 1e103 (det ~ 1e309 -> inf, safe = inf > inf is False) and silently "
        "drops to the diagonal fallback (~20% error on coupled SPD blocks), whereas scale-normalized "
        "solve_sym3x3_blocks stays exact (~1e-16)."
    ),
)
def test_sym3_multigrid_fallback_handles_extreme_scale_f64() -> None:
    a = torch.tensor([[2.0, 0.8, 0.3], [0.8, 3.0, 0.5], [0.3, 0.5, 4.0]], dtype=torch.float64) * 1e110
    h6 = canonical_pack_sym3x3(a).unsqueeze(0)
    rhs = torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float64) * 1e110
    x_ref = torch.linalg.solve(a, rhs[0]).unsqueeze(0)
    x_fb = canonical_solve_sym3x3_fallback(h6, rhs, eps=1e-9, reg_rel=0.0)
    _assert_close(x_fb, x_ref, rtol=1e-6, atol=1e-6, what="fallback sym3 huge scale")


# =============================================================================================
# 2. Small symmetric eigensolver parity
# =============================================================================================


def test_canonical_jacobi_eigh_bitwise_matches_sa_amg() -> None:
    """``numerics.sym3.{eigh3x3_jacobi,eigh_sym_jacobi}`` are bitwise identical to ``numerics.sa_amg``."""
    a3 = _make_sym_batch(24, 3, seed=301, mode="generic")
    ev_c3, vec_c3 = canonical_eigh3x3_jacobi(a3)
    ev_s3, vec_s3 = _eigh3x3_jacobi(a3)
    assert torch.equal(ev_c3, ev_s3)
    assert torch.equal(vec_c3, vec_s3)

    a9 = _make_sym_batch(12, 9, seed=302, mode="generic")
    ev_c9, vec_c9 = canonical_eigh_sym_jacobi(a9, sweeps=8)
    ev_s9, vec_s9 = _eigh_sym_jacobi(a9, sweeps=8)
    assert torch.equal(ev_c9, ev_s9)
    assert torch.equal(vec_c9, vec_s9)


@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero", "identity"])
def test_eigh3x3_cpu_implementations_match_torch_eigh(mode: str) -> None:
    """3x3 symmetric eigensolvers on CPU (``sa_amg._eigh3x3_jacobi``, ``_eigh3x3_fast``, ``_eigh_sym_jacobi``)."""
    a = _make_sym_batch(16, 3, seed=310, mode=mode, cond=1e8)

    ev_j3, vec_j3 = _eigh3x3_jacobi(a, sweeps=6)
    _check_eigh_invariants(
        a, ev_j3, vec_j3, eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what=f"sa_amg._eigh3x3_jacobi ({mode})",
    )

    ev_fast, vec_fast = _eigh3x3_fast(a)
    _check_eigh_invariants(
        a, ev_fast, vec_fast, eval_rtol=1e-13, eval_atol=1e-13, recon_rtol=1e-13, ortho_atol=1e-13,
        expect_sorted=True, what=f"sa_amg._eigh3x3_fast ({mode})",
    )

    ev_sym, vec_sym = _eigh_sym_jacobi(a, sweeps=6)
    _check_eigh_invariants(
        a, ev_sym, vec_sym, eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=False, what=f"sa_amg._eigh_sym_jacobi 3x3 ({mode})",
    )


@pytest.mark.parametrize("dim", [6, 9, 15, 24])
@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero"])
def test_eigh_small_cpu_implementations_match_torch_eigh(dim: int, mode: str) -> None:
    """General small DxD eigensolver on CPU (``sa_amg._eigh_sym_jacobi``)."""
    a = _make_sym_batch(3, dim, seed=320 + dim, mode=mode, cond=1e6)

    ev_sa, vec_sa = _eigh_sym_jacobi(a, sweeps=10)
    _check_eigh_invariants(
        a, ev_sa, vec_sa, eval_rtol=1e-11, eval_atol=1e-12, recon_rtol=1e-11, ortho_atol=1e-11,
        expect_sorted=False, what=f"sa_amg._eigh_sym_jacobi {dim}x{dim} ({mode})",
    )


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero", "identity"])
def test_dc_eigh3x3_warp_matches_torch_eigh(device: str, mode: str) -> None:
    """Warp ``kernels.dynamic_contact.dc_eigh3x3_warp`` matches ``torch.linalg.eigh`` on CPU and CUDA."""
    a = _make_sym_batch(32, 3, seed=330, mode=mode, cond=1e8)
    ev_wp, vec_wp = dc_eigh3x3_warp(a.to(device).contiguous())
    _check_eigh_invariants(
        a, ev_wp.cpu(), vec_wp.cpu(), eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what=f"dc_eigh3x3_warp ({device}, {mode})",
    )


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["generic", "repeated", "indefinite", "zero"])
def test_spd_project_9x9_warp_matches_torch_eigh(mode: str) -> None:
    """``kernels.dynamic_contact.spd_project_9x9_batched_wp`` matches exact ``torch.linalg.eigh`` PSD projection."""
    from nedo.kernels.dynamic_contact import spd_project_9x9_batched_wp

    a = _make_sym_batch(16, 9, seed=360, mode=mode)
    a_d = a.cuda().contiguous()
    got_wp = spd_project_9x9_batched_wp(a_d)
    assert got_wp is not None
    got_sa = _spd_project_small(a_d)
    assert torch.equal(got_wp, got_sa)

    ev, vec = torch.linalg.eigh(a)
    ref = (vec * ev.clamp_min(0.0)[:, None, :]) @ vec.transpose(-1, -2)
    scale = float(ref.abs().max())
    _assert_close(got_wp.cpu(), ref, rtol=1e-11, atol=1e-12 + 1e-11 * scale, what=f"spd_project_9x9 ({mode})")
