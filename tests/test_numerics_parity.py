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
  * ``nn.fused.v2_kernels._solve_sym3x3_blocks_inline``  Triton CUDA, scale-normalized cofactors
  * ``nn.multigrid._solve_sym3x3_f64``               torch f64, unnormalized cofactors + diag fallback
  * ``numerics.sym3.solve_sym3x3_fallback``          canonical torch copy (bitwise)
  * ``nn.fused.batched_hoi._solve_sym3x3_f64_wp``    Warp (repointed to ``numerics.warp_sym3``),
                                                     f64 registers -> f32 ``wp.vec3`` + diag fallback

Small symmetric eigensolvers:
  * ``nn.sa_amg._eigh3x3_jacobi``                    torch 3x3 cyclic Jacobi (ascending)
  * ``numerics.sym3.eigh3x3_jacobi``                 canonical torch copy (bitwise)
  * ``nn.sa_amg._eigh3x3_fast``                      torch 3x3 (cuSOLVER eager / Jacobi capture)
  * ``nn.sa_amg._eigh_sym_jacobi``                   torch batched DxD cyclic Jacobi (unsorted)
  * ``numerics.sym3.eigh_sym_jacobi``                canonical torch copy (bitwise)
  * ``nn.multigrid._jacobi_eigh_small``              torch CPU / fused CUDA round-robin Jacobi
  * ``nn.fused.jacobi.jacobi_eigh_triton``           CUDA Warp f64 (m<=32), Warp f32 (fast_f32), Triton f64 (32<m<=64)
  * ``nn.fused.jacobi._jacobi_eigh_triton_kernel``   CUDA raw Triton f64 kernel (all m<=64)
  * ``nn.fused.sa_amg_kernels.sa_eigh3x3_sym_kernel`` CUDA Triton 3x3 (wraps ``v2_kernels._eigh3x3_f64``)
  * ``nn.fused.v2_kernels._eigh3x3_f64``             CUDA Triton 3x3 inline device helper
  * ``nn.fused.jacobi.spd_project_9x9_batched_wp``   CUDA Warp 9x9 PSD projection vs ``sa_amg._spd_project_small``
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
from nedo.nn.fused.batched_hoi import _solve_sym3x3_f64_wp
from nedo.nn.multigrid import _get_round_robin_tensors, _jacobi_eigh_small, _solve_sym3x3_f64
from nedo.nn.sa_amg import _eigh3x3_fast, _eigh3x3_jacobi, _eigh_sym_jacobi, _spd_project_small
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

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_HAS_CUDA = torch.cuda.is_available()
_CUDA_TRITON = _HAS_CUDA and _HAS_TRITON
_EPS32 = float(torch.finfo(torch.float32).eps)

WARP_DEVICES = [
    pytest.param("cpu", id="warp-cpu"),
    pytest.param("cuda", id="warp-cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(not _HAS_CUDA, reason="CUDA")]),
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
    """``nedo.numerics`` and repointed non-exam callers must stay strictly outside the locked exam closure."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "research" / "exam_closure.py"
    spec = importlib.util.spec_from_file_location("exam_closure", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    closed, _ = mod.closure()

    assert "nedo.bench_v2" in closed and "nedo.eval" in closed
    for forbidden in (
        "nedo.numerics",
        "nedo.numerics.barrier",
        "nedo.numerics.sym3",
        "nedo.numerics.warp_barrier",
        "nedo.numerics.warp_sym3",
        "nedo.bench_hoi.physics_hoi",
        "nedo.nn.fused.batched_hoi",
        "nedo.nn.dynamic_contact_amg",
        "nedo.nn.nonlinear_krylov_proto",
    ):
        assert forbidden not in closed, f"{forbidden} unexpectedly entered the exam import closure!"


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
    x_mg = _solve_sym3x3_f64(h6, rhs, eps=1e-15, reg_rel=0.0)

    assert torch.equal(x_fb, x_mg)
    _assert_close(x_can, x_ref, rtol=1e-4, atol=1e-4 * float(x_ref.abs().max()), what="illcond sym3 vs linalg")
    _assert_close(x_fb, x_ref, rtol=1e-4, atol=1e-4 * float(x_ref.abs().max()), what="illcond fallback vs linalg")


def test_sym3_fallback_matches_multigrid_bitwise() -> None:
    """``numerics.sym3.solve_sym3x3_fallback`` is bitwise identical to ``nn.multigrid._solve_sym3x3_f64``."""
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
        ref = _solve_sym3x3_f64(h6, rhs, eps=1e-9, reg_rel=reg_rel)
        assert torch.equal(got, ref), f"fallback vs multigrid reg_rel={reg_rel}: max diff {float((got - ref).abs().max()):.3e}"


@wp.kernel
def _warp_sym3_probe(
    h6: wp.array2d(dtype=float),
    rhs: wp.array2d(dtype=float),
    out_hoi: wp.array(dtype=wp.vec3),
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
    out_hoi[i] = _solve_sym3x3_f64_wp(h00, h11, h22, h01, h02, h12, r0, r1, r2)
    out_can[i] = canonical_warp_solve_sym3x3(h00, h11, h22, h01, h02, h12, r0, r1, r2)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_warp_sym3_batched_hoi_matches_canonical_fallback(device: str) -> None:
    """``batched_hoi._solve_sym3x3_f64_wp`` == ``numerics.warp_sym3`` == ``solve_sym3x3_fallback(eps=1e-9, reg_rel=1e-5)``."""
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
    out_hoi = torch.empty((len(h6), 3), dtype=torch.float32, device=dev)
    out_can = torch.empty((len(h6), 3), dtype=torch.float32, device=dev)
    wp.launch(
        _warp_sym3_probe,
        len(h6),
        device=device,
        inputs=[
            wp.from_torch(h6.to(dev)),
            wp.from_torch(rhs.to(dev)),
            wp.from_torch(out_hoi, dtype=wp.vec3),
            wp.from_torch(out_can, dtype=wp.vec3),
        ],
    )
    wp.synchronize_device(device)
    hoi_cpu = out_hoi.cpu()
    can_cpu = out_can.cpu()
    assert torch.equal(hoi_cpu, can_cpu), "batched_hoi._solve_sym3x3_f64_wp must be bitwise identical to numerics.warp_sym3"

    ref64 = canonical_solve_sym3x3_fallback(h6.double(), rhs.double(), eps=1e-9, reg_rel=1e-5)
    _assert_close(hoi_cpu, ref64, rtol=4 * _EPS32, atol=4 * _EPS32 * float(ref64.abs().max()), what=f"warp sym3 ({device})")


if _HAS_TRITON:
    from nedo.nn.fused.v2_kernels import _eigh3x3_f64 as _v2_eigh3x3_f64
    from nedo.nn.fused.v2_kernels import _solve_sym3x3_blocks_inline as _v2_solve_sym3x3_inline

    @triton.jit
    def _triton_sym3_probe_kernel(H6, RHS, OUT, N, ROWS: tl.constexpr, EPS: tl.constexpr, REG_REL: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        valid = rows < N
        a0 = tl.load(H6 + rows * 6 + 0, valid, 1.0)
        b0 = tl.load(H6 + rows * 6 + 1, valid, 1.0)
        c0 = tl.load(H6 + rows * 6 + 2, valid, 1.0)
        d0 = tl.load(H6 + rows * 6 + 3, valid, 0.0)
        e0 = tl.load(H6 + rows * 6 + 4, valid, 0.0)
        f0 = tl.load(H6 + rows * 6 + 5, valid, 0.0)
        rx = tl.load(RHS + rows * 3 + 0, valid, 0.0)
        ry = tl.load(RHS + rows * 3 + 1, valid, 0.0)
        rz = tl.load(RHS + rows * 3 + 2, valid, 0.0)
        px, py, pz = _v2_solve_sym3x3_inline(a0, b0, c0, d0, e0, f0, rx, ry, rz, EPS, REG_REL)
        tl.store(OUT + rows * 3 + 0, px, valid)
        tl.store(OUT + rows * 3 + 1, py, valid)
        tl.store(OUT + rows * 3 + 2, pz, valid)

    @triton.jit
    def _triton_v2_eigh3x3_probe_kernel(H6, EVALS, EVECS, M, ROWS: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        valid = rows < M
        a00 = tl.load(H6 + rows * 6 + 0, valid, 0.0)
        a11 = tl.load(H6 + rows * 6 + 1, valid, 0.0)
        a22 = tl.load(H6 + rows * 6 + 2, valid, 0.0)
        a01 = tl.load(H6 + rows * 6 + 3, valid, 0.0)
        a02 = tl.load(H6 + rows * 6 + 4, valid, 0.0)
        a12 = tl.load(H6 + rows * 6 + 5, valid, 0.0)
        e0, e1, e2, v00, v10, v20, v01, v11, v21, v02, v12, v22 = _v2_eigh3x3_f64(a00, a11, a22, a01, a02, a12)
        tl.store(EVALS + rows * 3 + 0, e0, valid)
        tl.store(EVALS + rows * 3 + 1, e1, valid)
        tl.store(EVALS + rows * 3 + 2, e2, valid)
        base = rows * 9
        tl.store(EVECS + base + 0, v00, valid)
        tl.store(EVECS + base + 1, v01, valid)
        tl.store(EVECS + base + 2, v02, valid)
        tl.store(EVECS + base + 3, v10, valid)
        tl.store(EVECS + base + 4, v11, valid)
        tl.store(EVECS + base + 5, v12, valid)
        tl.store(EVECS + base + 6, v20, valid)
        tl.store(EVECS + base + 7, v21, valid)
        tl.store(EVECS + base + 8, v22, valid)


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_TRITON, reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e15, 1e25])
def test_triton_v2_solve_sym3x3_inline_matches_abd(dtype: torch.dtype, scale: float) -> None:
    """``v2_kernels._solve_sym3x3_blocks_inline`` (Triton CUDA) matches ``abd.math.solve_sym3x3_blocks``.

    Triton fuses ``b*c - f*f`` into hardware FMAs whereas eager PyTorch rounds each product separately;
    Cramer's-rule cofactors amplify 1-ULP differences by O(cond^2), so float32 is tested at cond=10
    (det_norm ~ O(0.1)) and float64 at cond=1e4 (det_norm ~ O(1e-7)).
    """
    cond = 10.0 if dtype == torch.float32 else 1e4
    h6, _ = _make_spd_sym3(64, seed=230, cond=cond, scale=scale, dtype=dtype)
    rhs = torch.randn((64, 3), generator=torch.Generator().manual_seed(231), dtype=dtype) * scale
    h6_d = h6.cuda().contiguous()
    rhs_d = rhs.cuda().contiguous()
    out_d = torch.empty_like(rhs_d)
    _triton_sym3_probe_kernel[(1,)](h6_d, rhs_d, out_d, len(h6), ROWS=64, EPS=1e-12, REG_REL=1e-6)
    ref = abd_solve_sym3x3_blocks(h6_d, rhs_d, eps=1e-12, reg_rel=1e-6)
    tol = 1e-5 if dtype == torch.float32 else 1e-8
    _assert_close(out_d.cpu(), ref.cpu(), rtol=tol, atol=tol * float(ref.abs().max()), what=f"v2 inline sym3 {dtype} scale={scale}")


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
        "FINDING sym3-indefinite-no-fallback: physics.abd.math.solve_sym3x3_blocks, energy.tet_hessian.solve_sym3x3, "
        "and nn.fused.v2_kernels._solve_sym3x3_blocks_inline clamp det >= 1e-18 with NO diagonal fallback, so on "
        "indefinite 3x3 blocks (det <= 0) they blow up by ~1e18 while nn.multigrid._solve_sym3x3_f64 and "
        "nn.fused.batched_hoi._solve_sym3x3_f64_wp safely fall back to rhs_i / |a_ii|."
    ),
)
def test_sym3_indefinite_block_matches_fallback() -> None:
    h6 = torch.tensor([[1.0, 1.0, 1.0, 2.0, 0.0, 0.0]], dtype=torch.float64)
    rhs = torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float64)
    x_blk = abd_solve_sym3x3_blocks(h6, rhs, eps=1e-9, reg_rel=1e-4)
    x_fb = _solve_sym3x3_f64(h6, rhs, eps=1e-9, reg_rel=1e-4)
    _assert_close(x_blk, x_fb, rtol=1e-2, atol=1e-2, what="indefinite 3x3 solve")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING sym3-unnormalized-overflow: nn.multigrid._solve_sym3x3_f64 computes unnormalized cofactors/det, "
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
    x_fb = _solve_sym3x3_f64(h6, rhs, eps=1e-9, reg_rel=0.0)
    _assert_close(x_fb, x_ref, rtol=1e-6, atol=1e-6, what="multigrid sym3 huge scale")


# =============================================================================================
# 2. Small symmetric eigensolver parity
# =============================================================================================


def test_canonical_jacobi_eigh_bitwise_matches_sa_amg() -> None:
    """``numerics.sym3.{eigh3x3_jacobi,eigh_sym_jacobi}`` are bitwise identical to ``nn.sa_amg``."""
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
    """3x3 symmetric eigensolvers on CPU (``sa_amg._eigh3x3_jacobi``, ``_eigh3x3_fast``, ``_eigh_sym_jacobi``, ``multigrid._jacobi_eigh_small``)."""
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

    for idx in range(4):
        ev_mg, vec_mg = _jacobi_eigh_small(a[idx], sweeps=8)
        _check_eigh_invariants(
            a[idx], ev_mg, vec_mg, eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
            expect_sorted=False, what=f"multigrid._jacobi_eigh_small CPU 3x3 ({mode})[{idx}]",
        )


@pytest.mark.parametrize("dim", [6, 9, 15, 24])
@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero"])
def test_eigh_small_cpu_implementations_match_torch_eigh(dim: int, mode: str) -> None:
    """General small DxD eigensolvers on CPU (``sa_amg._eigh_sym_jacobi`` & ``multigrid._jacobi_eigh_small``)."""
    a = _make_sym_batch(3, dim, seed=320 + dim, mode=mode, cond=1e6)

    ev_sa, vec_sa = _eigh_sym_jacobi(a, sweeps=10)
    _check_eigh_invariants(
        a, ev_sa, vec_sa, eval_rtol=1e-11, eval_atol=1e-12, recon_rtol=1e-11, ortho_atol=1e-11,
        expect_sorted=False, what=f"sa_amg._eigh_sym_jacobi {dim}x{dim} ({mode})",
    )

    ev_mg, vec_mg = _jacobi_eigh_small(a[0], sweeps=10)
    _check_eigh_invariants(
        a[0], ev_mg, vec_mg, eval_rtol=1e-11, eval_atol=1e-12, recon_rtol=1e-11, ortho_atol=1e-11,
        expect_sorted=False, what=f"multigrid._jacobi_eigh_small CPU {dim}x{dim} ({mode})",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_TRITON, reason="CUDA + Triton required")
@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero", "identity"])
def test_eigh3x3_triton_sa_amg_and_v2_kernels_match_torch_eigh(mode: str) -> None:
    """CUDA Triton ``sa_amg_kernels.sa_eigh3x3_sym_kernel`` and ``v2_kernels._eigh3x3_f64`` match ``torch.linalg.eigh``."""
    from nedo.nn.fused.sa_amg_kernels import sa_eigh3x3_sym_kernel

    a = _make_sym_batch(32, 3, seed=330, mode=mode, cond=1e8)
    a_d = a.cuda().contiguous()
    ev_sa = torch.empty((len(a), 3), dtype=torch.float64, device="cuda")
    vec_sa = torch.empty((len(a), 3, 3), dtype=torch.float64, device="cuda")
    sa_eigh3x3_sym_kernel[(1,)](a_d, ev_sa, vec_sa, len(a), ROWS=32)
    _check_eigh_invariants(
        a, ev_sa.cpu(), vec_sa.cpu(), eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what=f"sa_eigh3x3_sym_kernel ({mode})",
    )

    h6_d = canonical_pack_sym3x3(a).cuda().contiguous()
    ev_v2 = torch.empty_like(ev_sa)
    vec_v2 = torch.empty_like(vec_sa)
    _triton_v2_eigh3x3_probe_kernel[(1,)](h6_d, ev_v2, vec_v2, len(a), ROWS=32)
    # sa_eigh3x3_sym_kernel calls _eigh3x3_f64 directly; on symmetric inputs they should match to ~1e-15.
    _assert_close(ev_v2.cpu(), ev_sa.cpu(), rtol=1e-14, atol=1e-15, what=f"v2 _eigh3x3_f64 vs sa_eigh3x3 ({mode})")
    _check_eigh_invariants(
        a, ev_v2.cpu(), vec_v2.cpu(), eval_rtol=1e-12, eval_atol=1e-13, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what=f"v2_kernels._eigh3x3_f64 ({mode})",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_TRITON, reason="CUDA + Triton required")
@pytest.mark.parametrize("dim", [3, 8, 15, 24, 32, 48])
@pytest.mark.parametrize("mode", ["generic", "repeated", "illcond", "indefinite", "zero"])
def test_jacobi_eigh_triton_and_warp_f64_match_torch_eigh(dim: int, mode: str) -> None:
    """CUDA ``jacobi.jacobi_eigh_triton`` (Warp f64 for m<=32, Triton f64 for m=48) and raw Triton kernel."""
    from nedo.nn.fused.jacobi import _jacobi_eigh_triton_kernel, jacobi_eigh_triton

    a = _make_sym_batch(1, dim, seed=340 + dim, mode=mode, cond=1e8)[0]
    a_d = a.cuda().contiguous()
    p_r, q_r = _get_round_robin_tensors(dim, a_d.device)

    res = jacobi_eigh_triton(a_d, p_r, q_r, sweeps=12, fast_f32=False)
    assert res is not None
    ev_f64, vec_f64 = res
    _check_eigh_invariants(
        a, ev_f64.cpu(), vec_f64.cpu(), eval_rtol=1e-11, eval_atol=1e-12, recon_rtol=1e-11, ortho_atol=1e-11,
        expect_sorted=False, what=f"jacobi_eigh_triton(f64) {dim}x{dim} ({mode})",
    )

    # Also invoke raw Triton kernel directly for every dim (including m <= 32 where wrapper picks Warp).
    m_even = dim + (dim % 2)
    half = m_even // 2
    n_rounds = m_even - 1
    m_pad = triton.next_power_of_2(m_even)
    half_pad = triton.next_power_of_2(half)
    b_buf = a_d.new_empty((m_even, m_even))
    vt_buf = a_d.new_empty((m_even, m_even))
    ev_tr = a_d.new_empty((dim,))
    vec_tr = a_d.new_empty((dim, dim))
    _jacobi_eigh_triton_kernel[(1,)](
        a_d, b_buf, vt_buf, ev_tr, vec_tr, p_r.contiguous(), q_r.contiguous(),
        M_REAL=dim, M_EVEN=m_even, HALF=half, M_PAD=m_pad, HALF_PAD=half_pad,
        N_ROUNDS=n_rounds, MAX_SWEEPS=12, num_warps=4 if m_even <= 32 else 8,
    )
    _check_eigh_invariants(
        a, ev_tr.cpu(), vec_tr.cpu(), eval_rtol=1e-11, eval_atol=1e-12, recon_rtol=1e-11, ortho_atol=1e-11,
        expect_sorted=False, what=f"_jacobi_eigh_triton_kernel {dim}x{dim} ({mode})",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("dim", [3, 8, 15, 24, 32])
@pytest.mark.parametrize("mode", ["generic", "repeated", "indefinite", "zero"])
def test_jacobi_eigh_warp_fast_f32_matches_torch_eigh(dim: int, mode: str) -> None:
    """CUDA Warp rescaled-f32 eigensolver (``fast_f32=True``) matches ``torch.linalg.eigh`` to f32 budget."""
    from nedo.nn.fused.jacobi import jacobi_eigh_triton

    a = _make_sym_batch(1, dim, seed=350 + dim, mode=mode, cond=1e3)[0]
    a_d = a.cuda().contiguous()
    p_r, q_r = _get_round_robin_tensors(dim, a_d.device)
    res = jacobi_eigh_triton(a_d, p_r, q_r, sweeps=10, fast_f32=True)
    assert res is not None
    ev_f32, vec_f32 = res
    _check_eigh_invariants(
        a, ev_f32.cpu(), vec_f32.cpu(), eval_rtol=5e-5, eval_atol=1e-5, recon_rtol=5e-5, ortho_atol=5e-5,
        expect_sorted=False, what=f"jacobi_eigh_triton(fast_f32) {dim}x{dim} ({mode})",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("mode", ["generic", "repeated", "indefinite", "zero"])
def test_spd_project_9x9_warp_matches_torch_eigh(mode: str) -> None:
    """``jacobi.spd_project_9x9_batched_wp`` matches exact ``torch.linalg.eigh`` PSD projection."""
    from nedo.nn.fused.jacobi import spd_project_9x9_batched_wp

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


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING jacobi-small-scale-tol: nn/fused/jacobi.py Warp f64 (_WP_JACOBI_F64_SRC) and Triton f64 "
        "(_jacobi_eigh_triton_kernel) set convergence tol = 1e-12 * max(mx, 1.0) instead of 1e-12 * mx, so "
        "for symmetric matrices with ||A|| ~ 1e-13, sweep_off <= 1e-12 triggers early exit after 1 sweep "
        "(~6% relative eigenvalue error vs 1e-15 for torch.linalg.eigh)."
    ),
)
def test_jacobi_warp_f64_small_scale_relative_accuracy() -> None:
    from nedo.nn.fused.jacobi import jacobi_eigh_triton

    a = _make_sym_batch(1, 8, seed=370, mode="generic", scale=1e-13)[0]
    a_d = a.cuda().contiguous()
    p_r, q_r = _get_round_robin_tensors(8, a_d.device)
    res = jacobi_eigh_triton(a_d, p_r, q_r, sweeps=12, fast_f32=False)
    assert res is not None
    _check_eigh_invariants(
        a, res[0].cpu(), res[1].cpu(), eval_rtol=1e-10, eval_atol=0.0, recon_rtol=1e-10, ortho_atol=1e-11,
        expect_sorted=False, what="Warp f64 scale=1e-13",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_TRITON, reason="CUDA + Triton required")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING v2-eigh3x3-abs-threshold: nn/fused/v2_kernels._jacobi_rot3 (used by sa_eigh3x3_sym_kernel) "
        "gates Givens rotations on absolute |a_pq| > 1e-30 instead of relative 1e-30 * (|app| + |aqq| + 1e-30), "
        "skipping every rotation when ||A|| ~ 1e-32 (~10% relative error vs 2e-16 for sa_amg._eigh3x3_jacobi)."
    ),
)
def test_triton_eigh3x3_tiny_scale_matches_sa_amg() -> None:
    from nedo.nn.fused.sa_amg_kernels import sa_eigh3x3_sym_kernel

    a = _make_sym_batch(4, 3, seed=371, mode="generic", scale=1e-32)
    ev_sa, vec_sa = _eigh3x3_jacobi(a, sweeps=6)
    _check_eigh_invariants(
        a, ev_sa, vec_sa, eval_rtol=1e-12, eval_atol=0.0, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what="sa_amg 3x3 scale=1e-32",
    )
    ev_tr = torch.empty((len(a), 3), dtype=torch.float64, device="cuda")
    vec_tr = torch.empty((len(a), 3, 3), dtype=torch.float64, device="cuda")
    sa_eigh3x3_sym_kernel[(1,)](a.cuda().contiguous(), ev_tr, vec_tr, len(a), ROWS=16)
    _check_eigh_invariants(
        a, ev_tr.cpu(), vec_tr.cpu(), eval_rtol=1e-12, eval_atol=0.0, recon_rtol=1e-12, ortho_atol=1e-12,
        expect_sorted=True, what="triton sa_eigh3x3 scale=1e-32",
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING jacobi-fast-f32-illcond: jacobi_eigh_triton(..., fast_f32=True) computes in rescaled float32 "
        "with sweeps capped at 6; on ill-conditioned matrices (cond=1e10), the smallest eigenvalues are swamped "
        "by float32 rounding (~1e-7 * lambda_max, >100% relative error on lambda_min)."
    ),
)
def test_jacobi_warp_fast_f32_ill_conditioned_small_eigenvalue() -> None:
    from nedo.nn.fused.jacobi import jacobi_eigh_triton

    a = _make_sym_batch(1, 12, seed=372, mode="illcond", cond=1e10)[0]
    a_d = a.cuda().contiguous()
    p_r, q_r = _get_round_robin_tensors(12, a_d.device)
    res = jacobi_eigh_triton(a_d, p_r, q_r, sweeps=12, fast_f32=True)
    assert res is not None
    ev_got = torch.sort(res[0].cpu()).values
    ev_ref = torch.linalg.eigh(a)[0]
    # Check elementwise relative error on every eigenvalue (including lambda_min = 1.0 vs lambda_max = 1e10).
    _assert_close(ev_got, ev_ref, rtol=1e-3, atol=0.0, what="Warp fast_f32 cond=1e10 elementwise evals")
