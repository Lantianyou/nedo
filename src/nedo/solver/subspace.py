"""0-HVP Surrogate-Anchored Compact BFGS Secant Operator & 2D/4D Scale-Anchored Micro-Subspace.

Key theoretical & empirical laws:
  1. Anchoring Byrd-Nocedal-Schnabel compact BFGS on ``B_0 = H_surr_dyn`` (``amg_solver.spmv_batched``)
     preserves exact rigid-body SE(3), thin-shell bending, and dynamic-contact co-motion nullspaces at
     0 FD-HVPs.
  2. Unified Scale-Anchored trust (``w_d = 0.35, w_c = 0.15``) in BOTH training and evaluation breaks the
     exact zero-init saddle (``||dL/dtheta|| = 0``), prevents 0-homogeneity scale collapse, and suppresses
     unregularized ``B_0``-vs-``H_true`` cancellation spikes on nonlinear cloth/contact scenes.
  3. Descent, finiteness, and singular-solve safeguards execute identically in training and evaluation,
     keeping ``p_f64`` and ``coeffs`` strictly synchronized.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..kernels.dispatch import Secant4DFusedWorkspace, solve_subspace_4d_fused
from ..numerics.dynamic_contact_amg import DynamicContactSAAMGSolver


class SurrogateAnchoredSecantOp:
    """Zero-HVP SPD quasi-Newton Hessian operator ``B_k`` anchored on ``B_0 = H_surr_dyn`` (or ``M_loc`` fallback)."""

    def __init__(self, max_mem: int = 6) -> None:
        self.max_mem = int(max_mem)
        self._solver: DynamicContactSAAMGSolver | None = None
        self._b0_3x3: torch.Tensor | None = None
        self._free_m: torch.Tensor | None = None
        self._B0S: torch.Tensor | None = None    # (D, m)
        self._Y: torch.Tensor | None = None      # (D, m)
        self._M_inv: torch.Tensor | None = None  # (2m, 2m)

    @staticmethod
    @torch.no_grad()
    def append_pair(
        s_list: list[torch.Tensor],
        y_list: list[torch.Tensor],
        s: torch.Tensor,
        y: torch.Tensor,
        pinned: torch.Tensor,
        *,
        max_mem: int = 6,
    ) -> bool:
        """Curvature-filtered secant update for an accepted step."""
        pin_m = pinned[:, None]
        s64 = s.detach().double().masked_fill(pin_m, 0.0)
        y64 = y.detach().double().masked_fill(pin_m, 0.0)
        sy = float((s64 * y64).sum().item())
        sn = float(s64.norm().item())
        yn = float(y64.norm().item())
        if sn < 1e-14 or yn < 1e-14 or not (math.isfinite(sy) and math.isfinite(sn) and math.isfinite(yn)):
            return False
        if sy <= 1e-8 * sn * yn:
            return False
        s_list.append(s64)
        y_list.append(y64)
        while len(s_list) > max_mem:
            s_list.pop(0)
            y_list.pop(0)
        return True

    def _apply_b0_batched(self, v64: torch.Tensor) -> torch.Tensor:
        if self._solver is not None:
            return self._solver.spmv_batched(v64)
        assert self._b0_3x3 is not None and self._free_m is not None
        # (N, 3, 3) @ (N, 3, K) -> (N, 3, K)
        return torch.bmm(self._b0_3x3, v64).masked_fill(~self._free_m[:, :, None], 0.0)

    @torch.no_grad()
    def prepare_iter(
        self,
        s_list: list[torch.Tensor],
        y_list: list[torch.Tensor],
        *,
        solver: DynamicContactSAAMGSolver | None = None,
        b0_3x3: torch.Tensor | None = None,
        pinned: torch.Tensor | None = None,
        b0s_list: list[torch.Tensor] | None = None,
    ) -> None:
        """Anchor compact BFGS on ``solver.spmv_batched`` (preferred) or ``b0_3x3`` (standalone fallback)."""
        if solver is None and (b0_3x3 is None or pinned is None):
            raise ValueError("Provide either `solver` or both `b0_3x3` and `pinned`.")
        self._solver = solver
        if solver is not None:
            self._b0_3x3 = None
            self._free_m = solver.free_m
            dev = solver.dev
        else:
            assert b0_3x3 is not None and pinned is not None
            self._b0_3x3 = b0_3x3.detach().double()
            self._free_m = (~pinned)[:, None].expand(pinned.shape[0], 3)
            dev = self._b0_3x3.device

        self._B0S = None
        self._Y = None
        self._M_inv = None

        m = min(len(s_list), len(y_list))
        if m == 0:
            return

        S_stack = torch.stack(s_list[:m], dim=-1)  # (N, 3, m)
        if b0s_list is not None and len(b0s_list) >= m:
            B0S_stack = torch.stack(b0s_list[:m], dim=-1)
        else:
            B0S_stack = self._apply_b0_batched(S_stack)
        Y_stack = torch.stack(y_list[:m], dim=-1)

        # Fit newest k = m..1 pairs; drop oldest if 2k x 2k middle matrix M is ill-conditioned
        for start in range(m):
            k = m - start
            S_mat = S_stack[:, :, start:].reshape(-1, k)
            B0S_mat = B0S_stack[:, :, start:].reshape(-1, k)
            Y_mat = Y_stack[:, :, start:].reshape(-1, k)

            StB0S = S_mat.T @ B0S_mat
            StB0S = 0.5 * (StB0S + StB0S.T)
            StY = S_mat.T @ Y_mat
            L = torch.tril(StY, diagonal=-1)
            D_diag = torch.diagonal(StY)
            if bool((D_diag <= 1e-24).any()):
                continue

            M = torch.zeros((2 * k, 2 * k), dtype=torch.float64, device=dev)
            M[:k, :k] = StB0S
            M[:k, k:] = L
            M[k:, :k] = L.T
            M[k:, k:] = -torch.diag(D_diag)

            try:
                M_inv = torch.linalg.inv(M)
                if not bool(torch.isfinite(M_inv).all()):
                    continue
                res_err = float((M @ M_inv - torch.eye(2 * k, dtype=torch.float64, device=dev)).abs().max().item())
                if res_err > 1e-3:
                    continue
                self._B0S = B0S_mat
                self._Y = Y_mat
                self._M_inv = M_inv
                return
            except RuntimeError:
                continue

    @torch.no_grad()
    def apply_batched(self, V: torch.Tensor, *, precomputed_b0v: torch.Tensor | None = None) -> torch.Tensor:
        """Apply SPD ``B_k`` to batched vectors ``V (N, 3, K) -> (N, 3, K)`` float64 (0 FD-HVPs)."""
        assert self._free_m is not None
        V64 = V.detach().double().masked_fill(~self._free_m[:, :, None], 0.0)
        B0V = precomputed_b0v if precomputed_b0v is not None else self._apply_b0_batched(V64)
        if self._M_inv is None or self._B0S is None or self._Y is None:
            return B0V
        k_col = int(V64.shape[-1])
        V_flat = V64.reshape(-1, k_col)
        B0V_flat = B0V.reshape(-1, k_col)
        rhs = torch.cat((self._B0S.T @ V_flat, self._Y.T @ V_flat), dim=0)
        w = self._M_inv @ rhs
        m = int(self._B0S.shape[1])
        corr = self._B0S @ w[:m] + self._Y @ w[m:]
        out = (B0V_flat - corr).reshape_as(V64).masked_fill(~self._free_m[:, :, None], 0.0)

        v_bv = (V64 * out).sum(dim=(0, 1))
        v_b0v = (V64 * B0V).sum(dim=(0, 1))
        bad = (~torch.isfinite(out).all(dim=(0, 1))) | (v_bv <= 1e-6 * v_b0v.clamp_min(0.0))
        out = torch.where(bad[None, None, :], B0V, out)
        return out


@dataclass
class SubspaceSolveOutput:
    p_f64: torch.Tensor                  # (N, 3) float64 combined step (differentiable!)
    coeffs: list[float]
    q_nn_norm: torch.Tensor | None       # differentiable scale-normalized quadratic critic for neural anchor
    q_vc_norm: torch.Tensor | None       # differentiable scale-normalized quadratic critic for learned V-cycle


def _build_exact_bilinear_A(
    basis_v: list[torch.Tensor],
    hv_list: list[torch.Tensor],
    pinned: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Build exact bilinear Gram matrix ``A_{ij} = 0.5 (<v_i, (B v_j).det> + <v_j, (B v_i).det>)``."""
    pin_m = pinned[:, None]
    v64 = [v.to(dtype=torch.float64).masked_fill(pin_m, 0.0) for v in basis_v]
    m = len(v64)
    rows: list[torch.Tensor] = []
    for i in range(m):
        cols = [0.5 * ((v64[i] * hv_list[j]).sum() + (v64[j] * hv_list[i]).sum()) for j in range(m)]
        rows.append(torch.stack(cols))
    return torch.stack(rows), v64


def solve_subspace_2d_num(
    p_vcycle: torch.Tensor,
    s_prev: torch.Tensor,
    g_f64: torch.Tensor,
    pinned: torch.Tensor,
    secant_op: SurrogateAnchoredSecantOp,
    *,
    reg_eps: float = 1e-6,
    precomputed_hv: torch.Tensor | None = None,
) -> SubspaceSolveOutput:
    """Strict No-GNN control: 2D Subspace in ``span[p_vcycle, s_prev]``.

    Uses ``precomputed_hv`` (e.g. exact batched Warp FP64 HVP) when provided, falling back to
    0-HVP ``secant_op.apply_batched``. Preserves autograd on ``p_vcycle`` when ``requires_grad``
    is True and enforces identical finiteness & strict descent safeguards in training and inference.
    """
    pin_m = pinned[:, None]
    g64 = g_f64.detach().double().masked_fill(pin_m, 0.0)
    basis_v = [p_vcycle, s_prev.detach()]

    with torch.no_grad():
        if precomputed_hv is not None:
            BV_det = precomputed_hv.detach().double().masked_fill(pin_m[:, :, None], 0.0)
        else:
            V_det = torch.stack(
                [v.detach().double().masked_fill(pin_m, 0.0) for v in basis_v],
                dim=-1,
            )
            BV_det = secant_op.apply_batched(V_det)
    hv_list = [BV_det[:, :, 0], BV_det[:, :, 1]]

    A, v64 = _build_exact_bilinear_A(basis_v, hv_list, pinned)
    A = 0.5 * (A + A.T)
    b = torch.stack([(vi * g64).sum() for vi in v64])

    if not (bool(torch.isfinite(A.detach()).all()) and bool(torch.isfinite(b.detach()).all())):
        return SubspaceSolveOutput(
            p_f64=v64[0].masked_fill(pin_m, 0.0),
            coeffs=[1.0, 0.0],
            q_nn_norm=None,
            q_vc_norm=None,
        )

    c: torch.Tensor | None = None
    try:
        if A.requires_grad or b.requires_grad:
            # Detached spectral shift avoids repeated-eigenvalue NaN backward from torch.linalg.eigh
            with torch.no_grad():
                tr_scale = torch.diagonal(A).clamp_min(0.0).sum().clamp_min(1e-12)
                lam_floor = float(reg_eps) * float(tr_scale.item())
                min_ev = float(torch.linalg.eigvalsh(A).min().item())
                shift = lam_floor + (1.1 * (-min_ev) if min_ev < 0.0 else 0.0)
            eye2 = torch.eye(2, dtype=torch.float64, device=A.device)
            c = torch.linalg.solve(A + shift * eye2, -b)
        else:
            evals, evecs = torch.linalg.eigh(A)
            tr_scale = evals.clamp_min(0.0).sum().detach().clamp_min(1e-12)
            lam = float(reg_eps) * tr_scale
            evals_spd = torch.sqrt(evals * evals + lam * lam)
            c = -(evecs @ ((evecs.T @ b) / evals_spd))
    except RuntimeError:
        c = None

    if c is None or not bool(torch.isfinite(c.detach()).all()):
        p64 = v64[0]
        c_list = [1.0, 0.0]
    else:
        p64 = c[0] * v64[0] + c[1] * v64[1]
        slope = float((p64.detach() * g64).sum().item())
        is_valid = math.isfinite(slope) and (slope < 0.0) and bool(torch.isfinite(p64.detach()).all())
        if not is_valid:
            p64 = v64[0]
            c_list = [1.0, 0.0]
        else:
            c_list = [float(c[0].detach().item()), float(c[1].detach().item())]

    return SubspaceSolveOutput(
        p_f64=p64.masked_fill(pin_m, 0.0),
        coeffs=c_list,
        q_nn_norm=None,
        q_vc_norm=None,
    )


def solve_subspace_4d_anchored(
    z_fine: torch.Tensor,
    z_coarse: torch.Tensor,
    p_vcycle: torch.Tensor,
    s_prev: torch.Tensor,
    g_f64: torch.Tensor,
    pinned: torch.Tensor,
    secant_op: SurrogateAnchoredSecantOp,
    *,
    w_d: float = 0.35,
    w_c: float = 0.15,
    reg_eps: float = 1e-6,
    compute_critics: bool = False,
    use_fused: bool = True,
    return_coeffs_cpu: bool = True,
    precomputed_b0v: torch.Tensor | None = None,
    precomputed_hv: torch.Tensor | None = None,
    workspace: Secant4DFusedWorkspace | None = None,
) -> SubspaceSolveOutput:
    """4D Scale-Anchored Micro-Subspace ``[z_fine, z_coarse, p_vcycle, s_prev]``.

    Uses ``precomputed_hv`` (exact batched Warp FP64 HVP) when provided, otherwise 0-HVP
    ``secant_op.apply_batched``. Uses identical scale-anchored trust ``(w_d, w_c)``,
    singular-matrix handling, NaN/Inf guards, and strict descent fallback to ``p_vcycle``
    in both training and evaluation.
    """
    pin_m = pinned[:, None]
    g64 = g_f64.detach().double().masked_fill(pin_m, 0.0)
    basis_v = [z_fine, z_coarse, p_vcycle, s_prev.detach()]

    with torch.no_grad():
        V_det = torch.stack([v.detach().double().masked_fill(pin_m, 0.0) for v in basis_v], dim=-1)
        if precomputed_hv is not None:
            BV_det = precomputed_hv.detach().double().masked_fill(pin_m[:, :, None], 0.0)
        else:
            BV_det = secant_op.apply_batched(V_det, precomputed_b0v=precomputed_b0v)

    # Zero-cuSOLVER, block-reduced Triton + Warp fast path on CUDA inference (no autograd needed)
    needs_grad = compute_critics or any(v.requires_grad for v in basis_v)
    if use_fused and (not needs_grad) and g64.device.type == "cuda":
        p_fused, coeffs_t = solve_subspace_4d_fused(
            V_det,
            BV_det,
            g64,
            pinned.to(dtype=torch.uint8),
            w_d=w_d,
            w_c=w_c,
            reg_eps=reg_eps,
            workspace=workspace,
        )
        coeffs_list = [float(ci) for ci in coeffs_t.detach().cpu().tolist()] if return_coeffs_cpu else []
        return SubspaceSolveOutput(
            p_f64=p_fused,
            coeffs=coeffs_list,
            q_nn_norm=None,
            q_vc_norm=None,
        )

    hv_list = [BV_det[:, :, j] for j in range(4)]

    A, v64 = _build_exact_bilinear_A(basis_v, hv_list, pinned)
    A = 0.5 * (A + A.T)
    b = torch.stack([(vi * g64).sum() for vi in v64])

    if not (bool(torch.isfinite(A.detach()).all()) and bool(torch.isfinite(b.detach()).all())):
        return SubspaceSolveOutput(
            p_f64=v64[2].masked_fill(pin_m, 0.0),
            coeffs=[0.0, 0.0, 1.0, 0.0],
            q_nn_norm=None,
            q_vc_norm=None,
        )

    q_nn_norm: torch.Tensor | None = None
    q_vc_norm: torch.Tensor | None = None
    if compute_critics:
        ref_scale = (-b[2].detach()).clamp_min(1e-12)
        b_nn = b[0] + b[1]
        a_nn = A[0, 0] + A[1, 1] + 2.0 * A[0, 1]
        q_nn_norm = ((b_nn + 0.5 * a_nn) / ref_scale).clamp(-5.0, 10.0)
        if p_vcycle.requires_grad:
            q_vc_norm = ((b[2] + 0.5 * A[2, 2]) / ref_scale).clamp(-5.0, 10.0)

    # Detached spectral shift avoids torch.linalg.eigh repeated-eigenvalue NaN backward when z_fine == z_coarse == 0
    c_eff: torch.Tensor | None = None
    try:
        with torch.no_grad():
            tr_scale = torch.diagonal(A).clamp_min(0.0).sum().clamp_min(1e-12)
            lam_floor = float(reg_eps) * float(tr_scale.item())
            min_ev = float(torch.linalg.eigvalsh(A).min().item())
            shift = lam_floor + (1.1 * (-min_ev) if min_ev < 0.0 else 0.0)
        eye4 = torch.eye(4, dtype=torch.float64, device=A.device)
        A_spd = A + shift * eye4

        s_diag = torch.diagonal(A_spd).detach().clamp_min(lam_floor)
        r_vec = (
            torch.tensor([float(w_d), float(w_d), float(w_c), float(w_c)], dtype=torch.float64, device=A.device)
            * s_diag
        )
        A_reg = A_spd + torch.diag(r_vec)

        e_anchor = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=A.device)
        rhs = -(b + A_spd @ e_anchor)
        delta = torch.linalg.solve(A_reg, rhs)
        c_eff = e_anchor + delta
    except RuntimeError:
        c_eff = None

    if c_eff is None or not bool(torch.isfinite(c_eff.detach()).all()):
        p64 = v64[2]
        coeffs_out = [0.0, 0.0, 1.0, 0.0]
    else:
        p64 = c_eff[0] * v64[0] + c_eff[1] * v64[1] + c_eff[2] * v64[2] + c_eff[3] * v64[3]
        slope = float((p64.detach() * g64).sum().item())
        is_valid = math.isfinite(slope) and (slope < 0.0) and bool(torch.isfinite(p64.detach()).all())
        if not is_valid:
            p64 = v64[2]
            coeffs_out = [0.0, 0.0, 1.0, 0.0]
        else:
            coeffs_out = [float(ci.detach().item()) for ci in c_eff]

    return SubspaceSolveOutput(
        p_f64=p64.masked_fill(pin_m, 0.0),
        coeffs=coeffs_out,
        q_nn_norm=q_nn_norm,
        q_vc_norm=q_vc_norm,
    )


__all__ = [
    "SubspaceSolveOutput",
    "SurrogateAnchoredSecantOp",
    "solve_subspace_2d_num",
    "solve_subspace_4d_anchored",
]
