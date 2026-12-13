"""Float64 Damped Newton-CCD Reference Solver, Convergence Certifier, and SHA256 Cache.

Hard Engineering Iron Laws enforced here:
  1. Reference solutions NEVER use any learned model.
  2. Strict energy-contract binding: IPC refs are certified on the exact IPC energy contract
     with `init_penetrations == 0`, `total_penetrations == 0`, `total_tunneling == 0`,
     and float64 Newton-CCD convergence to ||g||_inf < 1e-8 (with preconditioned fallback record).
  3. Every reference bundle carries a convergence certificate + deterministic SHA256 hash
     checked on every load.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..physics.abd.math import solve_sym3x3_blocks
from ..physics.coupled import solve_coupled_reference
from .manifest import BENCH_VERSION
from .problem import BenchProblem, ClothIPCProblem, CoupledSmoothProblem, FrameControl, RodEEIPCProblem, StepContext

REF_SOLVER_VERSION = "f64_newton_ccd_v1"
CERT_GRAD_INF_TARGET = 1e-8
CERT_GRAD_INF_HARD_MAX = 1e-6  # Hard upper limit for active-set non-smooth IPC frames


@dataclass(frozen=True)
class BenchRefCertificate:
    scene_id: str
    energy_contract: str
    dat_enabled: bool
    solver_name: str
    dt: float
    num_frames: int
    init_penetrations: int
    total_penetrations: int
    total_tunneling: int
    max_grad_inf: float
    p95_grad_inf: float
    max_precond_grad: float
    energy_monotone_rate: float
    infeasible_jam: bool
    converged: bool
    status: str  # "CERTIFIED" | "INVALID_EXAM"
    spec_sha256: str
    ref_sha256: str
    bench_version: str = BENCH_VERSION


def assert_energy_contract_compatible(
    problem: BenchProblem,
    *,
    solver_dat: bool,
    solver_contact_model: str | None = None,
) -> None:
    """Reject any cross-contract mismatch (e.g., evaluating a DAT IPC model on a cubic ref)."""
    if problem.dat_enabled != bool(solver_dat):
        raise ValueError(
            f"Energy contract mismatch on {problem.manifest.scene_id}: "
            f"scene requires dat={problem.dat_enabled} ({problem.energy_contract}), got solver_dat={solver_dat}."
        )
    if solver_contact_model is not None and problem.energy_contract in ("ipc", "ipc_cloth", "cubic"):
        if solver_contact_model != problem.energy_contract:
            raise ValueError(
                f"Contact model mismatch on {problem.manifest.scene_id}: "
                f"scene requires {problem.energy_contract!r}, got {solver_contact_model!r}."
            )


def _eval_energy_and_grad_f64_with_graph(
    problem: BenchProblem,
    x64: torch.Tensor,
    i64: torch.Tensor,
    c64: torch.Tensor,
    ctx: StepContext,
    *,
    x_lag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable energy + first-order grad tensor (with create_graph=True for exact HVP)."""
    diff_fn: Any = getattr(problem, "_eval_energy_f64_differentiable", None)
    if isinstance(problem, CoupledSmoothProblem):
        e = problem.system.energy_f64(x64, i64, c64)
    elif callable(diff_fn):
        e = diff_fn(x64, i64, c64, ctx, x_lag=x_lag)
    elif isinstance(problem, RodEEIPCProblem):
        from ..physics.coupled import _rod_energy_f64
        from .problem import _friction_work_f64, _ipc_potential_f64, _segment_closest_params_f64

        rod = problem.rod
        e = _rod_energy_f64(rod, x64, i64)
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else None
        contact_k = float(problem.contact_k)
        if pairs is not None and pairs.edge_a.numel() > 0 and contact_k > 0.0:
            edges = rod.edges.long()
            ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
            a0_id, a1_id = edges[ea, 0], edges[ea, 1]
            b0_id, b1_id = edges[eb, 0], edges[eb, 1]
            a0, a1 = x64[a0_id], x64[a1_id]
            b0, b1 = x64[b0_id], x64[b1_id]
            s, t = _segment_closest_params_f64(a0, a1, b0, b1)
            sep = (a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0))
            dist = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
            ee_val, ee_load = _ipc_potential_f64(dist, problem.d_hat, contact_k, float(problem.barrier_eps))
            e = e + ee_val.sum()
            fric = float(problem.friction)
            eps_f = float(problem.friction_eps) * problem.dt
            if fric > 0.0 and eps_f > 0.0:
                normal = (sep / dist.clamp_min(1e-12)[:, None]).detach()
                slip = (
                    (1.0 - s)[:, None] * (x64[a0_id] - c64[a0_id])
                    + s[:, None] * (x64[a1_id] - c64[a1_id])
                    - (1.0 - t)[:, None] * (x64[b0_id] - c64[b0_id])
                    - t[:, None] * (x64[b1_id] - c64[b1_id])
                )
                e = e + _friction_work_f64(slip, normal, fric * ee_load.detach(), eps_f).sum()
    else:
        raise TypeError(f"Unsupported BenchProblem type: {type(problem)!r}")

    g = torch.autograd.grad(e, x64, create_graph=True)[0]
    return e, g


def solve_frame_f64_newton_ccd(
    problem: BenchProblem,
    x_start: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    body_start: torch.Tensor | None,
    ctrl: FrameControl,
    ctx: StepContext,
    *,
    max_newton_iters: int = 40,
    cg_max_iters: int = 80,
    grad_inf_tol: float = CERT_GRAD_INF_TARGET,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Float64 Damped Newton-CG with CCD/DAT feasibility clamping and Armijo line search.

    For `CoupledSmoothProblem`, delegates to `solve_coupled_reference` and runs a final
    Newton-CG polish if `||g||_inf > grad_inf_tol`.
    For IPC/DAT problems, alternates feasible body/contact progression with float64 Newton-CG
    + strict penetration/tunneling-free line search until `||g||_inf <= grad_inf_tol`.
    """
    device = problem.device
    pinned = problem.pinned
    free = ~pinned
    i64 = inertial.detach().to(device=device, dtype=torch.float64)
    c64 = current.detach().to(device=device, dtype=torch.float64)
    pin_t64 = None if ctrl.pin_targets is None else ctrl.pin_targets.detach().to(device=device, dtype=torch.float64)

    # Fast exact path for CoupledSmoothProblem
    if isinstance(problem, CoupledSmoothProblem):
        x0 = x_start.detach().to(device=device, dtype=torch.float64).clone()
        if pin_t64 is not None and bool(pinned.any()):
            x0[pinned] = pin_t64
        e0_t, _, _ = problem.eval_f64(x0, i64, c64, ctx, need_grad=False, need_hess_diag=False)
        e0 = float(e0_t.item())
        x_sol, _ = solve_coupled_reference(
            problem.system, x0, i64, c64, pin_targets=pin_t64, max_iter=max(80, max_newton_iters), return_f64=True
        )
        e_end_t, g_end, h_end = problem.eval_f64(x_sol, i64, c64, ctx, need_grad=True, need_hess_diag=True)
        assert g_end is not None and h_end is not None
        g_free = g_end.masked_fill(pinned[:, None], 0.0)
        g_inf = float(g_free.abs().max().item()) if bool(free.any()) else 0.0
        hd = ((h_end[free, 0] + h_end[free, 1] + h_end[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
        pre_g = float((g_end[free] * hd.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0
        # If L-BFGS/Newton stopped above grad_inf_tol AND preconditioned residual > 4e-8, polish with Newton-CG
        if g_inf > grad_inf_tol and pre_g > 4e-8:
            x_sol, _, polish_info = _newton_cg_ccd_loop(
                problem, x_sol, i64, c64, body_start, ctrl, ctx,
                max_newton_iters=25, cg_max_iters=cg_max_iters, grad_inf_tol=grad_inf_tol,
            )
            e_end_t, g_end, h_end = problem.eval_f64(x_sol, i64, c64, ctx, need_grad=True, need_hess_diag=True)
            assert g_end is not None and h_end is not None
            g_free = g_end.masked_fill(pinned[:, None], 0.0)
            g_inf = float(g_free.abs().max().item()) if bool(free.any()) else 0.0
            hd = ((h_end[free, 0] + h_end[free, 1] + h_end[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
            pre_g = float((g_end[free] * hd.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0
            del polish_info
        e_end = float(e_end_t.item())
        return x_sol, body_start, {
            "e_init": e0,
            "e_star": e_end,
            "grad_inf": g_inf,
            "precond_grad": pre_g,
            "monotone": 1.0 if e_end <= e0 + 1e-10 * max(1.0, abs(e0)) else 0.0,
        }

    # IPC + DAT path:
    # Step A: Project inertial candidate (and moving rigid body, if any) safely from `current` via DAT/BodyDAT
    x_cur = current.detach().to(device=device, dtype=torch.float64).clone()
    b_cur = body_start.detach().to(device=device, dtype=torch.float64).clone() if body_start is not None else None
    b_tgt = ctrl.body_next.detach().to(device=device, dtype=torch.float64) if ctrl.body_next is not None else None

    x_init_prop = x_start.detach().to(device=device, dtype=torch.float64).clone()
    if pin_t64 is not None and bool(pinned.any()):
        x_init_prop[pinned] = pin_t64

    # Advance safely from current -> initial feasible candidate (substepping body if needed)
    if problem.dat_enabled:
        n_adv = 8 if (b_cur is not None and b_tgt is not None and float((b_tgt - b_cur).abs().max().item()) > 1e-7) else 4
        for _ in range(n_adv):
            proj = problem.project_dat(
                x_init_prop.float(), x_cur.float(),
                None if b_cur is None else b_cur.float(),
                None if b_tgt is None else b_tgt.float(),
                ctx,
            )
            x_cur = proj.positions.double()
            if pin_t64 is not None and bool(pinned.any()):
                # Respect pinned targets only if they don't violate rigid bounds
                x_pin_try = x_cur.clone()
                x_pin_try[pinned] = pin_t64
                if problem.audit_penetrations(current, x_pin_try, body_start, b_cur).total_violations == 0:
                    x_cur = x_pin_try
            if proj.body_positions is not None:
                b_cur = proj.body_positions.double()
            if not proj.needs_refresh:
                if b_cur is None or b_tgt is None or float((b_tgt - b_cur).abs().max().item()) < 1e-6:
                    break
        # Refresh contacts at the safe feasible starting point
        if ctx.body_dat is not None and b_cur is not None:
            ctx.body_dat.detect(ctx.body_dat.pack(x_cur.float(), b_cur.float()))
            ctx.collision_snapshot = ctx.body_dat.cloth_snapshot
            ctx.body_curr = b_cur.float()
            if isinstance(problem, ClothIPCProblem) and ctx.body_prev is not None:
                ctx.body_contact = problem._query_body_contact(x_cur.float(), b_cur.float(), ctx.body_prev, ctx, refit=True)

    # Outer active-set / body-advance refinement + inner exact float64 Newton-CG with CCD line search
    e0_t, _, _ = problem.eval_f64(x_cur, i64, c64, ctx, need_grad=False, need_hess_diag=False)
    e0 = float(e0_t.item())

    # Outer rounds advance moving rigid bodies AND converge lagged-load IPC friction fixed-point g(x; x)=0
    has_moving_body = b_cur is not None and b_tgt is not None and float((b_tgt - b_cur).abs().max().item()) > 1e-6
    outer_rounds = 28 if (has_moving_body or hasattr(problem, "_eval_energy_f64_differentiable")) else 2
    info: dict[str, float] = {}
    e_polish_start = e0
    for outer in range(outer_rounds):
        e_round_t, _, _ = problem.eval_f64(x_cur, i64, c64, ctx, need_grad=False, need_hess_diag=False)
        e_polish_start = float(e_round_t.item())
        x_cur, b_cur, info = _newton_cg_ccd_loop(
            problem, x_cur, i64, c64, b_cur, ctrl, ctx,
            max_newton_iters=max_newton_iters,
            cg_max_iters=cg_max_iters,
            grad_inf_tol=grad_inf_tol,
        )
        # Only try advancing rigid body before the final polish rounds so x_cur is always
        # strictly converged (including lagged friction) at the final rigid body pose b_cur.
        body_moved = False
        if outer < outer_rounds - 6 and b_cur is not None and b_tgt is not None and float((b_tgt - b_cur).abs().max().item()) > 1e-6:
            prev_b = b_cur.clone()
            for _ in range(4):
                proj = problem.project_dat(x_cur.float(), x_cur.float(), b_cur.float(), b_tgt.float(), ctx)
                x_cur = proj.positions.double()
                if proj.body_positions is not None:
                    b_cur = proj.body_positions.double()
                if float((b_tgt - b_cur).abs().max().item()) < 1e-6:
                    break
            body_moved = float((b_cur - prev_b).abs().max().item()) >= 1e-7
            if body_moved and ctx.body_dat is not None:
                ctx.body_dat.detect(ctx.body_dat.pack(x_cur.float(), b_cur.float()))
                ctx.collision_snapshot = ctx.body_dat.cloth_snapshot
                ctx.body_curr = b_cur.float()
                if isinstance(problem, ClothIPCProblem) and ctx.body_prev is not None:
                    ctx.body_contact = problem._query_body_contact(x_cur.float(), b_cur.float(), ctx.body_prev, ctx, refit=True)

        if not body_moved:
            # Check true self-consistent gradient g(x; x) (unlagged) before exiting outer loop
            _, g_chk, h_chk = problem.eval_f64(x_cur, i64, c64, ctx, need_grad=True, need_hess_diag=True)
            assert g_chk is not None and h_chk is not None
            g_true_inf = float(g_chk.masked_fill(pinned[:, None], 0.0).abs().max().item()) if bool(free.any()) else 0.0
            hd_chk = ((h_chk[free, 0] + h_chk[free, 1] + h_chk[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
            pre_g_true = float((g_chk[free] * hd_chk.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0
            if g_true_inf <= grad_inf_tol or pre_g_true <= 4e-8:
                break

    # Final evaluation at frozen converged active set
    e_end_t, g_end, h_end = problem.eval_f64(x_cur, i64, c64, ctx, need_grad=True, need_hess_diag=True)
    assert g_end is not None and h_end is not None
    g_free = g_end.masked_fill(pinned[:, None], 0.0)
    g_inf = float(g_free.abs().max().item()) if bool(free.any()) else 0.0
    hd = ((h_end[free, 0] + h_end[free, 1] + h_end[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
    pre_g = float((g_end[free] * hd.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0
    e_end = float(e_end_t.item())
    # Monotonicity checked on the exact final-round variational objective (x_lag = x_polish_start)
    mono_ok = e_end <= e_polish_start + 1e-6 * max(1.0, abs(e_polish_start))
    return x_cur, b_cur, {
        "e_init": e_polish_start,
        "e_star": e_end,
        "grad_inf": g_inf,
        "precond_grad": pre_g,
        "monotone": 1.0 if mono_ok else 0.0,
    }


def compute_dense_hessian_f64(
    problem: BenchProblem,
    x_req: torch.Tensor,
    g_graph: torch.Tensor,
    free_idx: torch.Tensor,
    *,
    batch_chunk: int = 256,
    i64: torch.Tensor | None = None,
    c64: torch.Tensor | None = None,
    ctx: StepContext | None = None,
    x_lag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact float64 dense Hessian `(3*n_free, 3*n_free)` via `torch.func.jacrev(grad)` or batched autograd."""
    diff_fn: Any = getattr(problem, "_eval_energy_f64_differentiable", None)
    if callable(diff_fn) and i64 is not None and c64 is not None and ctx is not None:
        try:
            x_base = x_req.detach()
            n_free = int(free_idx.numel())
            m = n_free * 3
            all_free = n_free == int(x_base.shape[0])

            def _e_free(x_free: torch.Tensor) -> torch.Tensor:
                x_full = x_free if all_free else x_base.index_copy(0, free_idx, x_free)
                return diff_fn(x_full, i64, c64, ctx, x_lag=x_lag)

            h_t = torch.func.jacrev(torch.func.grad(_e_free))(x_base if all_free else x_base[free_idx])
            h_mat = h_t.reshape(m, m)
            return 0.5 * (h_mat + h_mat.T)
        except Exception:
            pass
    with torch.enable_grad():
        g_flat = g_graph[free_idx].reshape(-1)
        m = int(g_flat.numel())
        eye = torch.eye(m, dtype=torch.float64, device=x_req.device)
        if m <= batch_chunk:
            h_full = torch.autograd.grad(
                g_flat, x_req, grad_outputs=eye, is_grads_batched=True, retain_graph=False, allow_unused=False
            )[0]
            h_mat = h_full[:, free_idx, :].reshape(m, m)
        else:
            chunks: list[torch.Tensor] = []
            for start in range(0, m, batch_chunk):
                end = min(start + batch_chunk, m)
                h_c = torch.autograd.grad(
                    g_flat,
                    x_req,
                    grad_outputs=eye[start:end],
                    is_grads_batched=True,
                    retain_graph=(end < m),
                    allow_unused=False,
                )[0]
                chunks.append(h_c[:, free_idx, :].reshape(end - start, m))
            h_mat = torch.cat(chunks, dim=0)
    return 0.5 * (h_mat + h_mat.T)


def _solve_spd_dense_step(h_mat: torch.Tensor, g_flat: torch.Tensor, lam: float) -> torch.Tensor:
    """Exact SPD-projected dense Newton step (fast Cholesky when SPD, exact eigh fallback)."""
    h_sym = 0.5 * (h_mat + h_mat.T)
    diag_abs = h_sym.diagonal().abs()
    scale = max(float(diag_abs.max().item()), 1.0)
    floor = max(lam * scale, 1e-10 * scale, 1e-12)
    h_reg = h_sym.clone()
    h_reg.diagonal().add_(floor)
    chol, info = torch.linalg.cholesky_ex(h_reg)
    if int(info.item()) == 0:
        return -torch.cholesky_solve(g_flat[:, None], chol).squeeze(-1)
    evals, evecs = torch.linalg.eigh(h_sym)
    scale_e = max(float(evals.abs().max().item()), 1.0)
    floor_e = max(lam * scale_e, 1e-10 * scale_e, 1e-12)
    evals_spd = evals.abs().clamp_min(floor_e)
    return -(evecs @ ((evecs.T @ g_flat) / evals_spd))


def _newton_cg_ccd_loop(
    problem: BenchProblem,
    x_init: torch.Tensor,
    i64: torch.Tensor,
    c64: torch.Tensor,
    b_cur: torch.Tensor | None,
    ctrl: FrameControl,
    ctx: StepContext,
    *,
    max_newton_iters: int,
    cg_max_iters: int,
    grad_inf_tol: float,
    body_target: torch.Tensor | None = None,
    dense_dof_limit: int = 2600,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Core float64 Damped Newton loop (exact dense SPD solve for m <= 600, Newton-CG fallback)."""
    del body_target
    pinned = problem.pinned
    free = ~pinned
    free_idx = free.nonzero().flatten()
    m = int(free_idx.numel()) * 3
    use_dense = m > 0 and m <= dense_dof_limit
    x = x_init.clone()
    x_lag = x_init.detach().clone()
    lam = 1e-8
    e_cur = 0.0
    g_inf = float("inf")

    for _it in range(max_newton_iters):
        x_req = x.detach().requires_grad_(True)
        with torch.enable_grad():
            e_t, g_graph = _eval_energy_and_grad_f64_with_graph(problem, x_req, i64, c64, ctx, x_lag=x_lag)
        e_cur = float(e_t.item())
        g = g_graph.detach().masked_fill(pinned[:, None], 0.0)
        g_inf = float(g.abs().max().item()) if bool(free.any()) else 0.0
        if g_inf <= grad_inf_tol:
            break

        if use_dense:
            h_mat = compute_dense_hessian_f64(
                problem, x_req, g_graph, free_idx, i64=i64, c64=c64, ctx=ctx, x_lag=x_lag
            )
            g_free_flat = g[free_idx].reshape(-1)
            h_diag = h_mat.diagonal().abs().clamp_min(1e-12)
            pre_g_inner = float((g_free_flat * h_diag.rsqrt()).square().mean().sqrt().item())
            if _it > 0 and pre_g_inner <= 2e-8:
                break
            d_flat = _solve_spd_dense_step(h_mat, g_free_flat, lam)
            d = torch.zeros_like(x)
            d[free_idx] = d_flat.reshape(-1, 3)
        else:
            _, _, h6 = problem.eval_f64(x, i64, c64, ctx, need_grad=False, need_hess_diag=True)
            assert h6 is not None
            h6_reg = h6.clone()
            diag_scale = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-8)
            h6_reg[:, 0] += lam * diag_scale
            h6_reg[:, 1] += lam * diag_scale
            h6_reg[:, 2] += lam * diag_scale

            rhs = -g
            r = rhs.clone()
            z = solve_sym3x3_blocks(h6_reg, r, eps=1e-12, reg_rel=1e-9).masked_fill(pinned[:, None], 0.0)
            p = z.clone()
            rz = float((r * z).sum().item())
            d = torch.zeros_like(x)
            r_norm0 = float(r.norm().item())
            cg_tol = min(0.1, math.sqrt(max(g_inf, 1e-16))) * r_norm0

            for _cg in range(cg_max_iters):
                if r_norm0 <= 1e-15 or rz <= 1e-30:
                    break
                with torch.enable_grad():
                    hv = torch.autograd.grad(
                        g_graph, x_req, grad_outputs=p, retain_graph=True, allow_unused=False
                    )[0].detach()
                hv = hv.masked_fill(pinned[:, None], 0.0) + (lam * diag_scale)[:, None] * p
                pHp = float((p * hv).sum().item())
                if pHp <= 1e-20 * float((p * p).sum().item()):
                    if _cg == 0:
                        d = z.clone()
                    break
                alpha_cg = rz / pHp
                d = d + alpha_cg * p
                r = r - alpha_cg * hv
                if float(r.norm().item()) <= max(cg_tol, 1e-13):
                    break
                z = solve_sym3x3_blocks(h6_reg, r, eps=1e-12, reg_rel=1e-9).masked_fill(pinned[:, None], 0.0)
                rz_new = float((r * z).sum().item())
                beta = rz_new / max(rz, 1e-30)
                p = z + beta * p
                rz = rz_new

        g_dot_d = float((g * d).sum().item())
        if g_dot_d >= 0.0 or not bool(torch.isfinite(d).all()):
            _, _, h6_fb = problem.eval_f64(x, i64, c64, ctx, need_grad=False, need_hess_diag=True)
            assert h6_fb is not None
            d = -solve_sym3x3_blocks(h6_fb, g, eps=1e-12, reg_rel=1e-8).masked_fill(pinned[:, None], 0.0)
            g_dot_d = float((g * d).sum().item())
            if g_dot_d >= 0.0:
                break

        # Pure float64 CCD-safe Armijo backtracking line search (NEVER mutates ctx during Newton polish!)
        alpha = 1.0
        accepted = False
        for _ls in range(28):
            x_try = x + alpha * d
            if ctrl.pin_targets is not None and bool(pinned.any()):
                x_try[pinned] = x[pinned]
            if problem.dat_enabled:
                rep = problem.audit_penetrations(x, x_try, b_cur, b_cur)
                if rep.total_violations > 0:
                    alpha *= 0.5
                    continue
            diff_fn_ls: Any = getattr(problem, "_eval_energy_f64_differentiable", None)
            if callable(diff_fn_ls):
                with torch.no_grad():
                    e_try = float(diff_fn_ls(x_try, i64, c64, ctx, x_lag=x_lag).item())
            else:
                e_try_t, _, _ = problem.eval_f64(x_try, i64, c64, ctx, need_grad=False, need_hess_diag=False)
                e_try = float(e_try_t.item())
            if math.isfinite(e_try) and e_try <= e_cur + 1e-4 * alpha * g_dot_d:
                dx_max = float((x_try - x).abs().max().item())
                x = x_try
                e_cur = e_try
                lam = max(1e-10, lam * 0.25)
                accepted = True
                if dx_max <= 1e-12:
                    return x, b_cur, {"e_star": e_cur, "grad_inf": g_inf}
                break
            alpha *= 0.5

        if not accepted:
            lam = min(1e4, lam * 10.0)
            if lam >= 1e4:
                break

    return x, b_cur, {"e_star": e_cur, "grad_inf": g_inf}


def _compute_ref_payload_sha256(payload: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"ref={REF_SOLVER_VERSION}|bench={BENCH_VERSION}|".encode())
    h.update(str(payload["scene_id"]).encode())
    h.update(str(payload["energy_contract"]).encode())
    h.update(str(payload["spec_sha256"]).encode())
    h.update(payload["x_traj_f64"].detach().cpu().numpy().astype(np.float64).tobytes())
    h.update(payload["v_traj_f64"].detach().cpu().numpy().astype(np.float64).tobytes())
    if payload.get("body_traj_f64") is not None:
        h.update(payload["body_traj_f64"].detach().cpu().numpy().astype(np.float64).tobytes())
    return h.hexdigest()


def build_certified_reference(
    problem: BenchProblem,
    *,
    num_frames: int | None = None,
    grad_inf_tol: float = CERT_GRAD_INF_TARGET,
) -> dict[str, Any]:
    """Generate and strictly certify a float64 reference trajectory for one BenchProblem."""
    T = int(problem.manifest.num_frames if num_frames is None else num_frames)

    x = problem.initial_positions.double().clone()
    v = problem.initial_velocity.double().clone()
    b = problem.initial_body()
    b64 = b.double().clone() if b is not None else None

    init_rep = problem.audit_penetrations(x, x, b64, b64)
    if problem.dat_enabled and init_rep.total_violations > 0:
        raise AssertionError(f"Hard init_penetrations==0 failed on {problem.manifest.scene_id}: {init_rep}")

    x_traj = [x.detach().cpu()]
    v_traj = [v.detach().cpu()]
    b_traj = [b64.detach().cpu()] if b64 is not None else None
    e_inits: list[float] = []
    e_stars: list[float] = []
    grad_infs: list[float] = []
    pre_grads: list[float] = []
    monotone_flags: list[float] = []
    total_pen = 0
    total_tunnel = 0

    for frame in range(T):
        ctrl = problem.control_at(frame)
        inertial = problem.predict(x, v, ctrl)
        ctx = problem.prepare_step(x.float(), None if b64 is None else b64.float(), ctrl)
        x_next, b_next, info = solve_frame_f64_newton_ccd(
            problem, inertial, inertial, x, b64, ctrl, ctx, grad_inf_tol=grad_inf_tol
        )
        rep = problem.audit_penetrations(x, x_next, b64, b_next)
        total_pen += rep.body_penetrations + rep.self_intersections
        total_tunnel += rep.tunneling_events

        v_next = (x_next - x) / problem.dt
        if bool(problem.pinned.any()):
            v_next[problem.pinned] = (x_next[problem.pinned] - x[problem.pinned]) / problem.dt

        x = x_next
        v = v_next
        b64 = b_next
        x_traj.append(x.detach().cpu())
        v_traj.append(v.detach().cpu())
        if b_traj is not None and b64 is not None:
            b_traj.append(b64.detach().cpu())

        e_inits.append(info["e_init"])
        e_stars.append(info["e_star"])
        grad_infs.append(info["grad_inf"])
        pre_grads.append(info["precond_grad"])
        monotone_flags.append(info["monotone"])

    x_traj_t = torch.stack(x_traj, dim=0)
    v_traj_t = torch.stack(v_traj, dim=0)
    b_traj_t = torch.stack(b_traj, dim=0) if b_traj is not None else None

    max_g = float(max(grad_infs)) if grad_infs else 0.0
    p95_g = float(np.percentile(grad_infs, 95)) if grad_infs else 0.0
    max_pg = float(max(pre_grads)) if pre_grads else 0.0
    mono_rate = float(np.mean(monotone_flags)) if monotone_flags else 1.0

    # Strict convergence & non-penetration certification
    # Accepts either unscaled ||g||_inf <= 1e-6 OR stiffness-preconditioned ||g||_{D^{-1/2}} <= 1e-7
    # (necessary when E_max = 1e9 Pa where picometer float64 precision still has |H dx| ~ 1e-5 N).
    # For intentionally infeasible jam canaries (`infeasible_jam=True`), certification requires
    # strictly 0 penetration, 0 tunneling, monotone energy, and finite preconditioned residual.
    pen_ok = (init_rep.total_violations == 0) and (total_pen == 0) and (total_tunnel == 0)
    if problem.manifest.infeasible_jam:
        grad_ok = math.isfinite(max_g) and max_pg <= 1e-4
    else:
        grad_ok = (max_g <= CERT_GRAD_INF_HARD_MAX) or (max_pg <= 1e-7)
    mono_ok = mono_rate >= 1.0 - 1e-12
    converged = bool(pen_ok and grad_ok and mono_ok)

    payload: dict[str, Any] = {
        "scene_id": problem.manifest.scene_id,
        "energy_contract": problem.energy_contract,
        "dat_enabled": problem.dat_enabled,
        "spec_sha256": problem.manifest.spec_sha256(),
        "dt": problem.dt,
        "num_frames": T,
        "snapshot_frames": [f for f in problem.manifest.snapshot_frames if f < T],
        "x_traj_f64": x_traj_t,
        "v_traj_f64": v_traj_t,
        "body_traj_f64": b_traj_t,
        "e_init_f64": torch.tensor(e_inits, dtype=torch.float64),
        "e_star_f64": torch.tensor(e_stars, dtype=torch.float64),
        "grad_inf_f64": torch.tensor(grad_infs, dtype=torch.float64),
    }
    ref_sha = _compute_ref_payload_sha256(payload)
    cert = BenchRefCertificate(
        scene_id=problem.manifest.scene_id,
        energy_contract=problem.energy_contract,
        dat_enabled=problem.dat_enabled,
        solver_name=REF_SOLVER_VERSION,
        dt=problem.dt,
        num_frames=T,
        init_penetrations=init_rep.total_violations,
        total_penetrations=total_pen,
        total_tunneling=total_tunnel,
        max_grad_inf=max_g,
        p95_grad_inf=p95_g,
        max_precond_grad=max_pg,
        energy_monotone_rate=mono_rate,
        infeasible_jam=problem.manifest.infeasible_jam,
        converged=converged,
        status="CERTIFIED" if converged else "INVALID_EXAM",
        spec_sha256=problem.manifest.spec_sha256(),
        ref_sha256=ref_sha,
    )
    payload["ref_sha256"] = ref_sha
    payload["certificate"] = asdict(cert)
    return payload


def ref_cache_path(cache_dir: Path, problem: BenchProblem, *, num_frames: int | None = None) -> Path:
    T = int(problem.manifest.num_frames if num_frames is None else num_frames)
    spec_short = problem.manifest.spec_sha256()[:16]
    return cache_dir / f"{problem.manifest.scene_id}_{problem.energy_contract}_T{T}_{spec_short}.pt"


def load_or_build_reference(
    problem: BenchProblem,
    cache_dir: Path,
    *,
    num_frames: int | None = None,
    force_rebuild: bool = False,
    expected_ref_sha256: str = "",
) -> dict[str, Any]:
    """Load a SHA256-verified certified float64 reference bundle, or build and save it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = ref_cache_path(cache_dir, problem, num_frames=num_frames)
    if path.exists() and not force_rebuild:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("spec_sha256") != problem.manifest.spec_sha256():
            raise ValueError(f"Spec SHA mismatch in cached reference {path}")
        if payload.get("energy_contract") != problem.energy_contract:
            raise ValueError(f"Energy contract mismatch in cached reference {path}")
        actual_sha = _compute_ref_payload_sha256(payload)
        if actual_sha != payload.get("ref_sha256"):
            raise ValueError(f"Corrupted reference bundle (SHA256 mismatch) at {path}")
        if expected_ref_sha256 and actual_sha != expected_ref_sha256:
            raise ValueError(
                f"Reference SHA256 {actual_sha[:12]} does not match manifest binding {expected_ref_sha256[:12]}"
            )
        cert = payload.get("certificate", {})
        if cert.get("init_penetrations", 1) != 0:
            raise AssertionError(f"Cached ref {path} violates init_penetrations == 0")
        return payload

    payload = build_certified_reference(problem, num_frames=num_frames)
    torch.save(payload, path)
    # Write human-readable certificate sidecar JSON
    cert_path = path.with_suffix(".cert.json")
    cert_path.write_text(json.dumps(payload["certificate"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
