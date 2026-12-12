"""Float64 FD, O(3) invariance/equivariance, SPD Hessian, and 2-DOF wall-impact compliant yielding tests.

Covers PROB-004:
  * FixedJoint (6-DOF rigid attachment) and PrismaticJoint (1-DOF slider + orientation lock);
  * Unilateral C^2 joint angle/stroke limits (cubic-quadratic & IPC log barrier);
  * Implicit PD compliant impedance servo with smooth Pseudo-Huber torque/thrust saturation;
  * Exact analytical gradient, 3x3 diagonal blocks, 12x12/24x24 coupled Hessian, and HVP;
  * Single-finger 2-DOF high-speed wall-impact compliant yielding probe & prismatic gripper probe.
"""
from __future__ import annotations

import math
import unittest

import pytest
import torch

from nedo.physics.abd import (
    ABDSystem,
    BallJoint,
    DistanceJoint,
    FixedJoint,
    JointLimit,
    JointPDServo,
    PrismaticJoint,
    RevoluteJoint,
    abd_graph_edges,
    abd_metrics,
    embed_positions,
    solve_abd_newton,
    spd_project_dense,
    unpack_sym3x3,
)
from nedo.physics.abd.servo import (
    c2_unilateral_limit_potential,
    implicit_pd_servo_potential,
)

DTYPE = torch.float64


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _fd_grad(energy_fn, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    flat = q.reshape(-1)
    g = torch.zeros_like(flat)
    for i in range(flat.numel()):
        qp = flat.clone()
        qm = flat.clone()
        qp[i] += eps
        qm[i] -= eps
        g[i] = (energy_fn(qp.reshape(q.shape)) - energy_fn(qm.reshape(q.shape))) / (2.0 * eps)
    return g.reshape(q.shape)


def _fd_hessian(grad_fn, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Full FD Hessian as ``(N, 3, N, 3)``."""
    n = q.shape[0]
    flat = q.reshape(-1)
    h = torch.zeros((n * 3, n * 3), dtype=q.dtype, device=q.device)
    for i in range(n * 3):
        qp = flat.clone()
        qm = flat.clone()
        qp[i] += eps
        qm[i] -= eps
        h[:, i] = (grad_fn(qp.reshape(q.shape)) - grad_fn(qm.reshape(q.shape))).reshape(-1) / (2.0 * eps)
    return h.reshape(n, 3, n, 3)


def _fd_blocks(grad_fn, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    h = _fd_hessian(grad_fn, q, eps)
    n = q.shape[0]
    return torch.stack([h[i, :, i, :] for i in range(n)])


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _min_eig_sym3x3(h6: torch.Tensor) -> float:
    return float(torch.linalg.eigvalsh(unpack_sym3x3(h6)).min())


def _min_eig_dense(h: torch.Tensor) -> float:
    return float(torch.linalg.eigvalsh(0.5 * (h + h.transpose(-1, -2))).min())


def _random_o3(seed: int, *, reflection: bool = False) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    m = torch.randn(3, 3, generator=gen, dtype=DTYPE)
    q_mat, r_mat = torch.linalg.qr(m)
    q_mat = q_mat * torch.sign(torch.diagonal(r_mat)).unsqueeze(0)
    det = float(torch.linalg.det(q_mat))
    want_neg = reflection
    if (det < 0) != want_neg:
        q_mat[:, 0] = -q_mat[:, 0]
    return q_mat


def _rot_z(angle: float) -> torch.Tensor:
    c = math.cos(angle)
    s = math.sin(angle)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE)


def _rigid_state(lengths: torch.Tensor, centers: torch.Tensor, rots: torch.Tensor) -> torch.Tensor:
    """Build ABD nodes for per-body COM ``centers (B, 3)`` and rotations ``rots (B, 3, 3)``."""
    b = lengths.shape[0]
    if rots.ndim == 2:
        rots = rots.unsqueeze(0).expand(b, 3, 3)
    eye = torch.eye(3, dtype=DTYPE)
    scale = lengths.reshape(b, 1, 1)
    # Column k of R is R @ e_k -> transpose to get rows as node offsets
    offsets = scale * (rots @ eye).transpose(1, 2)  # (B, 3, 3), row k = L * R e_k
    nodes = torch.cat((centers.unsqueeze(1), centers.unsqueeze(1) + offsets), dim=1)
    return nodes.reshape(b * 4, 3)


def _apply_o3(q: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    return (q @ rot.T) + trans.reshape(1, 3)


def _assert_joint_calculus(
    tc: unittest.TestCase,
    joint,
    q: torch.Tensor,
    lengths: torch.Tensor,
    num_bodies: int,
    *,
    tol_grad: float = 1e-6,
    tol_hess: float = 1e-6,
    tol_hvp: float = 1e-6,
) -> None:
    """Verify energy->grad, grad->3x3 diag, grad->12x12/24x24 coupled Hessian, HVP, and SPD projection."""
    def energy_fn(qq: torch.Tensor) -> torch.Tensor:
        return joint.energy_grad_hess(qq, lengths, num_bodies, need_hess=False).energy

    def grad_fn(qq: torch.Tensor) -> torch.Tensor:
        return joint.energy_grad_hess(qq, lengths, num_bodies, need_hess=False).grad

    terms = joint.energy_grad_hess(q, lengths, num_bodies, need_hess=True)
    # 1. Analytical gradient vs Float64 central FD & PyTorch autograd
    fd_g = _fd_grad(energy_fn, q)
    tc.assertLess(_rel(terms.grad, fd_g), tol_grad)
    q_ag = q.clone().requires_grad_(True)
    e_ag = joint.energy_grad_hess(q_ag, lengths, num_bodies, need_hess=False).energy
    (g_ag,) = torch.autograd.grad(e_ag, q_ag)
    tc.assertLess(_rel(terms.grad, g_ag), 1e-10)

    # 2. per_row_energy consistency
    row_terms = joint.energy_grad_hess(q, lengths, num_bodies, need_hess=False, per_row_energy=True)
    tc.assertEqual(row_terms.energy.shape, (len(joint),))
    tc.assertLess(abs(float(row_terms.energy.sum()) - float(terms.energy)) / max(abs(float(terms.energy)), 1e-12), 1e-12)

    # 3. 3x3 diagonal blocks vs FD
    fd_h_full = _fd_hessian(grad_fn, q)
    fd_diag = torch.stack([fd_h_full[i, :, i, :] for i in range(q.shape[0])])
    tc.assertLess(_rel(unpack_sym3x3(terms.hess6), fd_diag), tol_hess)

    # 4. SPD projected 3x3 blocks strictly SPD
    terms_spd = joint.energy_grad_hess(q, lengths, num_bodies, need_hess=True, spd_eps=1e-6)
    tc.assertGreater(_min_eig_sym3x3(terms_spd.hess6), 0.0)

    # 5. Exact 12x12 or 24x24 coupled Hessian vs full FD Hessian (summed over rows onto global matrix)
    h_coupled = joint.coupled_hessian(q, lengths)
    expected_dim = 24 if joint.mode_b == "body" else 12
    tc.assertEqual(tuple(h_coupled.shape), (len(joint), expected_dim, expected_dim))
    n_dof = q.numel()
    h_assembled = torch.zeros((n_dof, n_dof), dtype=q.dtype)
    for row_idx in range(len(joint)):
        ba = int(joint.body_a[row_idx])
        idx = list(range(12 * ba, 12 * ba + 12))
        if joint.mode_b == "body":
            bb = int(joint.body_b[row_idx])
            idx += list(range(12 * bb, 12 * bb + 12))
        idx_t = torch.tensor(idx, dtype=torch.long)
        h_assembled[idx_t[:, None], idx_t[None, :]] += h_coupled[row_idx]
    tc.assertLess(_rel(h_assembled, fd_h_full.reshape(n_dof, n_dof)), tol_hess)

    # SPD-projected coupled Hessian
    h_coupled_spd = joint.coupled_hessian(q, lengths, spd_eps=1e-6)
    tc.assertGreater(_min_eig_dense(h_coupled_spd), 0.0)

    # 6. Exact HVP vs FD and vs assembled coupled Hessian matvec (both explicit q and cached q)
    gen = torch.Generator().manual_seed(913)
    v = torch.randn(q.shape, generator=gen, dtype=DTYPE)
    v = v / v.norm()
    eps = 1e-6
    fd_hvp = (grad_fn(q + eps * v) - grad_fn(q - eps * v)) / (2.0 * eps)
    hv_explicit = joint.hvp(v, lengths, num_bodies, q=q)
    tc.assertLess(_rel(hv_explicit, fd_hvp), tol_hvp)
    hv_matvec = (h_assembled @ v.reshape(-1)).reshape(q.shape)
    tc.assertLess(_rel(hv_explicit, hv_matvec), 1e-11)
    # Cached q path (exercised by unmodified ABDSystem.hvp)
    joint.energy_grad_hess(q, lengths, num_bodies, need_hess=False)
    hv_cached = joint.hvp(v, lengths, num_bodies)
    tc.assertLess(_rel(hv_cached, hv_explicit), 1e-13)


def _assert_o3_invariance_equivariance(
    tc: unittest.TestCase,
    joint,
    q: torch.Tensor,
    lengths: torch.Tensor,
    num_bodies: int,
) -> None:
    """Check strict O(3) invariance (rotations + reflections + translations) and gradient/HVP equivariance."""
    terms0 = joint.energy_grad_hess(q, lengths, num_bodies, need_hess=True)
    v = torch.randn_like(q)
    hv0 = joint.hvp(v, lengths, num_bodies, q=q)

    # Newton's 3rd law: sum of forces across all nodes == 0 for body-body potentials
    tc.assertLess(float(terms0.grad.sum(dim=0).norm()) / max(float(terms0.grad.norm()), 1e-12), 1e-11)

    for seed, reflection in ((101, False), (202, False), (303, True)):
        rot = _random_o3(seed, reflection=reflection)
        trans = torch.tensor([1.7, -2.3, 0.9], dtype=DTYPE)
        q_rot = _apply_o3(q, rot, trans)
        v_rot = v @ rot.T
        terms_r = joint.energy_grad_hess(q_rot, lengths, num_bodies, need_hess=True)
        hv_r = joint.hvp(v_rot, lengths, num_bodies, q=q_rot)

        e0 = float(terms0.energy)
        er = float(terms_r.energy)
        tc.assertLess(abs(er - e0) / max(abs(e0), 1e-12), 1e-11)
        tc.assertLess(_rel(terms_r.grad, terms0.grad @ rot.T), 1e-11)
        tc.assertLess(_rel(hv_r, hv0 @ rot.T), 1e-11)
        # 3x3 diagonal blocks transform as R H_i R^T
        h0_3x3 = unpack_sym3x3(terms0.hess6)
        hr_3x3 = unpack_sym3x3(terms_r.hess6)
        expected_hr = rot.unsqueeze(0) @ h0_3x3 @ rot.T.unsqueeze(0)
        tc.assertLess(_rel(hr_3x3, expected_hr), 1e-11)


# --------------------------------------------------------------------------------------------
# 1. Scalar C^2 potentials
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu
class TestScalarPotentials(unittest.TestCase):
    def test_cubic_limit_fd_and_c2_continuity(self):
        # Points spanning lower-quad, lower-cubic, dead-zone, upper-cubic, upper-quad
        vals = torch.tensor([-0.6, -0.5004, -0.5, 0.0, 0.8, 0.8004, 0.95], dtype=DTYPE)
        lo, hi, k, delta = -0.5, 0.8, 2500.0, 1e-3
        e, d1, d2 = c2_unilateral_limit_potential(vals, lo, hi, k, barrier="cubic", transition=delta)
        self.assertTrue(bool((d2 >= 0.0).all()))
        # Dead-zone is strictly zero
        self.assertEqual(float(e[3]), 0.0)
        self.assertEqual(float(d1[3]), 0.0)
        self.assertEqual(float(d2[3]), 0.0)
        # C^2 continuity across u=0 and u=delta
        eps_c = 1e-9
        for pt in (-0.5, -0.5 - delta, 0.8, 0.8 + delta):
            p = torch.tensor([pt - eps_c, pt + eps_c], dtype=DTYPE)
            ep, g1, g2 = c2_unilateral_limit_potential(p, lo, hi, k, barrier="cubic", transition=delta)
            self.assertLess(abs(float(ep[1] - ep[0])), 1e-6)
            self.assertLess(abs(float(g1[1] - g1[0])), 1e-5)
            self.assertLess(abs(float(g2[1] - g2[0])), 1e-2)
        # FD on active interior points
        eps = 1e-7
        active = torch.tensor([-0.6, -0.5004, 0.8004, 0.95], dtype=DTYPE)
        _, d1_a, d2_a = c2_unilateral_limit_potential(active, lo, hi, k, barrier="cubic", transition=delta)
        ep, g1p, _ = c2_unilateral_limit_potential(active + eps, lo, hi, k, barrier="cubic", transition=delta)
        em, g1m, _ = c2_unilateral_limit_potential(active - eps, lo, hi, k, barrier="cubic", transition=delta)
        self.assertLess(_rel(d1_a, (ep - em) / (2.0 * eps)), 1e-7)
        self.assertLess(_rel(d2_a, (g1p - g1m) / (2.0 * eps)), 1e-7)

    def test_log_barrier_fd_c2_and_infeasible_guard(self):
        lo, hi, k, d_hat = -0.4, 0.7, 150.0, 0.08
        active = torch.tensor([-0.38, -0.35, 0.65, 0.69], dtype=DTYPE)
        e, d1, d2 = c2_unilateral_limit_potential(active, lo, hi, k, barrier="log", margin=d_hat)
        self.assertTrue(bool((e > 0.0).all()))
        self.assertTrue(bool((d2 > 0.0).all()))
        self.assertLess(float(d1[0]), 0.0)   # lower bound pushes upward
        self.assertGreater(float(d1[3]), 0.0)  # upper bound pushes downward
        eps = 1e-7
        ep, g1p, _ = c2_unilateral_limit_potential(active + eps, lo, hi, k, barrier="log", margin=d_hat)
        em, g1m, _ = c2_unilateral_limit_potential(active - eps, lo, hi, k, barrier="log", margin=d_hat)
        self.assertLess(_rel(d1, (ep - em) / (2.0 * eps)), 1e-7)
        self.assertLess(_rel(d2, (g1p - g1m) / (2.0 * eps)), 1e-7)
        # Infeasible point returns +inf with zero NaNs
        bad = torch.tensor([-0.41, 0.0, 0.72], dtype=DTYPE)
        eb, g1b, g2b = c2_unilateral_limit_potential(bad, lo, hi, k, barrier="log", margin=d_hat)
        self.assertTrue(math.isinf(float(eb[0])) and float(eb[0]) > 0.0)
        self.assertEqual(float(eb[1]), 0.0)
        self.assertTrue(math.isinf(float(eb[2])) and float(eb[2]) > 0.0)
        self.assertFalse(bool(torch.isnan(eb).any()))
        self.assertFalse(bool(torch.isnan(g1b).any()))
        self.assertFalse(bool(torch.isnan(g2b).any()))

    def test_implicit_pd_servo_potential_fd_and_saturation(self):
        vals = torch.tensor([-5.0, -0.2, 0.1, 0.5, 100.0], dtype=DTYPE)
        tgt = 0.25
        prev = 0.15
        kp, kd, dt, tau_max = 30.0, 0.5, 1.0 / 60.0, 2.0
        e, d1, d2, tau = implicit_pd_servo_potential(
            vals, tgt, kp, kd=kd, prev_val=prev, target_vel=0.4, dt=dt, tau_max=tau_max
        )
        # Strictly bounded torque and strictly positive curvature everywhere
        self.assertTrue(bool((tau.abs() < tau_max).all()))
        self.assertTrue(bool((d2 > 0.0).all()))
        self.assertTrue(bool((e >= 0.0).all()))
        # FD check
        eps = 1e-7
        ep, g1p, _, _ = implicit_pd_servo_potential(
            vals + eps, tgt, kp, kd=kd, prev_val=prev, target_vel=0.4, dt=dt, tau_max=tau_max
        )
        em, g1m, _, _ = implicit_pd_servo_potential(
            vals - eps, tgt, kp, kd=kd, prev_val=prev, target_vel=0.4, dt=dt, tau_max=tau_max
        )
        self.assertLess(_rel(d1, (ep - em) / (2.0 * eps)), 1e-7)
        self.assertLess(_rel(d2, (g1p - g1m) / (2.0 * eps)), 1e-7)

        # Unsaturated mode
        eu, d1u, d2u, _ = implicit_pd_servo_potential(vals, tgt, kp, kd=kd, prev_val=prev, dt=dt, tau_max=None)
        epu, g1pu, _, _ = implicit_pd_servo_potential(vals + eps, tgt, kp, kd=kd, prev_val=prev, dt=dt, tau_max=None)
        emu, g1mu, _, _ = implicit_pd_servo_potential(vals - eps, tgt, kp, kd=kd, prev_val=prev, dt=dt, tau_max=None)
        self.assertLess(_rel(d1u, (epu - emu) / (2.0 * eps)), 1e-7)
        self.assertLess(_rel(d2u, (g1pu - g1mu) / (2.0 * eps)), 1e-7)
        self.assertTrue(torch.allclose(d2u, torch.full_like(vals, kp + kd / dt)))


# --------------------------------------------------------------------------------------------
# 2. FixedJoint, PrismaticJoint, and coupled Hessians
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu
class TestFixedAndPrismaticJoints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.num_bodies = 3
        self.lengths = torch.tensor([0.5, 0.4, 0.3], dtype=DTYPE)
        centers = torch.tensor([[0.0, 0.5, 0.0], [0.45, 0.55, -0.05], [0.85, 0.48, 0.08]], dtype=DTYPE)
        rots = torch.stack((_random_o3(1), _random_o3(2), _random_o3(3)))
        self.q = _rigid_state(self.lengths, centers, rots) + 0.025 * torch.randn(12, 3, dtype=DTYPE)

    def test_fixed_joint_body_body_fd_and_o3(self):
        joint = FixedJoint(
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([[0.15, -0.04, 0.02], [0.12, 0.03, -0.05]], dtype=DTYPE),
            torch.tensor([800.0, 1200.0], dtype=DTYPE),
            stiffness_rot=torch.tensor([350.0, 500.0], dtype=DTYPE),
            body_b=torch.tensor([1, 2], dtype=torch.long),
            local_b=torch.tensor([[-0.12, 0.03, 0.01], [-0.1, -0.02, 0.04]], dtype=DTYPE),
            frame_a=torch.stack((_random_o3(10), _random_o3(11))),
            frame_b=torch.stack((_random_o3(12), _random_o3(13))),
        )
        _assert_joint_calculus(self, joint, self.q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, joint, self.q, self.lengths, self.num_bodies)
        self.assertEqual(joint.orientation_error(self.q, self.lengths).shape, (2,))
        self.assertGreater(float(joint.drift(self.q, self.lengths).max()), 0.0)

    def test_fixed_joint_body_world_fd(self):
        joint = FixedJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.05, -0.02, 0.03]], dtype=DTYPE),
            900.0,
            stiffness_rot=400.0,
            world_b=torch.tensor([[0.1, 0.45, -0.02]], dtype=DTYPE),
            world_frame_b=_random_o3(14),
        )
        _assert_joint_calculus(self, joint, self.q, self.lengths, self.num_bodies)

    def test_prismatic_joint_body_body_fd_o3_and_free_slide(self):
        joint = PrismaticJoint(
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([[0.1, -0.03, 0.04], [0.05, 0.02, -0.02]], dtype=DTYPE),
            torch.tensor([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3]], dtype=DTYPE),
            torch.tensor([1500.0, 900.0], dtype=DTYPE),
            stiffness_rot=torch.tensor([600.0, 450.0], dtype=DTYPE),
            body_b=torch.tensor([1, 2], dtype=torch.long),
            local_b=torch.tensor([[-0.08, 0.02, -0.01], [-0.04, -0.05, 0.03]], dtype=DTYPE),
            axis_b=torch.tensor([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3]], dtype=DTYPE),
        )
        _assert_joint_calculus(self, joint, self.q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, joint, self.q, self.lengths, self.num_bodies)

        # Pure sliding along the rail has zero energy, zero transverse error, exact stroke
        rot = _random_o3(55)
        e_local = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
        s_true = 0.23
        c_b = torch.tensor([0.3, -0.4, 0.5], dtype=DTYPE)
        c_a = c_b + s_true * (rot @ e_local)
        q_slide = _rigid_state(
            torch.tensor([0.4, 0.4], dtype=DTYPE),
            torch.stack((c_a, c_b)),
            torch.stack((rot, rot)),
        )
        pj = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            e_local.unsqueeze(0),
            2000.0,
            stiffness_rot=1000.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.zeros(1, 3, dtype=DTYPE),
            axis_b=e_local.unsqueeze(0),
        )
        self.assertAlmostEqual(float(pj.stroke(q_slide, torch.tensor([0.4, 0.4], dtype=DTYPE))[0]), s_true, places=12)
        self.assertLess(float(pj.transverse_error(q_slide, torch.tensor([0.4, 0.4], dtype=DTYPE))[0]), 1e-13)
        self.assertLess(float(pj.orientation_error(q_slide, torch.tensor([0.4, 0.4], dtype=DTYPE))[0]), 1e-13)
        self.assertLess(float(pj.energy_grad_hess(q_slide, torch.tensor([0.4, 0.4], dtype=DTYPE), 2).energy), 1e-24)

    def test_prismatic_joint_body_world_fd(self):
        joint = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.05, 0.02, -0.01]], dtype=DTYPE),
            torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
            1200.0,
            stiffness_rot=700.0,
            world_b=torch.tensor([[0.0, 0.3, 0.0]], dtype=DTYPE),
            world_axis_b=torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
        )
        _assert_joint_calculus(self, joint, self.q, self.lengths, self.num_bodies)

    def test_existing_joints_coupled_hessian_fd(self):
        ball = BallJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.1, -0.05, 0.02]], dtype=DTYPE),
            700.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.1, 0.04, 0.03]], dtype=DTYPE),
        )
        rev = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            800.0,
            stiffness_axis=400.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.1, 0.0, 0.0]], dtype=DTYPE),
            axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        dist = DistanceJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.05, 0.05, 0.0]], dtype=DTYPE),
            0.25,
            500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.05, 0.02, 0.01]], dtype=DTYPE),
        )
        for j in (ball, rev):
            _assert_joint_calculus(self, j, self.q, self.lengths, self.num_bodies)
        # DistanceJoint requires explicit q in hvp
        h_d = dist.coupled_hessian(self.q, self.lengths)
        fd_h = _fd_hessian(lambda qq: dist.energy_grad_hess(qq, self.lengths, self.num_bodies).grad, self.q)
        self.assertLess(_rel(h_d[0], fd_h.reshape(36, 36)[:24, :24]), 1e-6)
        self.assertGreater(_min_eig_dense(spd_project_dense(h_d, 1e-6)), 0.0)


# --------------------------------------------------------------------------------------------
# 3. Unilateral C^2 JointLimit (Revolute & Prismatic)
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu
class TestJointLimits(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(456)
        self.num_bodies = 2
        self.lengths = torch.tensor([0.5, 0.4], dtype=DTYPE)

    def _hinge_state(self, angle: float, *, base_rot: torch.Tensor | None = None, noise: float = 0.015) -> torch.Tensor:
        r0 = torch.eye(3, dtype=DTYPE) if base_rot is None else base_rot
        r_a = r0 @ _rot_z(angle)
        centers = torch.tensor([[0.2, 0.5, 0.1], [0.0, 0.5, 0.1]], dtype=DTYPE)
        q = _rigid_state(self.lengths, centers, torch.stack((r_a, r0)))
        if noise > 0.0:
            gen = torch.Generator().manual_seed(777)
            q = q + noise * torch.randn(q.shape, generator=gen, dtype=DTYPE)
        return q

    def test_revolute_angle_measurement_and_wrap_interval(self):
        rev = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[-0.1, 0.0, 0.0]], dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE),
            axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        for deg in (-150.0, -45.0, 0.0, 37.5, 145.0):
            rad = math.radians(deg)
            q = self._hinge_state(rad, base_rot=_random_o3(33), noise=0.0)
            self.assertAlmostEqual(float(rev.angle(q, self.lengths)[0]), rad, places=12)

        # Interval crossing +-pi: [120 deg, 240 deg] centered at 180 deg has no branch cut at 180 deg!
        lim_wrap = JointLimit.for_revolute(
            rev, math.radians(120.0), math.radians(240.0), 500.0, barrier="cubic"
        )
        q_190 = self._hinge_state(math.radians(190.0), noise=0.0)
        self.assertAlmostEqual(float(lim_wrap.coordinate(q_190, self.lengths)[0]), math.radians(190.0), places=11)
        self.assertEqual(float(lim_wrap.overshoot(q_190, self.lengths)[0]), 0.0)

    def test_revolute_limit_cubic_body_body_fd_and_o3(self):
        rev = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[-0.1, 0.0, 0.0]], dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE),
            axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        lim = JointLimit.for_revolute(rev, math.radians(-10.0), math.radians(60.0), 4000.0, barrier="cubic")
        # Violating upper bound (70 deg > 60 deg)
        q_hi = self._hinge_state(math.radians(70.0), base_rot=_random_o3(8))
        _assert_joint_calculus(self, lim, q_hi, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, lim, q_hi, self.lengths, self.num_bodies)
        # Violating lower bound (-18 deg < -10 deg)
        q_lo = self._hinge_state(math.radians(-18.0), base_rot=_random_o3(9))
        _assert_joint_calculus(self, lim, q_lo, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, lim, q_lo, self.lengths, self.num_bodies)
        # Inside dead-zone (25 deg) -> zero energy & gradient
        q_mid = self._hinge_state(math.radians(25.0), noise=0.0)
        terms_mid = lim.energy_grad_hess(q_mid, self.lengths, self.num_bodies)
        self.assertEqual(float(terms_mid.energy), 0.0)
        self.assertEqual(float(terms_mid.grad.abs().max()), 0.0)

    def test_revolute_limit_log_body_body_and_world_fd_o3(self):
        rev_bb = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.zeros(1, 3, dtype=DTYPE),
            axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        lim_bb = JointLimit.for_revolute(
            rev_bb, math.radians(-20.0), math.radians(80.0), 200.0, barrier="log", margin=math.radians(8.0)
        )
        q_near_hi = self._hinge_state(math.radians(76.0), base_rot=_random_o3(17), noise=0.005)
        _assert_joint_calculus(self, lim_bb, q_near_hi, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, lim_bb, q_near_hi, self.lengths, self.num_bodies)

        rev_w = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            world_b=torch.zeros(1, 3, dtype=DTYPE),
            world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        lim_w = JointLimit.for_revolute(
            rev_w, math.radians(-20.0), math.radians(80.0), 200.0, barrier="log", margin=math.radians(8.0)
        )
        q_w = self._hinge_state(math.radians(-16.0), noise=0.005)
        _assert_joint_calculus(self, lim_w, q_w, self.lengths, self.num_bodies)

    def test_prismatic_limit_cubic_and_log_fd_o3(self):
        pj = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.04, -0.02, 0.01]], dtype=DTYPE),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
            1000.0,
            stiffness_rot=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.03, 0.02, -0.01]], dtype=DTYPE),
            axis_b=torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
        )
        rot = _random_o3(24)
        c_b = torch.tensor([0.0, 0.2, 0.0], dtype=DTYPE)
        c_a = c_b + 0.14 * (rot @ torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE))
        q = _rigid_state(self.lengths, torch.stack((c_a, c_b)), torch.stack((rot, rot))) + 0.005 * torch.randn(
            8, 3, dtype=DTYPE
        )
        lim_c = JointLimit.for_prismatic(pj, -0.05, 0.10, 5000.0, barrier="cubic")
        _assert_joint_calculus(self, lim_c, q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, lim_c, q, self.lengths, self.num_bodies)

        lim_l = JointLimit.for_prismatic(pj, -0.05, 0.25, 300.0, barrier="log", margin=0.08)
        _assert_joint_calculus(self, lim_l, q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, lim_l, q, self.lengths, self.num_bodies)


# --------------------------------------------------------------------------------------------
# 4. Implicit PD Compliant JointPDServo
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu
class TestJointPDServo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(789)
        self.num_bodies = 2
        self.lengths = torch.tensor([0.5, 0.4], dtype=DTYPE)

    def test_revolute_pd_servo_body_body_and_world_fd_o3(self):
        rev_bb = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.zeros(1, 3, dtype=DTYPE),
            axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        r0 = _random_o3(41)
        centers = torch.tensor([[0.1, 0.3, -0.2], [0.1, 0.3, -0.2]], dtype=DTYPE)
        q = _rigid_state(self.lengths, centers, torch.stack((r0 @ _rot_z(0.65), r0))) + 0.015 * torch.randn(
            8, 3, dtype=DTYPE
        )
        servo_bb = JointPDServo.for_revolute(
            rev_bb, target=-0.5, kp=40.0, kd=0.8, prev_angle=0.55, target_vel=-0.2, dt=1.0 / 60.0, tau_max=3.0
        )
        _assert_joint_calculus(self, servo_bb, q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, servo_bb, q, self.lengths, self.num_bodies)
        self.assertLess(float(servo_bb.torque(q, self.lengths).abs().max()), 3.0)

        # World-mode revolute servo
        rev_w = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            1000.0,
            stiffness_axis=500.0,
            world_b=torch.zeros(1, 3, dtype=DTYPE),
            world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        q_w = _rigid_state(self.lengths, centers, torch.stack((_rot_z(0.45), torch.eye(3, dtype=DTYPE)))) + (
            0.01 * torch.randn(8, 3, dtype=DTYPE)
        )
        servo_w = JointPDServo.for_revolute(
            rev_w, target=-0.8, kp=35.0, kd=0.5, prev_angle=0.4, dt=1.0 / 60.0, tau_max=2.5
        )
        _assert_joint_calculus(self, servo_w, q_w, self.lengths, self.num_bodies)
        self.assertLess(float(servo_w.torque(q_w, self.lengths).abs().max()), 2.5)

    def test_prismatic_pd_servo_body_body_and_world_fd_o3(self):
        pj = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.05, 0.01, -0.02]], dtype=DTYPE),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
            1000.0,
            stiffness_rot=500.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.05, -0.01, 0.02]], dtype=DTYPE),
            axis_b=torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
        )
        rot = _random_o3(61)
        c_b = torch.tensor([0.0, 0.2, 0.0], dtype=DTYPE)
        c_a = c_b + 0.12 * (rot @ torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE))
        q = _rigid_state(self.lengths, torch.stack((c_a, c_b)), torch.stack((rot, rot))) + 0.01 * torch.randn(
            8, 3, dtype=DTYPE
        )
        servo = JointPDServo.for_prismatic(
            pj, target=-0.05, kp=200.0, kd=4.0, prev_stroke=0.10, dt=1.0 / 60.0, tau_max=10.0
        )
        _assert_joint_calculus(self, servo, q, self.lengths, self.num_bodies)
        _assert_o3_invariance_equivariance(self, servo, q, self.lengths, self.num_bodies)
        self.assertLess(float(servo.torque(q, self.lengths).abs().max()), 10.0)

        pj_w = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
            1000.0,
            stiffness_rot=500.0,
            world_b=torch.zeros(1, 3, dtype=DTYPE),
            world_axis_b=torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
        )
        servo_w = JointPDServo.for_prismatic(
            pj_w, target=0.5, kp=150.0, kd=2.0, prev_stroke=0.15, dt=1.0 / 60.0, tau_max=8.0
        )
        _assert_joint_calculus(self, servo_w, q, self.lengths, self.num_bodies)
        self.assertLess(float(servo_w.torque(q, self.lengths).abs().max()), 8.0)

    def test_empty_batch_and_float32_roundtrip(self):
        empty_rev = RevoluteJoint(
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, 3, dtype=DTYPE),
            torch.zeros(0, 3, dtype=DTYPE),
            torch.zeros(0, dtype=DTYPE),
            stiffness_axis=torch.zeros(0, dtype=DTYPE),
            body_b=torch.zeros(0, dtype=torch.long),
            local_b=torch.zeros(0, 3, dtype=DTYPE),
            axis_b=torch.zeros(0, 3, dtype=DTYPE),
        )
        empty_lim = JointLimit.for_revolute(empty_rev, -0.5, 0.5, 100.0)
        empty_srv = JointPDServo.for_revolute(empty_rev, 0.0, 10.0, tau_max=1.0)
        q = torch.randn(4, 3, dtype=DTYPE)
        lengths = torch.tensor([0.5], dtype=DTYPE)
        for obj in (empty_lim, empty_srv):
            t = obj.energy_grad_hess(q, lengths, 1)
            self.assertEqual(float(t.energy), 0.0)
            self.assertEqual(float(t.grad.abs().max()), 0.0)
            self.assertEqual(obj.coupled_hessian(q, lengths).shape, (0, 24, 24))
            self.assertEqual(float(obj.hvp(q, lengths, 1, q=q).abs().max()), 0.0)

        # Float32 roundtrip via .to(torch.float32)
        pj = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
            500.0,
            stiffness_rot=500.0,
            world_b=torch.zeros(1, 3, dtype=DTYPE),
            world_axis_b=torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
        )
        srv = JointPDServo.for_prismatic(pj, 0.2, 50.0, kd=1.0, prev_stroke=0.0, tau_max=5.0)
        srv32 = srv.to(torch.float32)
        t32 = srv32.energy_grad_hess(q.float(), lengths.float(), 1)
        self.assertEqual(t32.grad.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(t32.energy)))


# --------------------------------------------------------------------------------------------
# 5. Single-Finger 2-DOF High-Speed Wall-Impact Compliant Yielding & Gripper Probes
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu
class TestCompliantYieldingProbes(unittest.TestCase):
    def _run_2dof_finger_wall_impact(self, *, barrier: str) -> dict[str, float]:
        """2-DOF articulated ABD finger swinging at high speed into a rigid wall & joint limit.

        Geometry (XY plane, hinge axis +Z):
          * Base pivot at world (0.0, 0.08, 0.0), rigid wall at ground_y = 0.0.
          * Body 0 (proximal phalanx): length 0.08 m, extents [0.08, 0.018, 0.018], mass 0.05 kg.
          * Body 1 (distal phalanx):   length 0.07 m, extents [0.07, 0.016, 0.016], mass 0.04 kg.
          * Joint 1 (world->body 0): limit [-85 deg, +85 deg], PD servo (kp=25, kd=0.35, tau_max=1.5 N*m).
          * Joint 2 (body 0->body 1): limit [-5 deg, +95 deg],  PD servo (kp=20, kd=0.25, tau_max=1.0 N*m).

        Trajectory:
          * Starts horizontal (+10 deg, +5 deg), sweeps rapidly downward toward unreachable target
            (-75 deg, -45 deg): Joint 2 hits its -5 deg lower limit while the fingertip impacts the
            rigid wall y = 0 at high speed and yields compliantly with |tau| <= tau_max.
          * Final 15 frames reverse target upward (+25 deg, +30 deg) to verify smooth lift-off recovery.
        """
        dt = 1.0 / 60.0
        lengths = torch.tensor([0.08, 0.07], dtype=DTYPE)
        masses = torch.tensor([0.05, 0.04], dtype=DTYPE)
        extents = torch.tensor([[0.08, 0.018, 0.018], [0.07, 0.016, 0.016]], dtype=DTYPE)
        base_pos = torch.tensor([[0.0, 0.08, 0.0]], dtype=DTYPE)
        z_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)

        j1 = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[-0.04, 0.0, 0.0]], dtype=DTYPE),
            z_axis,
            stiffness=2.0e5,
            stiffness_axis=2.0e4,
            world_b=base_pos,
            world_axis_b=z_axis,
        )
        j2 = RevoluteJoint(
            torch.tensor([1], dtype=torch.long),
            torch.tensor([[-0.035, 0.0, 0.0]], dtype=DTYPE),
            z_axis,
            stiffness=2.0e5,
            stiffness_axis=2.0e4,
            body_b=torch.tensor([0], dtype=torch.long),
            local_b=torch.tensor([[0.04, 0.0, 0.0]], dtype=DTYPE),
            axis_b=z_axis,
        )

        lim_k = 1.5e3 if barrier == "cubic" else 15.0
        lim_margin = None if barrier == "cubic" else math.radians(4.0)
        lim1 = JointLimit.for_revolute(
            j1, math.radians(-85.0), math.radians(85.0), lim_k, barrier=barrier, margin=lim_margin
        )
        lim2 = JointLimit.for_revolute(
            j2, math.radians(-5.0), math.radians(95.0), lim_k, barrier=barrier, margin=lim_margin
        )

        tau_max_1 = 1.5
        tau_max_2 = 1.0
        th1_init = math.radians(10.0)
        th2_init = math.radians(5.0)
        srv1 = JointPDServo.for_revolute(
            j1, target=math.radians(-75.0), kp=25.0, kd=0.35, prev_angle=th1_init, dt=dt, tau_max=tau_max_1
        )
        srv2 = JointPDServo.for_revolute(
            j2, target=math.radians(-45.0), kp=20.0, kd=0.25, prev_angle=th2_init, dt=dt, tau_max=tau_max_2
        )

        system = ABDSystem(
            lengths,
            masses,
            extents,
            kappa=2.0e7,
            dt=dt,
            gravity=9.81,
            joints=(j1, j2, lim1, lim2, srv1, srv2),
            ground_y=0.0,
            ground_k=1.0e6,
            ground_radius=0.005,
        )
        # Verify graph connectivity includes body 0 <-> body 1 cross edges
        edges = abd_graph_edges(2, (j1, j2, lim1, lim2, srv1, srv2))
        self.assertEqual(tuple(edges.shape), (2, 28))

        # Initial rigid pose matching (th1_init, th2_init)
        r1 = _rot_z(th1_init)
        r2 = _rot_z(th1_init + th2_init)
        c0 = base_pos[0] + r1 @ torch.tensor([0.04, 0.0, 0.0], dtype=DTYPE)
        pivot2 = base_pos[0] + r1 @ torch.tensor([0.08, 0.0, 0.0], dtype=DTYPE)
        c1 = pivot2 + r2 @ torch.tensor([0.035, 0.0, 0.0], dtype=DTYPE)
        q = _rigid_state(lengths, torch.stack((c0, c1)), torch.stack((r1, r2)))
        v = torch.zeros_like(q)

        # Verify assembled ABDSystem FD gradient & HVP at initial state
        inert0 = q.clone()
        terms0 = system.energy_grad_hess(q, inert0)
        self.assertLess(_rel(terms0.grad, _fd_grad(lambda qq: system.energy_grad_hess(qq, inert0).energy, q)), 1e-6)
        dv = torch.randn_like(q)
        dv = dv / dv.norm()
        fd_hv = (
            system.energy_grad_hess(q + 1e-6 * dv, inert0).grad
            - system.energy_grad_hess(q - 1e-6 * dv, inert0).grad
        ) / 2e-6
        system.energy_grad_hess(q, inert0)
        self.assertLess(_rel(system.hvp(q, dv), fd_hv), 1e-6)

        max_overshoot_deg = 0.0
        max_tau1 = 0.0
        max_tau2 = 0.0
        max_ortho = 0.0
        min_det = 10.0
        max_drift_mm = 0.0
        max_g_rms = 0.0
        max_newton = 0
        min_tip_y = 10.0
        wall_contact_seen = False
        tip_y_at_wall = 0.0

        tip_body = torch.tensor([1], dtype=torch.long)
        tip_local = torch.tensor([[0.035, -0.008, 0.0]], dtype=DTYPE)

        for frame in range(60):
            if frame == 42:
                # Phase 3: reverse upward to verify clean lift-off after compliant wall contact
                srv1.set_target(math.radians(25.0))
                srv2.set_target(math.radians(30.0))

            srv1.step_prev(q, lengths)
            srv2.step_prev(q, lengths)
            inertial = q + dt * v
            q_next, info = solve_abd_newton(system, q, inertial, max_newton=60, max_cg=200, tol_grms=1e-8)

            self.assertLess(info["g_star_rms"], 1e-7, f"frame {frame} failed to converge: {info}")
            self.assertLessEqual(info["e_star"], info["e0"] + 1e-12)

            v = (q_next - q) / dt
            q = q_next

            ov1_deg = math.degrees(float(lim1.overshoot(q, lengths)[0]))
            ov2_deg = math.degrees(float(lim2.overshoot(q, lengths)[0]))
            max_overshoot_deg = max(max_overshoot_deg, ov1_deg, ov2_deg)

            t1 = abs(float(srv1.torque(q, lengths)[0]))
            t2 = abs(float(srv2.torque(q, lengths)[0]))
            max_tau1 = max(max_tau1, t1)
            max_tau2 = max(max_tau2, t2)

            m = abd_metrics(q, lengths, (j1, j2, lim1, lim2, srv1, srv2))
            max_ortho = max(max_ortho, m["ortho_err_max"])
            min_det = min(min_det, m["det_min"])
            max_drift_mm = max(max_drift_mm, m["joint_drift_max_mm"])
            max_g_rms = max(max_g_rms, info["g_star_rms"])
            max_newton = max(max_newton, info["newton_iters"])

            tip_y = float(embed_positions(q, tip_body, tip_local, lengths)[0, 1])
            min_tip_y = min(min_tip_y, tip_y)
            if frame == 38:
                tip_y_at_wall = tip_y
                # Fingertip actually reached the wall and yielded instead of tracking -75 deg through the wall
                th1_now = math.degrees(float(j1.angle(q, lengths)[0]))
                self.assertGreater(th1_now, -65.0)  # yielded far above unreachable -75 deg behind wall
                if tip_y < 0.008:
                    wall_contact_seen = True

        tip_y_final = float(embed_positions(q, tip_body, tip_local, lengths)[0, 1])
        self.assertTrue(wall_contact_seen, f"expected fingertip to reach wall, tip_y@38={tip_y_at_wall:.4f}")
        self.assertGreater(tip_y_final, tip_y_at_wall + 0.04, "finger must lift off wall when target reverses")

        # Hard physical & M1 HOI acceptance thresholds
        self.assertLessEqual(max_overshoot_deg, 0.5)
        if barrier == "log":
            self.assertEqual(max_overshoot_deg, 0.0)
        self.assertLessEqual(max_tau1, tau_max_1)
        self.assertLessEqual(max_tau2, tau_max_2)
        self.assertGreater(max_tau1, 0.5 * tau_max_1)  # servo actually engaged saturation
        self.assertGreaterEqual(min_tip_y, 0.0)        # strict zero penetration into y=0 wall
        self.assertLess(max_ortho, 5e-3)
        self.assertGreater(min_det, 0.99)
        self.assertLess(max_drift_mm, 1.0)

        return {
            "max_overshoot_deg": max_overshoot_deg,
            "max_tau1": max_tau1,
            "max_tau2": max_tau2,
            "max_ortho": max_ortho,
            "min_det": min_det,
            "max_drift_mm": max_drift_mm,
            "max_g_rms": max_g_rms,
            "max_newton": float(max_newton),
            "min_tip_y": min_tip_y,
        }

    def test_2dof_finger_wall_impact_cubic_limit(self):
        stats = self._run_2dof_finger_wall_impact(barrier="cubic")
        self.assertLess(stats["max_overshoot_deg"], 0.5)

    def test_2dof_finger_wall_impact_log_barrier(self):
        stats = self._run_2dof_finger_wall_impact(barrier="log")
        self.assertEqual(stats["max_overshoot_deg"], 0.0)

    def test_prismatic_gripper_compliant_closing_probe(self):
        """Parallel-jaw prismatic slider closing onto stroke limit with saturated PD thrust."""
        dt = 1.0 / 60.0
        lengths = torch.tensor([0.06], dtype=DTYPE)
        masses = torch.tensor([0.08], dtype=DTYPE)
        extents = torch.tensor([[0.04, 0.04, 0.04]], dtype=DTYPE)
        pj = PrismaticJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
            stiffness=2.0e5,
            stiffness_rot=2.0e4,
            world_b=torch.tensor([[0.0, 0.10, 0.0]], dtype=DTYPE),
            world_axis_b=torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
        )
        lim = JointLimit.for_prismatic(pj, 0.0, 0.06, stiffness=1.0e5, barrier="cubic", transition=2e-4)
        f_max = 4.0
        srv = JointPDServo.for_prismatic(pj, target=-0.05, kp=400.0, kd=4.0, prev_stroke=0.05, dt=dt, tau_max=f_max)

        system = ABDSystem(
            lengths, masses, extents, kappa=5.0e6, dt=dt, gravity=0.0, joints=(pj, lim, srv)
        )
        q = _rigid_state(lengths, torch.tensor([[0.05, 0.10, 0.0]], dtype=DTYPE), torch.eye(3, dtype=DTYPE))
        v = torch.zeros_like(q)

        max_overshoot_mm = 0.0
        max_force = 0.0
        for _ in range(40):
            srv.step_prev(q, lengths)
            q_next, info = solve_abd_newton(system, q, q + dt * v, tol_grms=1e-9)
            self.assertLess(info["g_star_rms"], 1e-7)
            v = (q_next - q) / dt
            q = q_next
            max_overshoot_mm = max(max_overshoot_mm, float(lim.overshoot(q, lengths)[0]) * 1000.0)
            max_force = max(max_force, abs(float(srv.torque(q, lengths)[0])))

        self.assertLess(max_overshoot_mm, 0.5)
        self.assertLessEqual(max_force, f_max)
        self.assertLess(float(pj.stroke(q, lengths)[0]), 0.002)
        m = abd_metrics(q, lengths, (pj, lim, srv))
        self.assertLess(m["ortho_err_max"], 5e-3)
        self.assertLess(m["joint_drift_max_mm"], 1.0)

    def test_fixed_joint_rigid_drop_probe(self):
        """Two bodies fused by FixedJoint dropping onto ground maintain 6-DOF rigidity."""
        dt = 1.0 / 60.0
        lengths = torch.tensor([0.10, 0.10], dtype=DTYPE)
        masses = torch.tensor([0.5, 0.5], dtype=DTYPE)
        extents = torch.tensor([[0.10, 0.05, 0.05], [0.10, 0.05, 0.05]], dtype=DTYPE)
        fj = FixedJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.05, 0.0, 0.0]], dtype=DTYPE),
            stiffness=5.0e5,
            stiffness_rot=5.0e4,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.05, 0.0, 0.0]], dtype=DTYPE),
        )
        system = ABDSystem(
            lengths, masses, extents, kappa=5.0e6, dt=dt, gravity=9.81,
            joints=(fj,), ground_y=0.0, ground_k=1.0e5,
        )
        rot = _rot_z(math.radians(15.0))
        c0 = torch.tensor([0.0, 0.06, 0.0], dtype=DTYPE)
        c1 = c0 + rot @ torch.tensor([0.10, 0.0, 0.0], dtype=DTYPE)
        q = _rigid_state(lengths, torch.stack((c0, c1)), torch.stack((rot, rot)))
        v = torch.zeros_like(q)

        for _ in range(20):
            q_next, info = solve_abd_newton(system, q, q + dt * v, tol_grms=1e-9)
            self.assertLess(info["g_star_rms"], 1e-7)
            v = (q_next - q) / dt
            q = q_next

        m = abd_metrics(q, lengths, (fj,))
        self.assertLess(m["ortho_err_max"], 5e-3)
        self.assertLess(m["joint_drift_max_mm"], 1.0)
        self.assertLess(float(fj.orientation_error(q, lengths)[0]), 1e-2)


if __name__ == "__main__":
    unittest.main()
