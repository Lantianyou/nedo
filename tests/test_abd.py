"""Float64 unit tests for the ABD + bilateral joint incremental potential (CPU, pure PyTorch)."""
import math
import unittest

import torch

from nedo.physics.abd import (
    ABDSystem,
    BallJoint,
    DistanceJoint,
    RevoluteJoint,
    abd_graph_edges,
    abd_mass_matrix,
    abd_metrics,
    affine_matrices,
    box_corner_samples,
    embed_positions,
    gravity_energy_grad,
    ground_contact_energy_grad_hess,
    ground_contact_hvp,
    inertia_energy_grad_hess,
    inertia_hvp,
    node_weights,
    ortho_energy_grad_hess,
    ortho_hvp,
    pack_sym3x3,
    scatter_vertex_forces,
    solve_abd_newton,
    solve_sym3x3_blocks,
    spd_project_sym3x3,
    sym3x3_matvec,
    unpack_sym3x3,
)

DTYPE = torch.float64


# --------------------------------------------------------------------------------------------
# finite-difference helpers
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


def _min_eig(h6: torch.Tensor) -> float:
    return float(torch.linalg.eigvalsh(unpack_sym3x3(h6)).min())


def _random_rotation(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    m = torch.randn(3, 3, generator=gen, dtype=DTYPE)
    q_mat, r_mat = torch.linalg.qr(m)
    q_mat = q_mat * torch.sign(torch.diagonal(r_mat)).unsqueeze(0)
    if float(torch.linalg.det(q_mat)) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    return q_mat


def _rigid_state(lengths: torch.Tensor, centers: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """``q[b,k] = p_b + L_b R e_k`` for every body (``q[b,0] = p_b``)."""
    eye = torch.eye(3, dtype=DTYPE)
    scale = lengths.reshape(-1, 1, 1)
    nodes = torch.cat((centers.unsqueeze(1), centers.unsqueeze(1) + scale * (rot @ eye).unsqueeze(0)), dim=1)
    return nodes.reshape(-1, 3)


class TestPackedSym3x3(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        m = torch.randn(7, 3, 3, dtype=DTYPE)
        m = 0.5 * (m + m.transpose(1, 2))
        h6 = pack_sym3x3(m)
        self.assertEqual(tuple(h6.shape), (7, 6))
        self.assertLess(_rel(unpack_sym3x3(h6), m), 1e-14)

    def test_matvec_and_solve(self):
        m = torch.randn(5, 3, 3, dtype=DTYPE)
        m = m @ m.transpose(1, 2) + 3.0 * torch.eye(3, dtype=DTYPE)
        h6 = pack_sym3x3(m)
        v = torch.randn(5, 3, dtype=DTYPE)
        self.assertLess(_rel(sym3x3_matvec(h6, v), torch.bmm(m, v.unsqueeze(-1)).squeeze(-1)), 1e-13)
        sol = solve_sym3x3_blocks(h6, v, eps=1e-18, reg_rel=0.0)
        ref = torch.linalg.solve(m, v.unsqueeze(-1)).squeeze(-1)
        self.assertLess(_rel(sol, ref), 1e-10)
        # With the default relative regularization it is still a good preconditioner solve.
        self.assertLess(_rel(solve_sym3x3_blocks(h6, v, eps=1e-18), ref), 1e-4)

    def test_spd_projection(self):
        m = torch.tensor([[[-2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 3.0]]], dtype=DTYPE)
        h6 = spd_project_sym3x3(pack_sym3x3(m), 1e-6)
        self.assertGreater(_min_eig(h6), 0.0)
        self.assertAlmostEqual(_min_eig(h6), 1e-6, places=9)
        # Already-SPD blocks are untouched.
        spd = pack_sym3x3(m @ m.transpose(1, 2) + torch.eye(3, dtype=DTYPE))
        self.assertLess(_rel(spd_project_sym3x3(spd, 1e-9), spd), 1e-12)


class TestKinematics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.num_bodies = 3
        self.lengths = torch.tensor([0.5, 0.25, 1.0], dtype=DTYPE)
        self.centers = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.5, -0.2], [-1.0, 2.0, 0.3]], dtype=DTYPE)

    def test_affine_is_identity_at_rest(self):
        q = _rigid_state(self.lengths, self.centers, torch.eye(3, dtype=DTYPE))
        a_mat = affine_matrices(q, self.lengths)
        self.assertLess(_rel(a_mat, torch.eye(3, dtype=DTYPE).expand_as(a_mat)), 1e-14)

    def test_affine_columns_and_weights(self):
        q = torch.randn(self.num_bodies * 4, 3, dtype=DTYPE)
        a_mat = affine_matrices(q, self.lengths)
        for b in range(self.num_bodies):
            for k in range(1, 4):
                expected = (q[4 * b + k] - q[4 * b]) / self.lengths[b]
                self.assertLess(float((a_mat[b, :, k - 1] - expected).norm()), 1e-14)
        local = torch.randn(11, 3, dtype=DTYPE)
        w = node_weights(local, self.lengths[torch.zeros(11, dtype=torch.long)])
        self.assertTrue(torch.allclose(w.sum(dim=-1), torch.ones(11, dtype=DTYPE), atol=1e-14))

    def test_embed_matches_affine_map(self):
        q = torch.randn(self.num_bodies * 4, 3, dtype=DTYPE)
        ids = torch.tensor([0, 1, 2, 0, 2], dtype=torch.long)
        local = torch.randn(5, 3, dtype=DTYPE)
        x = embed_positions(q, ids, local, self.lengths)
        a_mat = affine_matrices(q, self.lengths)
        for m in range(5):
            b = int(ids[m])
            expected = q[4 * b] + a_mat[b] @ local[m]
            self.assertLess(float((x[m] - expected).norm()), 1e-13)

    def test_embed_scatter_adjoint(self):
        q = torch.randn(self.num_bodies * 4, 3, dtype=DTYPE)
        ids = torch.tensor([0, 1, 2, 0, 2, 1, 1], dtype=torch.long)
        local = torch.randn(7, 3, dtype=DTYPE)
        f = torch.randn(7, 3, dtype=DTYPE)
        lhs = float((embed_positions(q, ids, local, self.lengths) * f).sum())
        rhs = float((q * scatter_vertex_forces(f, ids, local, self.lengths, self.num_bodies)).sum())
        self.assertLess(abs(lhs - rhs) / max(abs(lhs), 1e-12), 1e-12)

    def test_scatter_conserves_total_force(self):
        ids = torch.tensor([0, 1, 2], dtype=torch.long)
        local = torch.randn(3, 3, dtype=DTYPE)
        f = torch.randn(3, 3, dtype=DTYPE)
        g = scatter_vertex_forces(f, ids, local, self.lengths, self.num_bodies)
        self.assertLess(float((g.sum(dim=0) - f.sum(dim=0)).norm()), 1e-13)


class TestOrthogonality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.lengths = torch.tensor([0.5, 0.3], dtype=DTYPE)
        self.kappa = torch.tensor([2.0e3, 5.0e2], dtype=DTYPE)
        self.volumes = torch.tensor([0.02, 0.008], dtype=DTYPE)
        self.q = torch.randn(8, 3, dtype=DTYPE) * 0.08

    def _energy(self, q):
        return ortho_energy_grad_hess(q, self.lengths, self.kappa, self.volumes).energy

    def _grad(self, q):
        return ortho_energy_grad_hess(q, self.lengths, self.kappa, self.volumes).grad

    def test_energy_matches_definition(self):
        a_mat = affine_matrices(self.q, self.lengths)
        s_mat = a_mat.transpose(1, 2) @ a_mat - torch.eye(3, dtype=DTYPE)
        expected = 0.5 * (self.kappa * self.volumes * s_mat.square().sum(dim=(-2, -1))).sum()
        self.assertLess(_rel(ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes).energy, expected), 1e-13)

    def test_gradient_fd(self):
        terms = ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes)
        fd = _fd_grad(self._energy, self.q)
        self.assertLess(_rel(terms.grad, fd), 1e-6)

    def test_gradient_matches_autograd(self):
        q = self.q.clone().requires_grad_(True)
        energy = ortho_energy_grad_hess(q, self.lengths, self.kappa, self.volumes).energy
        (auto,) = torch.autograd.grad(energy, q)
        analytic = ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes).grad
        self.assertLess(_rel(analytic, auto), 1e-10)

    def test_hessian_blocks_fd(self):
        terms = ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes)
        fd = _fd_blocks(self._grad, self.q)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), fd), 1e-5)

    def test_hessian_blocks_match_autograd(self):
        def fn(qq):
            return ortho_energy_grad_hess(qq, self.lengths, self.kappa, self.volumes).energy

        h = torch.autograd.functional.hessian(fn, self.q)
        blocks = torch.stack([h[i, :, i, :] for i in range(self.q.shape[0])])
        analytic = unpack_sym3x3(ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes).hess6)
        self.assertLess(_rel(analytic, blocks), 1e-8)

    def test_hvp_fd(self):
        v = torch.randn_like(self.q)
        v = v / v.norm()
        eps = 1e-6
        fd = (self._grad(self.q + eps * v) - self._grad(self.q - eps * v)) / (2.0 * eps)
        analytic = ortho_hvp(self.q, v, self.lengths, self.kappa, self.volumes)
        self.assertLess(_rel(analytic, fd), 1e-6)

    def test_blocks_spd_near_rest_and_projected_always(self):
        # Small deformation: the exact blocks are already SPD and the projection is the identity.
        centers = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=DTYPE)
        q = _rigid_state(self.lengths, centers, torch.eye(3, dtype=DTYPE))
        q = q + 0.01 * torch.randn_like(q)
        exact = ortho_energy_grad_hess(q, self.lengths, self.kappa, self.volumes).hess6
        self.assertGreater(_min_eig(exact), 0.0)
        self.assertLess(_rel(spd_project_sym3x3(exact, 1e-9), exact), 1e-12)

        # Strong deformation: indefinite exact blocks, strictly SPD projected blocks.
        far = ortho_energy_grad_hess(self.q, self.lengths, self.kappa, self.volumes).hess6
        self.assertGreater(_min_eig(spd_project_sym3x3(far, 1e-6)), 0.0)

    def test_zero_energy_and_gradient_for_rigid_states(self):
        centers = torch.tensor([[0.3, 1.0, -0.4], [-1.2, 0.7, 2.0]], dtype=DTYPE)
        for seed in range(6):
            rot = _random_rotation(seed)
            q = _rigid_state(self.lengths, centers, rot)
            terms = ortho_energy_grad_hess(q, self.lengths, self.kappa, self.volumes)
            self.assertLess(float(terms.energy), 1e-18)
            self.assertLess(float(terms.grad.norm()), 1e-10)
            self.assertLess(float(terms.hess6[:, 0].min()), 0.0 + 1e9)  # finite
            self.assertTrue(torch.isfinite(terms.hess6).all())

    def test_energy_invariant_under_left_rotation(self):
        rot = _random_rotation(3)
        a_mat = affine_matrices(self.q, self.lengths)
        nodes = self.q.reshape(-1, 4, 3)
        rotated = nodes.clone()
        rotated[:, 1:] = nodes[:, :1] + (rot @ (nodes[:, 1:] - nodes[:, :1]).transpose(1, 2)).transpose(1, 2)
        e_before = float(self._energy(self.q))
        e_after = float(self._energy(rotated.reshape(-1, 3)))
        self.assertLess(abs(e_after - e_before) / max(abs(e_before), 1e-12), 1e-10)
        # sanity: the rotated state really is R @ A
        a_rot = affine_matrices(rotated.reshape(-1, 3), self.lengths)
        self.assertLess(_rel(a_rot, rot @ a_mat), 1e-12)


class TestMassInertiaGravity(unittest.TestCase):
    def setUp(self):
        self.lengths = torch.tensor([0.5, 0.25], dtype=DTYPE)
        self.masses = torch.tensor([2.0, 0.75], dtype=DTYPE)
        self.extents = torch.tensor([[0.4, 0.2, 0.3], [0.2, 0.2, 0.2]], dtype=DTYPE)
        self.dt = 1.0 / 60.0

    def test_mass_matrix_structure(self):
        m = abd_mass_matrix(self.masses, self.extents, self.lengths)
        self.assertEqual(tuple(m.shape), (2, 4, 4))
        self.assertLess(_rel(m, m.transpose(1, 2)), 1e-14)
        self.assertGreater(float(torch.linalg.eigvalsh(m).min()), 0.0)
        # Row sums carry the whole mass (rigid translation).
        row = m.sum(dim=-1)
        self.assertLess(float((row[:, 0] - self.masses).abs().max()), 1e-14)
        self.assertLess(float(row[:, 1:].abs().max()), 1e-14)
        # Closed form: M_0k = -m w_k^2 / (12 L^2).
        expected = -self.masses.unsqueeze(-1) * self.extents.square() / (12.0 * self.lengths.square().unsqueeze(-1))
        self.assertLess(_rel(m[:, 0, 1:], expected), 1e-14)

    def test_lumped_mass_is_diagonal_spd(self):
        m = abd_mass_matrix(self.masses, self.extents, self.lengths, lumped=True)
        diag = torch.diagonal(m, dim1=-2, dim2=-1)
        self.assertGreater(float(diag.min()), 0.0)
        self.assertLess(_rel(m, torch.diag_embed(diag)), 1e-14)  # purely diagonal
        full = abd_mass_matrix(self.masses, self.extents, self.lengths)
        self.assertLess(_rel(diag, torch.diagonal(full, dim1=-2, dim2=-1)), 1e-14)

    def test_rigid_translation_kinetic_energy(self):
        m = abd_mass_matrix(self.masses, self.extents, self.lengths)
        q = torch.randn(8, 3, dtype=DTYPE)
        dq = torch.randn(1, 3, dtype=DTYPE).expand(8, 3).contiguous()
        q.reshape(-1, 4, 3)
        dnodes = dq.reshape(-1, 4, 3)
        ke = 0.5 * torch.einsum("bij,bic,bjc->", m, dnodes, dnodes)
        self.assertLess(abs(float(ke) - 0.5 * float(self.masses.sum()) * float(dq[0].square().sum())), 1e-12)

    def test_inertia_grad_and_hessian_fd(self):
        torch.manual_seed(5)
        m = abd_mass_matrix(self.masses, self.extents, self.lengths)
        q = torch.randn(8, 3, dtype=DTYPE)
        inertial = q + 0.05 * torch.randn_like(q)

        def energy(qq):
            return inertia_energy_grad_hess(qq, inertial, m, self.dt).energy

        def grad(qq):
            return inertia_energy_grad_hess(qq, inertial, m, self.dt).grad

        terms = inertia_energy_grad_hess(q, inertial, m, self.dt)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6), 0.0)

    def test_inertia_hvp(self):
        torch.manual_seed(6)
        m = abd_mass_matrix(self.masses, self.extents, self.lengths)
        q = torch.randn(8, 3, dtype=DTYPE)
        inertial = q + 0.05 * torch.randn_like(q)
        v = torch.randn_like(q)
        hv = inertia_energy_grad_hess(q, inertial, m, self.dt).grad  # unused, keeps API exercised
        self.assertTrue(torch.isfinite(hv).all())
        eps = 1e-6
        fd = (
            inertia_energy_grad_hess(q + eps * v, inertial, m, self.dt).grad
            - inertia_energy_grad_hess(q - eps * v, inertial, m, self.dt).grad
        ) / (2.0 * eps)
        self.assertLess(_rel(inertia_hvp(v, m, self.dt), fd), 1e-8)

    def test_gravity_grad_fd(self):
        q = torch.randn(8, 3, dtype=DTYPE)
        terms = gravity_energy_grad(q, self.masses, 9.81)
        fd = _fd_grad(lambda qq: gravity_energy_grad(qq, self.masses, 9.81).energy, q)
        self.assertLess(_rel(terms.grad, fd), 1e-6)
        # Only the COM node of each body carries the weight.
        self.assertLess(float(terms.grad[[1, 2, 3, 5, 6, 7]].abs().max()), 1e-16)


class TestJoints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.lengths = torch.tensor([0.5, 0.4], dtype=DTYPE)
        self.num_bodies = 2
        self.q = torch.randn(8, 3, dtype=DTYPE) * 0.1
        self.local_a = torch.tensor([[0.1, -0.05, 0.2]], dtype=DTYPE)
        self.local_b = torch.tensor([[-0.05, 0.1, 0.02]], dtype=DTYPE)
        self.body_a = torch.tensor([0], dtype=torch.long)
        self.body_b = torch.tensor([1], dtype=torch.long)

    def test_ball_joint_body_body(self):
        joint = BallJoint(
            self.body_a, self.local_a, 1.5e3, body_b=self.body_b, local_b=self.local_b
        )

        def energy(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).energy

        def grad(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).grad

        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6), 0.0)
        # HVP
        v = torch.randn_like(self.q)
        eps = 1e-6
        fd = (grad(self.q + eps * v) - grad(self.q - eps * v)) / (2.0 * eps)
        self.assertLess(_rel(joint.hvp(v, self.lengths, self.num_bodies), fd), 1e-6)

    def test_ball_joint_body_world(self):
        world = torch.tensor([[0.7, 0.2, -0.1]], dtype=DTYPE)
        joint = BallJoint(self.body_a, self.local_a, 8.0e2, world_b=world)

        def energy(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).energy

        def grad(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).grad

        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6[:4]), 0.0)
        self.assertLess(float(terms.hess6[4:].abs().max()), 1e-16)  # body 1 untouched

    def test_ball_joint_body_vertex(self):
        verts = torch.randn(5, 3, dtype=DTYPE)
        joint = BallJoint(self.body_a, self.local_a, 4.0e2, vertex_b=torch.tensor([3], dtype=torch.long))

        def energy(qq, vv):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies, x_vertices=vv).energy

        def grad(qq, vv):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies, x_vertices=vv).grad

        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies, x_vertices=verts)
        self.assertLess(_rel(terms.grad, _fd_grad(lambda qq: energy(qq, verts), self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(lambda qq: grad(qq, verts), self.q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6[:4]), 0.0)

        # Gradient w.r.t. the deformable vertex (the coupling force).
        fd_v = _fd_grad(lambda vv: energy(self.q, vv), verts)
        self.assertLess(_rel(terms.grad_vertices, fd_v), 1e-6)
        self.assertLess(float(terms.grad_vertices[[0, 1, 2, 4]].abs().max()), 1e-16)

    def test_revolute_joint(self):
        joint = RevoluteJoint(
            self.body_a,
            self.local_a,
            torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
            6.0e2,
            stiffness_axis=2.5e2,
            body_b=self.body_b,
            local_b=self.local_b,
            axis_b=torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
        )

        def energy(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).energy

        def grad(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).grad

        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6), 0.0)

        v = torch.randn_like(self.q)
        eps = 1e-6
        fd = (grad(self.q + eps * v) - grad(self.q - eps * v)) / (2.0 * eps)
        self.assertLess(_rel(joint.hvp(v, self.lengths, self.num_bodies), fd), 1e-6)

    def test_revolute_joint_world_axis(self):
        joint = RevoluteJoint(
            self.body_a,
            self.local_a,
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            3.0e2,
            stiffness_axis=1.0e2,
            world_b=torch.tensor([[0.2, 0.4, 0.1]], dtype=DTYPE),
            world_axis_b=torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),
        )
        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        fd = _fd_grad(
            lambda qq: joint.energy_grad_hess(qq, self.lengths, self.num_bodies).energy, self.q
        )
        self.assertLess(_rel(terms.grad, fd), 1e-6)

    def test_distance_joint_stretched_and_compressed(self):
        probe = DistanceJoint(
            self.body_a, self.local_a, 1.0, 1.0, body_b=self.body_b, local_b=self.local_b
        )
        x_a, x_b = probe.anchor_positions(self.q, self.lengths)
        d_now = float((x_a - x_b).norm())

        # Stretched spring (d > d0): the exact blocks are SPD.
        joint = DistanceJoint(
            self.body_a, self.local_a, 0.5 * d_now, 9.0e2, body_b=self.body_b, local_b=self.local_b
        )

        def energy(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).energy

        def grad(qq):
            return joint.energy_grad_hess(qq, self.lengths, self.num_bodies).grad

        terms = joint.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)
        self.assertGreater(_min_eig(terms.hess6), 0.0)

        v = torch.randn_like(self.q)
        eps = 1e-6
        fd = (grad(self.q + eps * v) - grad(self.q - eps * v)) / (2.0 * eps)
        self.assertLess(_rel(joint.hvp(v, self.lengths, self.num_bodies, q=self.q), fd), 1e-6)

        # Compressed spring (d < d0): indefinite exact block -> projection makes it SPD.
        compressed = DistanceJoint(
            self.body_a, self.local_a, 2.0 * d_now, 9.0e2, body_b=self.body_b, local_b=self.local_b
        )
        terms_c = compressed.energy_grad_hess(self.q, self.lengths, self.num_bodies)
        self.assertLess(_min_eig(terms_c.hess6), 0.0)
        self.assertGreater(_min_eig(spd_project_sym3x3(terms_c.hess6, 1e-6)), 0.0)
        self.assertLess(
            _rel(
                unpack_sym3x3(terms_c.hess6),
                _fd_blocks(lambda qq: compressed.energy_grad_hess(qq, self.lengths, self.num_bodies).grad, self.q),
            ),
            1e-5,
        )

    def test_distance_joint_drift(self):
        joint = DistanceJoint(
            self.body_a, self.local_a, 0.30, 9.0e2, body_b=self.body_b, local_b=self.local_b
        )
        x_a, x_b = joint.anchor_positions(self.q, self.lengths)
        drift = joint.drift(self.q, self.lengths)
        self.assertAlmostEqual(float(drift[0]), abs(float((x_a - x_b).norm()) - 0.30), places=12)


class TestGroundContact(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.lengths = torch.tensor([0.5, 0.3], dtype=DTYPE)
        self.extents = torch.tensor([[0.4, 0.2, 0.3], [0.2, 0.3, 0.2]], dtype=DTYPE)
        self.ids, self.local = box_corner_samples(self.extents)
        self.num_bodies = 2
        self.q = torch.randn(8, 3, dtype=DTYPE) * 0.05

    def test_corner_samples(self):
        self.assertEqual(tuple(self.ids.shape), (16,))
        self.assertEqual(tuple(self.local.shape), (16, 3))
        self.assertLess(float((self.local.abs() - 0.5 * self.extents.repeat_interleave(8, dim=0)).abs().max()), 1e-15)

    def test_contact_energy_grad_hess_fd(self):
        kwargs = dict(ground_y=0.0, ground_k=2.0e4, ground_radius=0.0)

        def energy(qq):
            return ground_contact_energy_grad_hess(
                qq, self.ids, self.local, self.lengths, self.num_bodies, **kwargs
            ).energy

        def grad(qq):
            return ground_contact_energy_grad_hess(
                qq, self.ids, self.local, self.lengths, self.num_bodies, **kwargs
            ).grad

        terms = ground_contact_energy_grad_hess(
            self.q, self.ids, self.local, self.lengths, self.num_bodies, **kwargs
        )
        self.assertGreater(float(terms.energy), 0.0)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)
        # Contact alone is PSD (two zero tangential eigenvalues); with the projection it is SPD.
        self.assertGreaterEqual(_min_eig(terms.hess6), -1e-12)
        self.assertGreater(_min_eig(spd_project_sym3x3(terms.hess6, 1e-6)), 0.0)

    def test_contact_inactive_is_zero(self):
        q = self.q.clone()
        q[:, 1] += 10.0
        terms = ground_contact_energy_grad_hess(
            q, self.ids, self.local, self.lengths, self.num_bodies, ground_y=0.0, ground_k=1e4
        )
        self.assertEqual(float(terms.energy), 0.0)
        self.assertLess(float(terms.grad.abs().max()), 1e-16)

    def test_contact_hvp(self):
        kwargs = dict(ground_y=0.0, ground_k=2.0e4, ground_radius=0.0)
        v = torch.randn_like(self.q)
        eps = 1e-6
        grad = lambda qq: ground_contact_energy_grad_hess(  # noqa: E731
            qq, self.ids, self.local, self.lengths, self.num_bodies, **kwargs
        ).grad
        fd = (grad(self.q + eps * v) - grad(self.q - eps * v)) / (2.0 * eps)
        analytic = ground_contact_hvp(
            self.q, v, self.ids, self.local, self.lengths, self.num_bodies, **kwargs
        )
        self.assertLess(_rel(analytic, fd), 1e-6)


class TestGraphAndMetrics(unittest.TestCase):
    def test_graph_edges(self):
        edges = abd_graph_edges(2, ())
        self.assertEqual(tuple(edges.shape), (2, 12))
        self.assertTrue(bool((edges[0] < edges[1]).all()))

        joint = BallJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            1.0,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.zeros(1, 3, dtype=DTYPE),
        )
        edges = abd_graph_edges(2, (joint,))
        self.assertEqual(tuple(edges.shape), (2, 28))  # 12 intra + 16 cross
        self.assertTrue(bool((edges[0] < edges[1]).all()))

        world = BallJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            1.0,
            world_b=torch.zeros(1, 3, dtype=DTYPE),
        )
        self.assertEqual(tuple(abd_graph_edges(2, (world,)).shape), (2, 12))

    def test_metrics_rest_state(self):
        lengths = torch.tensor([0.5, 0.5], dtype=DTYPE)
        centers = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=DTYPE)
        q = _rigid_state(lengths, centers, _random_rotation(2))
        joint = BallJoint(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([[0.5, 0.0, 0.0]], dtype=DTYPE),
            1.0e3,
            body_b=torch.tensor([1], dtype=torch.long),
            local_b=torch.tensor([[-0.5, 0.0, 0.0]], dtype=DTYPE),
        )
        # Anchors only coincide in the unrotated frame; check the drift there.
        q_rest = _rigid_state(lengths, centers, torch.eye(3, dtype=DTYPE))
        m = abd_metrics(q_rest, lengths, (joint,))
        self.assertLess(m["ortho_err_max"], 1e-12)
        self.assertLess(m["ortho_err_rms"], 1e-12)
        self.assertAlmostEqual(m["det_min"], 1.0, places=10)
        self.assertLess(m["joint_drift_max_mm"], 1e-9)
        self.assertLess(m["joint_drift_rms_mm"], 1e-9)

        m_rot = abd_metrics(q, lengths, (joint,))
        self.assertLess(m_rot["ortho_err_max"], 1e-12)
        self.assertGreater(m_rot["joint_drift_max_mm"], 0.0)

    def test_metrics_detects_distortion(self):
        lengths = torch.tensor([0.5], dtype=DTYPE)
        q = _rigid_state(lengths, torch.zeros(1, 3, dtype=DTYPE), torch.eye(3, dtype=DTYPE))
        q[1] += torch.tensor([0.1, 0.0, 0.0], dtype=DTYPE)
        m = abd_metrics(q, lengths, ())
        self.assertGreater(m["ortho_err_max"], 1e-3)
        self.assertGreater(m["ortho_err_rms"], 1e-3)
        self.assertGreater(m["det_min"], 1.0)
        self.assertEqual(m["joint_drift_max_mm"], 0.0)


class TestSystemAndSolver(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.lengths = torch.tensor([0.5, 0.4], dtype=DTYPE)
        self.masses = torch.tensor([2.0, 1.0], dtype=DTYPE)
        self.extents = torch.tensor([[0.4, 0.2, 0.3], [0.3, 0.3, 0.3]], dtype=DTYPE)
        self.joints = (
            BallJoint(
                torch.tensor([0], dtype=torch.long),
                torch.tensor([[0.2, 0.0, 0.0]], dtype=DTYPE),
                1.0e5,
                body_b=torch.tensor([1], dtype=torch.long),
                local_b=torch.tensor([[-0.2, 0.0, 0.0]], dtype=DTYPE),
            ),
            RevoluteJoint(
                torch.tensor([0], dtype=torch.long),
                torch.tensor([[0.2, 0.0, 0.0]], dtype=DTYPE),
                torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
                1.0e5,
                stiffness_axis=1.0e4,
                body_b=torch.tensor([1], dtype=torch.long),
                local_b=torch.tensor([[-0.2, 0.0, 0.0]], dtype=DTYPE),
                axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            ),
        )
        self.system = ABDSystem(
            self.lengths,
            self.masses,
            self.extents,
            kappa=1.0e5,
            dt=1.0 / 60.0,
            gravity=9.81,
            joints=self.joints,
            ground_y=0.0,
            ground_k=2.0e4,
            ground_radius=0.0,
        )
        centers = torch.tensor([[0.0, 0.12, 0.0], [0.7, 0.14, 0.0]], dtype=DTYPE)
        self.q_rest = self.system.rest_positions(centers)
        self.q = self.q_rest + 0.02 * torch.randn(8, 3, dtype=DTYPE)
        self.inertial = self.q_rest + 0.01 * torch.randn(8, 3, dtype=DTYPE)

    def test_system_grad_hess_fd(self):
        def energy(qq):
            return self.system.energy_grad_hess(qq, self.inertial).energy

        def grad(qq):
            return self.system.energy_grad_hess(qq, self.inertial).grad

        terms = self.system.energy_grad_hess(self.q, self.inertial)
        self.assertLess(_rel(terms.grad, _fd_grad(energy, self.q)), 1e-6)
        self.assertLess(_rel(unpack_sym3x3(terms.hess6), _fd_blocks(grad, self.q)), 1e-5)

    def test_system_hvp_fd(self):
        v = torch.randn_like(self.q)
        v = v / v.norm()
        eps = 1e-6
        fd = (
            self.system.energy_grad_hess(self.q + eps * v, self.inertial).grad
            - self.system.energy_grad_hess(self.q - eps * v, self.inertial).grad
        ) / (2.0 * eps)
        self.assertLess(_rel(self.system.hvp(self.q, v), fd), 1e-6)

    def test_system_blocks_spd(self):
        terms = self.system.energy_grad_hess(self.q, self.inertial)
        self.assertGreater(_min_eig(spd_project_sym3x3(terms.hess6, 1e-6)), 0.0)
        # The unprojected total block is SPD too, because inertia + ortho dominate.
        self.assertGreater(_min_eig(terms.hess6), 0.0)

    def test_newton_solver_converges(self):
        q_sol, info = solve_abd_newton(self.system, self.q, self.inertial, tol_grms=1e-10)
        self.assertEqual(q_sol.dtype, torch.float64)
        self.assertLess(info["g_star_rms"], 1e-8)
        self.assertLessEqual(info["e_star"], info["e0"])
        self.assertGreater(info["newton_iters"], 0)

        # Independent stationarity check with autograd through the analytic energy.
        q_chk = q_sol.clone().requires_grad_(True)
        energy = self.system.energy_grad_hess(q_chk, self.inertial).energy
        (auto_grad,) = torch.autograd.grad(energy, q_chk)
        self.assertLess(float(auto_grad.norm()), 1e-5)

        metrics = abd_metrics(q_sol, self.lengths, self.joints)
        before = abd_metrics(self.q, self.lengths, self.joints)
        # The rigidity penalty is soft, but the solve must not make it worse and must stay sane.
        self.assertLess(metrics["ortho_err_max"], max(before["ortho_err_max"], 1e-6))
        self.assertLess(metrics["ortho_err_max"], 0.05)
        self.assertLess(metrics["joint_drift_max_mm"], max(before["joint_drift_max_mm"], 1e-6))
        self.assertLess(metrics["joint_drift_max_mm"], 10.0)
        self.assertGreater(metrics["det_min"], 0.5)

    def test_newton_matches_dense_autograd_newton(self):
        """Cross-check the matrix-free PCG solver against a dense autograd Newton solve."""
        q_sol, info = solve_abd_newton(self.system, self.q, self.inertial, tol_grms=1e-10)

        def energy(qq):
            return self.system.energy_grad_hess(qq, self.inertial).energy

        q = self.q.clone()
        n = q.numel()
        eye = torch.eye(n, dtype=DTYPE)
        for _ in range(40):
            h = torch.autograd.functional.hessian(energy, q).reshape(n, n)
            g = self.system.energy_grad_hess(q, self.inertial).grad.reshape(-1)
            if float(g.norm()) < 1e-10:
                break
            d = torch.linalg.solve(h + 1e-9 * eye, -g).reshape(q.shape)
            step = 1.0
            e_cur = float(energy(q))
            for _ in range(40):
                cand = q + step * d
                if float(energy(cand)) <= e_cur + 1e-4 * step * float((g * d.reshape(-1)).sum()):
                    q = cand
                    break
                step *= 0.5
        e_dense = float(energy(q))
        self.assertLess(abs(e_dense - info["e_star"]) / max(abs(e_dense), 1e-12), 1e-8)
        self.assertLess(float((q - q_sol).norm()), 1e-6)

    def test_newton_solver_respects_pins(self):
        pinned = torch.zeros(8, dtype=torch.bool)
        pinned[0:4] = True  # body 0 fully pinned
        system = ABDSystem(
            self.lengths,
            self.masses,
            self.extents,
            kappa=1.0e5,
            dt=1.0 / 60.0,
            gravity=9.81,
            joints=self.joints,
            ground_y=0.0,
            ground_k=2.0e4,
            pinned=pinned,
        )
        targets = self.q_rest.clone()
        q_sol, info = solve_abd_newton(
            system, self.q, self.inertial, pin_targets=targets, tol_grms=1e-10
        )
        self.assertLess(float((q_sol[:4] - targets[:4]).abs().max()), 1e-12)
        self.assertLess(info["g_star_rms"], 1e-8)

    def test_system_dtype_and_float32_roundtrip(self):
        sys32 = self.system.to(torch.float32)
        q32 = self.q.float()
        terms = sys32.energy_grad_hess(q32, self.inertial.float())
        self.assertEqual(terms.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(terms.energy))
        self.assertLess(
            abs(float(terms.energy) - float(self.system.energy_grad_hess(self.q, self.inertial).energy))
            / abs(float(terms.energy)),
            1e-4,
        )


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
class TestCuda(unittest.TestCase):
    def test_system_matches_cpu(self):
        torch.manual_seed(77)
        lengths = torch.tensor([0.5, 0.4], dtype=DTYPE)
        masses = torch.tensor([2.0, 1.0], dtype=DTYPE)
        extents = torch.tensor([[0.4, 0.2, 0.3], [0.3, 0.3, 0.3]], dtype=DTYPE)
        joints = (
            BallJoint(
                torch.tensor([0], dtype=torch.long),
                torch.tensor([[0.2, 0.0, 0.0]], dtype=DTYPE),
                1.0e5,
                body_b=torch.tensor([1], dtype=torch.long),
                local_b=torch.tensor([[-0.2, 0.0, 0.0]], dtype=DTYPE),
            ),
        )
        cpu = ABDSystem(
            lengths, masses, extents, kappa=1.0e5, gravity=9.81, joints=joints, ground_k=2.0e4
        )
        gpu = ABDSystem(
            lengths.cuda(),
            masses.cuda(),
            extents.cuda(),
            kappa=1.0e5,
            gravity=9.81,
            joints=tuple(j.to(DTYPE, torch.device("cuda")) for j in joints),
            ground_k=2.0e4,
            device=torch.device("cuda"),
        )
        centers = torch.tensor([[0.0, 0.12, 0.0], [0.7, 0.14, 0.0]], dtype=DTYPE)
        q = cpu.rest_positions(centers) + 0.02 * torch.randn(8, 3, dtype=DTYPE)
        inert = cpu.rest_positions(centers)

        e_cpu, g_cpu, h_cpu, _ = cpu.energy_grad_hess(q, inert)
        e_gpu, g_gpu, h_gpu, _ = gpu.energy_grad_hess(q.cuda(), inert.cuda())
        self.assertLess(abs(float(e_gpu) - float(e_cpu)) / max(abs(float(e_cpu)), 1e-12), 1e-10)
        self.assertLess(_rel(g_gpu.cpu(), g_cpu), 1e-10)
        self.assertLess(_rel(h_gpu.cpu(), h_cpu), 1e-10)

        v = torch.randn_like(q)
        self.assertLess(_rel(gpu.hvp(q.cuda(), v.cuda()).cpu(), cpu.hvp(q, v)), 1e-10)


class TestEdgeCases(unittest.TestCase):
    def test_empty_joint_batch(self):
        lengths = torch.tensor([0.5], dtype=DTYPE)
        q = torch.randn(4, 3, dtype=DTYPE)
        joint = BallJoint(
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, 3, dtype=DTYPE),
            torch.zeros(0, dtype=DTYPE),
            body_b=torch.zeros(0, dtype=torch.long),
            local_b=torch.zeros(0, 3, dtype=DTYPE),
        )
        terms = joint.energy_grad_hess(q, lengths, 1)
        self.assertEqual(float(terms.energy), 0.0)
        self.assertLess(float(terms.grad.abs().max()), 1e-16)
        self.assertEqual(tuple(abd_graph_edges(1, (joint,)).shape), (2, 6))

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            body_nodes_check = affine_matrices(torch.randn(6, 3, dtype=DTYPE), torch.ones(2, dtype=DTYPE))
            self.assertIsNone(body_nodes_check)
        with self.assertRaises(ValueError):
            BallJoint(
                torch.tensor([0], dtype=torch.long),
                torch.zeros(1, 3, dtype=DTYPE),
                1.0,
            )

    def test_single_body_system(self):
        lengths = torch.tensor([0.5], dtype=DTYPE)
        system = ABDSystem(
            lengths,
            torch.tensor([1.0], dtype=DTYPE),
            torch.tensor([[0.2, 0.2, 0.2]], dtype=DTYPE),
            kappa=1.0e4,
            gravity=9.81,
            ground_k=1.0e4,
        )
        q = system.rest_positions(torch.tensor([[0.0, 0.1, 0.0]], dtype=DTYPE))
        q = q + 0.01 * torch.randn_like(q)
        inert = system.rest_positions(torch.tensor([[0.0, 0.15, 0.0]], dtype=DTYPE))
        terms = system.energy_grad_hess(q, inert)
        self.assertTrue(torch.isfinite(terms.energy))
        self.assertGreater(_min_eig(spd_project_sym3x3(terms.hess6, 1e-6)), 0.0)
        q_sol, info = solve_abd_newton(system, q, inert, tol_grms=1e-10)
        self.assertLess(info["g_star_rms"], 1e-8)
        self.assertTrue(math.isfinite(info["e_star"]))

    def test_multi_joint_energy_matches_grad_fd(self):
        """Regression: multi-joint BallJoint & RevoluteJoint energy must not outer-product broadcast k * ||r||^2."""
        torch.manual_seed(77)
        lengths = torch.tensor([0.5, 0.4, 0.3], dtype=DTYPE)
        q = torch.randn(12, 3, dtype=DTYPE) * 0.1
        body_a = torch.tensor([0, 1, 2], dtype=torch.long)
        body_b = torch.tensor([1, 2, 0], dtype=torch.long)
        local_a = torch.randn(3, 3, dtype=DTYPE) * 0.1
        local_b = torch.randn(3, 3, dtype=DTYPE) * 0.1
        stiff = torch.tensor([10.0, 200.0, 5000.0], dtype=DTYPE)

        ball = BallJoint(body_a, local_a, stiff, body_b=body_b, local_b=local_b)
        b_terms = ball.energy_grad_hess(q, lengths, 3)
        self.assertLess(_rel(b_terms.grad, _fd_grad(lambda qq: ball.energy_grad_hess(qq, lengths, 3).energy, q)), 1e-6)

        rev = RevoluteJoint(
            body_a, local_a, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE),
            stiff, stiffness_axis=torch.tensor([50.0, 300.0, 1000.0], dtype=DTYPE),
            body_b=body_b, local_b=local_b,
            axis_b=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=DTYPE),
        )
        r_terms = rev.energy_grad_hess(q, lengths, 3)
        self.assertLess(_rel(r_terms.grad, _fd_grad(lambda qq: rev.energy_grad_hess(qq, lengths, 3).energy, q)), 1e-6)

    def test_revolute_joint_translation_invariance(self):
        """Regression: rest-orientation body translated away from origin must have zero axis alignment error."""
        lengths = torch.tensor([0.2], dtype=DTYPE)
        centers = torch.tensor([[1.5, -2.0, 3.0]], dtype=DTYPE)
        q = _rigid_state(lengths, centers, torch.eye(3, dtype=DTYPE))
        rev = RevoluteJoint(
            torch.tensor([0], dtype=torch.long),
            torch.zeros(1, 3, dtype=DTYPE),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
            100.0,
            stiffness_axis=500.0,
            world_b=centers,
            world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        )
        terms = rev.energy_grad_hess(q, lengths, 1)
        self.assertLess(float(terms.energy), 1e-24)
        self.assertLess(float(terms.grad.abs().max()), 1e-12)

    def test_solve_sym3x3_blocks_stiff_float32(self):
        """Regression: solve_sym3x3_blocks must scale-normalize and never overflow float32 for H ~ 1e16."""
        h6 = torch.tensor([[1e16, 2e16, 4e16, 1e15, -1e15, 2e15]], dtype=torch.float32)
        rhs = torch.tensor([[1e16, 2e16, 3e16]], dtype=torch.float32)
        x = solve_sym3x3_blocks(h6, rhs, reg_rel=0.0)
        self.assertTrue(bool(torch.isfinite(x).all()))
        res = sym3x3_matvec(h6, x)
        self.assertLess(float((res - rhs).norm() / rhs.norm()), 1e-5)


if __name__ == "__main__":
    unittest.main()
