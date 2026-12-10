"""GPU unit tests for heterogeneous Stable Neo-Hookean energy, exact 3x3 block-diagonal Hessian, and Newton-PCG."""
import unittest

import torch
import warp as wp

from examples.scenes import _cuboid_tets
from nedo.energy.tet_hessian import HeterogeneousTetSystem, solve_newton_pcg, solve_sym3x3, tet_deformation_det


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestTetHessian(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        wp.init()

    def test_gradient_and_3x3_block_hessian_fd(self):
        rest_np, tets_np = _cuboid_tets(3, 2, 2, 0.08)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        m = len(tets)

        torch.manual_seed(42)
        # Spatially varying Young's modulus (1000:1) and high Poisson ratio up to 0.495!
        young = torch.where(torch.arange(m, device=self.device) % 2 == 0, 1e5, 1e7).float()
        nu = torch.linspace(0.35, 0.495, m, device=self.device)
        mu = young / (2.0 * (1.0 + nu))
        lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
        density = torch.linspace(500.0, 2000.0, m, device=self.device)

        sys = HeterogeneousTetSystem(
            rest, tets, tet_mu=mu, tet_lam=lam, tet_density=density,
            dt=1.0 / 60.0, gravity=9.81, has_ground=True, ground_y=-0.001, ground_radius=0.005, ground_k=5000.0,
        )
        # Deformed state (including ground penetration & shear)
        x = rest + 0.006 * torch.randn_like(rest)
        x[:, 1] -= 0.002
        inertial = rest.clone()
        current = rest.clone()

        e, g, h6 = sys.eval_all(x, inertial, current, need_energy=True, need_grad=True, need_hess=True)
        self.assertTrue(torch.isfinite(e) and torch.isfinite(g).all() and torch.isfinite(h6).all())

        # 1. Directional FD check for gradient
        v = torch.randn_like(x)
        v = v / v.norm()
        eps = 1e-5
        ep, _, _ = sys.eval_all(x + eps * v, inertial, current, need_energy=True, need_grad=False, need_hess=False)
        em, _, _ = sys.eval_all(x - eps * v, inertial, current, need_energy=True, need_grad=False, need_hess=False)
        fd_dir = float((ep - em) / (2.0 * eps))
        an_dir = float((g * v).sum())
        self.assertLess(abs(fd_dir - an_dir) / max(abs(an_dir), 1e-6), 5e-3)

        # 2. Exact 3x3 vertex block-diagonal Hessian FD check on 5 random vertices
        for vid in [0, 3, 7, 12, len(rest) - 1]:
            h_block = torch.tensor([
                [h6[vid, 0], h6[vid, 3], h6[vid, 4]],
                [h6[vid, 3], h6[vid, 1], h6[vid, 5]],
                [h6[vid, 4], h6[vid, 5], h6[vid, 2]],
            ], device=self.device)
            # Check strictly SPD
            eigvals = torch.linalg.eigvalsh(h_block)
            self.assertGreater(float(eigvals.min()), 0.0)

            h_fd = torch.zeros((3, 3), device=self.device)
            eps_h = 2e-5
            for axis in range(3):
                xp = x.clone()
                xm = x.clone()
                xp[vid, axis] += eps_h
                xm[vid, axis] -= eps_h
                _, gp, _ = sys.eval_all(xp, inertial, current, need_energy=False, need_grad=True, need_hess=False)
                _, gm, _ = sys.eval_all(xm, inertial, current, need_energy=False, need_grad=True, need_hess=False)
                h_fd[:, axis] = (gp[vid] - gm[vid]) / (2.0 * eps_h)
            rel_h = float((h_block - h_fd).norm() / h_fd.norm().clamp_min(1e-6))
            self.assertLess(rel_h, 5e-3, f"Vertex {vid} 3x3 Hessian mismatch: rel={rel_h}")

        # 3. Verify solve_sym3x3 matches torch.linalg.solve
        rhs = torch.randn_like(x)
        sol = solve_sym3x3(h6, rhs)
        for vid in [0, 5, 10]:
            h_mat = torch.tensor([
                [h6[vid, 0], h6[vid, 3], h6[vid, 4]],
                [h6[vid, 3], h6[vid, 1], h6[vid, 5]],
                [h6[vid, 4], h6[vid, 5], h6[vid, 2]],
            ], device=self.device)
            ref = torch.linalg.solve(h_mat, rhs[vid])
            self.assertLess(float((sol[vid] - ref).norm() / ref.norm().clamp_min(1e-8)), 1e-4)

    def test_newton_pcg_solves_high_nu_cantilever(self):
        rest_np, tets_np = _cuboid_tets(8, 2, 2, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        pinned = rest[:, 0] < 1e-6
        m = len(tets)
        young = 1e5
        nu = 0.495
        mu = torch.full((m,), young / (2.0 * (1.0 + nu)), device=self.device)
        lam = torch.full((m,), young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + young / (2.0 * (1.0 + nu)), device=self.device)
        density = torch.full((m,), 1000.0, device=self.device)

        sys = HeterogeneousTetSystem(rest, tets, tet_mu=mu, tet_lam=lam, tet_density=density, pinned=pinned, dt=1.0 / 60.0)
        x_star, info = solve_newton_pcg(sys, rest, rest, rest, pin_targets=rest[pinned], max_newton=50, tol_grms=1e-4)
        self.assertLess(info["g_star_rms"], 1e-3)
        self.assertLess(info["e_star"], info["e0"])
        j = tet_deformation_det(x_star, tets, sys.dm_inv)
        self.assertGreater(float(j.min()), 0.5)

    def test_ground_friction_zero_eps_and_newton_pcg_consistency(self):
        """Regression: friction_eps=0 at zero slip must not NaN, and solve_newton_pcg must match eval_all with friction."""
        rest_np, tets_np = _cuboid_tets(3, 2, 2, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        m = len(tets)
        mu = torch.full((m,), 2e4, device=self.device)
        lam = torch.full((m,), 1e5, device=self.device)
        density = torch.full((m,), 1000.0, device=self.device)

        x = rest.clone()
        x[:, 1] -= 0.005  # penetrate ground_y = 0
        sys_zero_eps = HeterogeneousTetSystem(
            rest, tets, tet_mu=mu, tet_lam=lam, tet_density=density,
            dt=1.0 / 60.0, has_ground=True, ground_y=0.0, ground_radius=0.002, ground_k=1e5,
            friction=0.6, friction_eps=0.0,
        )
        e, g, h6 = sys_zero_eps.eval_all(x, x, x, need_energy=True, need_grad=True, need_hess=True)
        self.assertTrue(torch.isfinite(e) and torch.isfinite(g).all() and torch.isfinite(h6).all())

        sys_fric = HeterogeneousTetSystem(
            rest, tets, tet_mu=mu, tet_lam=lam, tet_density=density,
            dt=1.0 / 60.0, has_ground=True, ground_y=0.0, ground_radius=0.002, ground_k=1e5,
            friction=0.5, friction_eps=0.01,
        )
        inert = x.clone()
        inert[:, 0] += 0.01
        x_star, info = solve_newton_pcg(sys_fric, x, inert, x, max_newton=50, tol_grms=1e-4)
        e_eval, g_eval, _ = sys_fric.eval_all(x_star, inert, x, need_energy=True, need_grad=True, need_hess=False)
        self.assertLess(abs(float(e_eval) - info["e_star"]) / max(abs(info["e_star"]), 1e-6), 1e-4)
        self.assertLess(float(g_eval.square().mean().sqrt()), 1e-2)


if __name__ == "__main__":
    unittest.main()
