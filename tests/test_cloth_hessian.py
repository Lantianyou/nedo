"""GPU unit tests for the cloth 3x3 vertex block-diagonal Hessian (inertia + stretching + bending + contact)."""
import time
import types
import unittest

import torch
import warp as wp

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy.contact import cloth_contact_potential_mode, contact_potential_mode
from nedo.energy.cloth_hessian import (
    PackedClothTopology,
    _contact_stiffness_mode,
    cloth_block_hessian6,
    cloth_block_hessian6_packed,
    matrix_to_sym6,
    min_eigenvalue,
    sym6_to_matrix,
)
from nedo.energy.physical import Energy
from nedo.energy.tet_hessian import solve_sym3x3
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import BodyContact, ContactPairs, ContactSnapshot, State


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def grid_mesh(n, h, device):
    xs = torch.arange(n, device=device) * h
    x, y = torch.meshgrid(xs, xs, indexing="ij")
    rest = torch.stack((x, y, torch.zeros_like(x)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n * n, device=device).reshape(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat((torch.stack((a, c, d), 1), torch.stack((a, d, b), 1)), 0)
    return rest, faces


def two_sheet_mesh(n_side, gap, device):
    """Two stacked square sheets separated by ``gap`` along z (active self-contact)."""
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 0.2, n_side, device=device),
        torch.linspace(0.0, 0.2, n_side, device=device),
        indexing="ij",
    )
    sheet0 = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
    sheet1 = torch.stack((xs + 0.001, ys + 0.001, torch.full_like(xs, gap)), dim=-1).reshape(-1, 3)
    rest = torch.cat((sheet0, sheet1), dim=0)
    nv = n_side * n_side
    idx = torch.arange(nv, device=device).reshape(n_side, n_side)
    v00, v01 = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    v10, v11 = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces0 = torch.cat((torch.stack((v00, v10, v11), dim=1), torch.stack((v00, v11, v01), dim=1)), dim=0)
    return rest, torch.cat((faces0, faces0 + nv), dim=0)


def finite_difference_blocks(energy, x, eps=1e-4, **kwargs):
    """Central-difference diagonal Hessian blocks ``(V, 3, 3)`` of ``energy.gradient`` w.r.t. ``x``."""
    count = len(x)
    blocks = torch.zeros((count, 3, 3), device=x.device)
    base = kwargs.pop("inertial", x)
    kwargs.setdefault("cloth_pairs", None)
    for vertex in range(count):
        for axis in range(3):
            plus, minus = x.clone(), x.clone()
            plus[vertex, axis] += eps
            minus[vertex, axis] -= eps
            grad_plus = energy.gradient(plus, base, base, **kwargs)
            grad_minus = energy.gradient(minus, base, base, **kwargs)
            blocks[vertex, :, axis] = (grad_plus[vertex] - grad_minus[vertex]) / (2.0 * eps)
    return blocks.double()


def relative(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def assert_close_scaled(test, actual, expected, rel=1e-5):
    """``|actual - expected| <= rel * max|expected|`` (fp32 atomic adds are not bit-reproducible)."""
    scale = float(expected.abs().max()) if expected.numel() else 0.0
    test.assertLessEqual(float((actual - expected).abs().max()) if actual.numel() else 0.0, rel * scale + 1e-12)


def make_model(rest, faces, material, physics):
    return ModelBuilder(rest, faces).build(material, physics)


def planes_from_gaps(x, normals, gaps):
    """Collision planes with the given outward normals and signed gaps ``dot(x - point, normal)`` per vertex."""
    points = x - normals * gaps[:, None]
    count = len(x)
    return BodyContact.single(
        points, torch.zeros_like(points), torch.zeros(count, dtype=torch.int64, device=x.device),
        torch.full((count, 3), 1.0 / 3.0, device=x.device), normals, gaps.abs(),
    )


@wp.kernel(enable_backward=False)
def _contact_load_fd_kernel(
    dists: wp.array[float], radius: float, stiffness: float, mode: int, barrier_eps: float, eps: float,
    loads_plus: wp.array[float], loads_minus: wp.array[float], stiffness_out: wp.array[float],
):
    i = wp.tid()
    _, load = contact_potential_mode(dists[i] + eps, radius, stiffness, mode, barrier_eps)
    loads_plus[i] = load
    _, load = contact_potential_mode(dists[i] - eps, radius, stiffness, mode, barrier_eps)
    loads_minus[i] = load
    stiffness_out[i] = _contact_stiffness_mode(dists[i], radius, stiffness, mode, barrier_eps, False)


@wp.kernel(enable_backward=False)
def _cloth_contact_load_fd_kernel(
    dists: wp.array[float], radius: float, stiffness: float, mode: int, barrier_eps: float, eps: float,
    loads_plus: wp.array[float], loads_minus: wp.array[float], stiffness_out: wp.array[float],
):
    i = wp.tid()
    _, load = cloth_contact_potential_mode(dists[i] + eps, radius, stiffness, mode, barrier_eps)
    loads_plus[i] = load
    _, load = cloth_contact_potential_mode(dists[i] - eps, radius, stiffness, mode, barrier_eps)
    loads_minus[i] = load
    stiffness_out[i] = _contact_stiffness_mode(dists[i], radius, stiffness, mode, barrier_eps, True)


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestClothHessian(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        wp.init()
        cls.dt = 1.0 / 300.0
        cls.radius = 0.002
        cls.stiffness = 1000.0
        # Bending weight comparable to stretching so that both terms are exercised by the FD checks.
        cls.material = Material(density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=0.1, friction=0.0)
        cls.physics = PhysicsConfig(
            dt=cls.dt, body_contact_radius=cls.radius, body_contact_stiffness=cls.stiffness,
            cloth_contact_radius=cls.radius, cloth_contact_stiffness=cls.stiffness, contact_model="cubic",
        )
        cls.solver_config = SolverConfig(dat=False, cuda_graph=False, query_radius=0.02)
        rest, faces = grid_mesh(6, 0.02, cls.device)
        cls.rest, cls.faces = rest, faces
        cls.model = make_model(rest, faces, cls.material, cls.physics)
        cls.energy = Energy(cls.model, cls.solver_config)

    # -- states ---------------------------------------------------------------------------------

    def stretched(self, x):
        return 1.3 * x

    def crumpled(self, x):
        folded = x.clone()
        folded[:, 2] = 0.01 * torch.sin(40.0 * folded[:, 0]) * torch.cos(30.0 * folded[:, 1])
        folded[:, 0] += 0.003 * torch.sin(25.0 * folded[:, 1])
        return folded + 0.001 * torch.randn_like(folded)

    # -- tests ----------------------------------------------------------------------------------

    def test_blocks_are_strictly_spd(self):
        torch.manual_seed(0)
        x = self.rest
        states = {
            "rest": x,
            "stretched": self.stretched(x),
            "crumpled": self.crumpled(x),
        }
        # Contacting cloth: the sheet presses 0.8 mm into a floor plane with two slanted side planes.
        contacting = x.clone()
        contacting[:, 2] = 0.0
        normals = torch.zeros_like(contacting)
        normals[:, 2] = 1.0
        normals[::5] = torch.tensor([0.3, 0.0, 0.954], device=self.device)
        gaps = torch.where(contacting[:, 0] < 0.03, -0.0008, 0.004)
        contact = planes_from_gaps(contacting, normals, gaps)
        states["contacting"] = contacting
        for name, state in states.items():
            kwargs = {"body_contact": contact} if name == "contacting" else {}
            for geometric in (False, True):
                hess6, inertia = cloth_block_hessian6(self.model, state, geometric=geometric, **kwargs)
                self.assertTrue(torch.isfinite(hess6).all(), name)
                smallest = min_eigenvalue(hess6)
                self.assertGreater(float(smallest.min()), 0.0, f"{name} geometric={geometric}")
                self.assertTrue(torch.allclose(inertia, self.model.vertex_mass / self.dt**2, rtol=1e-5, atol=1e-6))
                # Symmetry / packing round trip.
                matrix = sym6_to_matrix(hess6)
                torch.testing.assert_close(matrix_to_sym6(matrix), hess6, rtol=0, atol=0)

    def test_rest_state_matches_finite_differences(self):
        x = self.rest.clone()
        fd = finite_difference_blocks(self.energy, x, inertial=x.clone())

        # 1. The exact block (GN + geometric term) matches the FD of Energy.gradient at rest.
        exact6, _ = cloth_block_hessian6(self.model, x, geometric=True, spd_floor=0.0)
        exact = sym6_to_matrix(exact6).double()
        self.assertLess(relative(exact, fd), 1e-3)

        gn6, _ = cloth_block_hessian6(self.model, x)
        gn = sym6_to_matrix(gn6).double()
        # 2. GN is an upper bound of the true block at rest (Loewner), modulo FD noise.
        self.assertGreater(float(torch.linalg.eigvalsh(gn - fd).min()), -1e-4 * float(gn.abs().max()))

        # 3. ... and the excess is exactly sum_T area * mu * ||w_a||^2 * n_hat n_hat^T (out-of-plane normal only):
        #    GN is exact in-plane at rest and only adds normal stiffness.
        mu = self.material.tri_ke
        dm = self.model.dm_inverse.double()
        area = self.model.face_area.double()
        w1, w2 = dm[:, 0, :], dm[:, 1, :]
        w0 = -(w1 + w2)
        corners = self.model.faces.unbind(1)
        pos = x.double()
        i, j, k = corners
        a, b = pos[j] - pos[i], pos[k] - pos[i]
        f0 = a * dm[:, 0, 0][:, None] + b * dm[:, 1, 0][:, None]
        f1 = a * dm[:, 0, 1][:, None] + b * dm[:, 1, 1][:, None]
        normal = torch.nn.functional.normalize(torch.cross(f0, f1, dim=-1), dim=-1)
        predicted = torch.zeros_like(gn)
        for vid, w in zip(corners, (w0, w1, w2)):
            block = (area * mu * (w * w).sum(-1))[:, None, None] * normal[:, :, None] * normal[:, None, :]
            predicted.index_add_(0, vid, block)
        self.assertLess(relative(gn - exact, predicted), 1e-4)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(predicted).min()), 0.0)
        self.assertTrue(bool((predicted[:, 2, 2] > 0.0).all()))
        self.assertTrue(torch.allclose(predicted[:, :2, :2], torch.zeros_like(predicted[:, :2, :2]), atol=1e-9))

    def test_deformed_stretching_block_is_exact_and_gn_is_spd(self):
        torch.manual_seed(1)
        material = Material(density=self.material.density, tri_ke=self.material.tri_ke, tri_ka=self.material.tri_ka,
                            edge_ke=0.0, friction=0.0)
        model = make_model(self.rest, self.faces, material, self.physics)
        energy = Energy(model, self.solver_config)
        x = self.stretched(self.rest) + 0.002 * torch.randn_like(self.rest)
        fd = finite_difference_blocks(energy, x, inertial=x.clone())
        exact6, _ = cloth_block_hessian6(model, x, geometric=True, spd_floor=0.0)
        exact = sym6_to_matrix(exact6).double()
        self.assertLess(relative(exact, fd), 1e-3)
        gn6, _ = cloth_block_hessian6(model, x)
        self.assertGreater(float(min_eigenvalue(gn6).min()), 0.0)

        # A randomly strained sheet (local compression / shear) has a genuinely indefinite exact block; the
        # floor restores strict SPD while the GN block is SPD by construction.
        torch.manual_seed(11)
        crumpled = self.rest + 0.004 * torch.randn_like(self.rest)
        raw6, _ = cloth_block_hessian6(model, crumpled, geometric=True, spd_floor=0.0)
        raw = sym6_to_matrix(raw6).double()
        self.assertLess(float(torch.linalg.eigvalsh(raw).min()), 0.0)
        self.assertLess(relative(raw, finite_difference_blocks(energy, crumpled, inertial=crumpled.clone())), 1e-3)
        floored6, _ = cloth_block_hessian6(model, crumpled, geometric=True, spd_floor=1e-5)
        evals = torch.linalg.eigvalsh(sym6_to_matrix(floored6))
        self.assertGreater(float(evals[:, 0].min()), 0.0)
        self.assertTrue(bool((evals[:, 0] >= 0.5e-5 * evals[:, 2]).all()))
        gn6c, _ = cloth_block_hessian6(model, crumpled)
        self.assertGreater(float(min_eigenvalue(gn6c).min()), 0.0)

    def test_bending_block_at_rest(self):
        material = Material(density=self.material.density, tri_ke=0.0, tri_ka=0.0, edge_ke=self.material.edge_ke)
        model = make_model(self.rest, self.faces, material, self.physics)
        energy = Energy(model, self.solver_config)
        fd = finite_difference_blocks(energy, self.rest, inertial=self.rest.clone())
        hess6, inertia = cloth_block_hessian6(model, self.rest)
        # Gauss-Newton is exact for bending at theta = 0 (inertia is contained in both sides).
        self.assertLess(relative(sym6_to_matrix(hess6).double(), fd), 1e-3)
        bending = sym6_to_matrix(hess6).double() - inertia.double()[:, None, None] * torch.eye(3, device=self.device)
        # Flat sheet: the bending block is rank one along the normal for every vertex.
        evals = torch.linalg.eigvalsh(bending)
        self.assertTrue(torch.allclose(evals[:, :2], torch.zeros_like(evals[:, :2]), atol=1e-3 * float(evals.max())))
        self.assertTrue(bool((evals[:, 2] > 0).all()))

    def test_contact_stiffness_matches_load_finite_differences(self):
        radius, stiffness, barrier_eps = self.radius, self.stiffness, 1e-3
        d_min = barrier_eps * radius
        distances = torch.tensor([1.5 * radius, 0.95 * radius, 0.6 * radius, 0.2 * radius, 0.05 * radius,
                                  2.0 * d_min, 0.5 * d_min, 0.0, -0.3 * radius], device=self.device)
        eps = 1e-4 * radius
        for mode_name, mode, cloth in (("cubic", 0, False), ("cubic", 0, True), ("ipc", 1, False),
                                       ("ipc", 1, True), ("ipc_cloth", 2, True)):
            loads_plus, loads_minus, stiffness_out = (torch.empty_like(distances) for _ in range(3))
            kernel = _cloth_contact_load_fd_kernel if cloth else _contact_load_fd_kernel
            wp.launch(kernel, len(distances), inputs=[
                distances, radius, stiffness, mode, barrier_eps, eps, loads_plus, loads_minus, stiffness_out])
            torch.cuda.synchronize()
            fd = -(loads_plus - loads_minus) / (2.0 * eps)
            active = stiffness_out > 0.0
            self.assertTrue(torch.allclose(active, fd > 0.0), mode_name)
            rel = ((stiffness_out - fd).abs() / fd.abs().clamp_min(1e-12))[active]
            self.assertLess(float(rel.max()), 1e-2, f"{mode_name} cloth={cloth}")
            self.assertEqual(float(stiffness_out[0]), 0.0)
            # cubic: k_eff = 2 k pen / r exactly (active distances only).
            if mode == 0:
                expected = 2.0 * stiffness * (radius - distances[1:4]) / radius
                torch.testing.assert_close(stiffness_out[1:4], expected, rtol=1e-5, atol=1e-3)

    def test_body_contact_block_matches_finite_differences(self):
        torch.manual_seed(2)
        for contact_model in ("cubic", "ipc"):
            physics = PhysicsConfig(
                dt=self.dt, body_contact_radius=self.radius, body_contact_stiffness=self.stiffness,
                cloth_contact_radius=self.radius, cloth_contact_stiffness=self.stiffness, contact_model=contact_model,
            )
            model = make_model(self.rest, self.faces, self.material, physics)
            energy = Energy(model, self.solver_config)
            x = self.crumpled(self.rest)
            normals = torch.zeros_like(x)
            normals[:, 2] = 1.0
            normals[1::3] = torch.nn.functional.normalize(torch.tensor([0.4, -0.2, 1.0], device=self.device), dim=0)
            gaps = torch.where(torch.arange(len(x), device=self.device) % 3 == 0, -0.0006, 0.003)
            contact = planes_from_gaps(x, normals, gaps)
            fd_with = finite_difference_blocks(energy, x, inertial=x.clone(), body_contact=contact,
                                               body_stiffness=self.stiffness)
            fd_without = finite_difference_blocks(energy, x, inertial=x.clone())
            fd_contact = fd_with - fd_without

            with6, inertia = cloth_block_hessian6(model, x, body_contact=contact, contact_model=contact_model)
            without6, _ = cloth_block_hessian6(model, x)
            block = sym6_to_matrix(with6).double() - sym6_to_matrix(without6).double()
            self.assertLess(relative(block, fd_contact), 2e-3, contact_model)
            self.assertTrue(torch.allclose(inertia, model.vertex_mass / self.dt**2, rtol=1e-5, atol=1e-6))
            self.assertGreater(float(min_eigenvalue(with6).min()), 0.0)
            # Exact rank-one structure k_eff n n^T along the (fixed) unit plane normals.
            outer = normals.double()[:, :, None] * normals.double()[:, None, :]
            trace = torch.diagonal(block, dim1=1, dim2=2).sum(-1)
            self.assertLess(relative(block, trace[:, None, None] * outer), 1e-3)

            # Multi-shape planes (S = 2) with mixed activity, via the raw BodyContact layout.
            points = torch.stack((x - normals * gaps[:, None], x + torch.tensor([0.0, 0.0, 0.0015], device=self.device)), 1)
            normals2 = torch.stack((normals, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(normals)), 1)
            displacement = torch.zeros_like(points)
            count = len(x)
            multi = BodyContact(
                points.reshape(-1, 3), displacement.reshape(-1, 3),
                torch.zeros(count * 2, dtype=torch.int64, device=self.device),
                torch.full((count * 2, 3), 1.0 / 3.0, device=self.device), normals2.reshape(-1, 3),
                torch.full((count * 2,), 0.001, device=self.device), points, displacement, normals2,
            )
            multi6, _ = cloth_block_hessian6(model, x, body_contact=multi, contact_model=contact_model)
            fd_multi = finite_difference_blocks(energy, x, inertial=x.clone(), body_contact=multi,
                                                body_stiffness=self.stiffness) - fd_without
            self.assertLess(relative(sym6_to_matrix(multi6).double() - sym6_to_matrix(without6).double(), fd_multi),
                            2e-3, contact_model)

    def test_cloth_pair_contact_block_matches_finite_differences(self):
        # A vertex hovering 1 mm above the centroid of a flat triangle: d = 1 mm < r, n = +z, bary = (1/3, 1/3, 1/3).
        centroid = torch.tensor([1.0 / 30.0, 1.0 / 30.0, 0.001], device=self.device)
        rest = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], centroid.tolist(),
                             (centroid + torch.tensor([0.01, 0.0, 0.02], device=self.device)).tolist(),
                             (centroid + torch.tensor([0.0, 0.01, 0.02], device=self.device)).tolist()], device=self.device)
        faces = torch.tensor([[0, 1, 2], [3, 4, 5]], device=self.device)
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        pairs = ContactPairs(torch.tensor([3], dtype=torch.int32, device=self.device),
                             torch.tensor([0], dtype=torch.int32, device=self.device), empty, empty)
        for contact_model in ("cubic", "ipc", "ipc_cloth"):
            physics = PhysicsConfig(
                dt=self.dt, body_contact_radius=self.radius, body_contact_stiffness=self.stiffness,
                cloth_contact_radius=self.radius, cloth_contact_stiffness=self.stiffness, contact_model=contact_model,
            )
            model = make_model(rest, faces, self.material, physics)
            energy = Energy(model, self.solver_config)
            # The IPC load is a log barrier: use a finer FD step (its third derivative ~ 1e9 at d = 1 mm).
            eps = 1e-4 if contact_model == "cubic" else 2e-5
            fd_with = finite_difference_blocks(energy, rest, eps=eps, inertial=rest.clone(), cloth_pairs=pairs)
            fd_without = finite_difference_blocks(energy, rest, eps=eps, inertial=rest.clone())
            fd_contact = fd_with - fd_without
            with6, _ = cloth_block_hessian6(model, rest, cloth_pairs=pairs, contact_model=contact_model)
            without6, _ = cloth_block_hessian6(model, rest)
            block = sym6_to_matrix(with6).double() - sym6_to_matrix(without6).double()
            # Gauss-Newton with frozen barycentric weights: the exact block additionally carries ~1.5% coupling
            # terms from the moving closest point (dbary/dx, dn/dx), which the block drops by design.
            self.assertLess(relative(block, fd_contact), 1e-2, contact_model)
            torch.testing.assert_close(block[:, 2, 2], fd_contact[:, 2, 2], rtol=2e-3, atol=0.0)
            k_eff = float(block[3, 2, 2])
            self.assertGreater(k_eff, 0.0)
            expected = torch.zeros_like(block)
            for vertex, weight in zip((3, 0, 1, 2), (1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0)):
                expected[vertex, 2, 2] = k_eff * weight * weight
            self.assertLess(relative(block, expected), 1e-4, contact_model)
            if contact_model == "cubic":
                self.assertAlmostEqual(k_eff, 2.0 * self.stiffness * (self.radius - 0.001) / self.radius, delta=0.5)
            self.assertGreater(float(min_eigenvalue(with6).min()), 0.0)

    def test_detected_self_contact_pairs_add_spd_stiffness(self):
        torch.manual_seed(3)
        rest, faces = two_sheet_mesh(5, gap=0.0012, device=self.device)
        model = make_model(rest, faces, self.material, self.physics)
        net = LearnedOptimizer().to(self.device).eval()
        solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device), config=self.solver_config)
        x = rest.clone()
        x[len(rest) // 2:, 2] -= 0.0003
        snapshot = solver.detect(x)
        pairs = snapshot.contacts
        self.assertGreater(len(pairs.vertex_ids) + len(pairs.edge_a), 0)
        with6, _ = cloth_block_hessian6(model, x, cloth_pairs=pairs)
        without6, _ = cloth_block_hessian6(model, x)
        self.assertGreater(float(min_eigenvalue(with6).min()), 0.0)
        self.assertTrue(torch.all((sym6_to_matrix(with6) - sym6_to_matrix(without6)).reshape(len(x), 9).sum(-1) >= -1e-3))
        self.assertGreater(float((min_eigenvalue(with6) - min_eigenvalue(without6)).max()), 0.0)
        # The detectors' pairs only touch the penetrating region (top sheet).
        touched = (with6 - without6).abs().sum(-1) > 1e-3
        self.assertTrue(bool(touched.any()))
        self.assertTrue(torch.allclose(with6[~touched], without6[~touched], rtol=1e-6, atol=0))

    def test_energy_scaling_invariance(self):
        torch.manual_seed(4)
        scale = 100.0
        material = Material(density=self.material.density * scale, tri_ke=self.material.tri_ke * scale,
                            tri_ka=self.material.tri_ka * scale, edge_ke=self.material.edge_ke * scale, friction=0.0)
        physics = PhysicsConfig(
            dt=self.dt, body_contact_radius=self.radius, body_contact_stiffness=self.stiffness * scale,
            cloth_contact_radius=self.radius, cloth_contact_stiffness=self.stiffness * scale, contact_model="cubic",
        )
        scaled = make_model(self.rest, self.faces, material, physics)
        x = self.crumpled(self.rest)
        normals = torch.zeros_like(x)
        normals[:, 2] = 1.0
        gaps = torch.where(torch.arange(len(x), device=self.device) % 2 == 0, -0.0005, 0.003)
        contact = planes_from_gaps(x, normals, gaps)
        # Small auxiliary mesh: one triangle (grid vertices (0,0), (0,h), (h,0)) and a vertex hovering above its centroid.
        centroid = torch.tensor([0.02 / 3.0, 0.02 / 3.0, 0.0012], device=self.device)
        rest2 = torch.cat((self.rest[[0, 1, 6]], centroid[None]), 0)
        faces2 = torch.tensor([[0, 1, 2]], device=self.device)
        model2 = make_model(rest2, faces2, self.material, self.physics)
        model2s = make_model(rest2, faces2, material, physics)
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        pairs = ContactPairs(torch.tensor([3], dtype=torch.int32, device=self.device),
                             torch.tensor([0], dtype=torch.int32, device=self.device), empty, empty)
        x2 = rest2.clone()
        for base, boosted, state, body, cloth in ((self.model, scaled, x, contact, None), (model2, model2s, x2, None, pairs)):
            h6, inertia = cloth_block_hessian6(base, state, body_contact=body, cloth_pairs=cloth)
            h6s, inertia_s = cloth_block_hessian6(boosted, state, body_contact=body, cloth_pairs=cloth)
            torch.testing.assert_close(h6s / scale, h6, rtol=2e-5, atol=0)
            torch.testing.assert_close(inertia_s / scale, inertia, rtol=1e-6, atol=0)
            # The contact part alone scales linearly, and stiffness overrides act exactly like the config values.
            if cloth is not None or body is not None:
                kwargs = {"body_contact": body, "cloth_pairs": cloth}
                contact_base = h6 - cloth_block_hessian6(base, state)[0]
                contact_boosted = h6s - cloth_block_hessian6(boosted, state)[0]
                self.assertGreater(float(contact_base.abs().max()), 0.0)
                # fp32 atomic adds make separate runs agree only at the ~1e-7 relative level.
                assert_close_scaled(self, contact_boosted / scale, contact_base)
                override = cloth_block_hessian6(
                    base, state, **kwargs, body_stiffness=self.stiffness * scale, cloth_stiffness=self.stiffness * scale)[0]
                assert_close_scaled(self, override - h6 + contact_base, contact_boosted)

    def test_packed_matches_per_episode(self):
        torch.manual_seed(5)
        episodes, states = [], []
        specs = ((5, 0.02, True, True), (6, 0.025, False, True), (7, 0.02, True, False))
        for index, (n, h, with_body, with_cloth) in enumerate(specs):
            rest, faces = grid_mesh(n, h, self.device)
            model = make_model(rest, faces, self.material, self.physics)
            net = LearnedOptimizer().to(self.device).eval()
            solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device),
                            config=self.solver_config)
            if index == 1:
                state = self.stretched(rest) + 0.001 * torch.randn_like(rest)
            else:
                state = self.crumpled(rest)
            body = None
            if with_body:
                normals = torch.zeros_like(state)
                normals[:, 2] = 1.0
                normals[::4] = torch.tensor([0.2, 0.1, 0.975], device=self.device)
                gaps = torch.where(torch.arange(len(state), device=self.device) % 3 == 0, -0.0007, 0.004)
                body = planes_from_gaps(state, normals, gaps)
            pairs = solver._empty_pairs
            if with_cloth:
                # Vertex (h, h) hovers 0.9 mm above corner (h, h) of face 0 (vertex-triangle pair, active).
                pairs = ContactPairs(
                    torch.tensor([n + 1], dtype=torch.int32, device=self.device),
                    torch.tensor([0], dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                )
                state[n + 1, 2] += 0.0009
            snapshot = ContactSnapshot(state.clone(), pairs)
            episodes.append(types.SimpleNamespace(
                solver=solver, state=State(state.clone(), torch.zeros_like(state), body_contact=body,
                                           collision_snapshot=snapshot),
                cloth_contact=with_cloth,
            ))
            states.append(state)
        x_packed = torch.cat(states)
        packed6, packed_inertia = cloth_block_hessian6_packed(episodes, x_packed)
        packed6_cached, _ = cloth_block_hessian6_packed(
            episodes, x_packed, topology=PackedClothTopology(episodes))
        torch.testing.assert_close(packed6_cached, packed6, rtol=1e-5, atol=1e-4)
        offset = 0
        for episode, state in zip(episodes, states):
            size = len(state)
            kwargs = {}
            if episode.state.body_contact is not None:
                kwargs["body_contact"] = episode.state.body_contact
            if episode.cloth_contact:
                kwargs["cloth_pairs"] = episode.state.collision_snapshot.contacts
            single6, single_inertia = cloth_block_hessian6(episode.solver.model, state, **kwargs)
            torch.testing.assert_close(packed6[offset:offset + size], single6, rtol=1e-5, atol=1e-4 * float(single6.abs().max()))
            torch.testing.assert_close(packed_inertia[offset:offset + size], single_inertia, rtol=1e-6, atol=0)
            offset += size
        # An episode without cloth contact ignores its (stale) pairs in the packed path as well.
        stale = types.SimpleNamespace(
            solver=episodes[2].solver,
            state=State(states[2].clone(), torch.zeros_like(states[2]), body_contact=episodes[2].state.body_contact,
                        collision_snapshot=ContactSnapshot(states[2].clone(), episodes[1].state.collision_snapshot.contacts)),
            cloth_contact=False,
        )
        group = [episodes[0], stale]
        packed6, _ = cloth_block_hessian6_packed(group, torch.cat([states[0], states[2]]))
        single6, _ = cloth_block_hessian6(episodes[2].solver.model, states[2], body_contact=episodes[2].state.body_contact)
        torch.testing.assert_close(packed6[len(states[0]):], single6, rtol=1e-5, atol=1e-4 * float(single6.abs().max()))

    def test_solve_sym3x3_uses_the_same_packing(self):
        torch.manual_seed(6)
        x = self.stretched(self.rest)
        hess6, _ = cloth_block_hessian6(self.model, x)
        rhs = torch.randn_like(x)
        solution = solve_sym3x3(hess6, rhs)
        reference = torch.linalg.solve(sym6_to_matrix(hess6), rhs)
        self.assertLess(relative(solution, reference), 1e-4)

    def test_benchmark_20k_vertices(self):
        rest, faces = grid_mesh(141, 0.005, self.device)
        model = make_model(rest, faces, self.material, self.physics)
        x = rest + 0.0005 * torch.randn_like(rest)
        normals = torch.zeros_like(x)
        normals[:, 2] = 1.0
        gaps = torch.where(torch.arange(len(x), device=self.device) % 7 == 0, -0.0005, 0.01)
        contact = planes_from_gaps(x, normals, gaps)
        for _ in range(5):
            cloth_block_hessian6(model, x, body_contact=contact)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            cloth_block_hessian6(model, x, body_contact=contact)
        torch.cuda.synchronize()
        milliseconds = (time.perf_counter() - start) / 50 * 1e3
        vertices = len(rest)
        print(f"\ncloth_block_hessian6 on {vertices} vertices / {len(faces)} faces / {len(model.bending_indices)} hinges "
              f"+ body contact: {milliseconds:.3f} ms per call")
        self.assertLess(milliseconds, 2.0)
        hess6, inertia = cloth_block_hessian6(model, x, body_contact=contact)
        self.assertGreater(float(min_eigenvalue(hess6).min()), 0.0)


if __name__ == "__main__":
    unittest.main()
