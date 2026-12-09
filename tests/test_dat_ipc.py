"""GPU unit tests for optional C^2 IPC log-barrier contact potential."""
import math
from pathlib import Path
import unittest

import torch
import warp as wp

from nedo.collision.joint import JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig, load_config
from nedo.energy.contact import contact_potential, cross_contact, ipc_contact_potential
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.joint_body import JointBody
from nedo.solver.solver import Solver
from nedo.state import BodyContact, ContactPairs, Control, State
from nedo.train.config import load_train_config
from nedo.warp_utils import from_torch

_REPO_ROOT = Path(__file__).resolve().parent.parent


@wp.kernel(enable_backward=False)
def _eval_ipc_kernel(
    dists: wp.array[float],
    radius: float,
    stiffness: float,
    barrier_eps: float,
    vals: wp.array[float],
    loads: wp.array[float],
):
    i = wp.tid()
    v, l = ipc_contact_potential(dists[i], radius, stiffness, barrier_eps)
    vals[i] = v
    loads[i] = l


@wp.kernel(enable_backward=False)
def _eval_cubic_kernel(
    dists: wp.array[float],
    radius: float,
    stiffness: float,
    vals: wp.array[float],
    loads: wp.array[float],
):
    i = wp.tid()
    v, l = contact_potential(dists[i], radius, stiffness)
    vals[i] = v
    loads[i] = l


def _two_sheet_mesh(n_side: int, gap: float, device: torch.device):
    """Two stacked square cloth sheets separated by `gap` along z, creating active self-contact."""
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
    faces = torch.cat((faces0, faces0 + nv), dim=0)
    pinned = torch.zeros(2 * nv, dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[nv] = True
    return rest, faces, pinned


def _single_sheet_mesh(n_side: int, z: float, device: torch.device):
    """Single square cloth sheet lying at height `z`."""
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 0.2, n_side, device=device),
        torch.linspace(0.0, 0.2, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, ys, torch.full_like(xs, z)), dim=-1).reshape(-1, 3)
    nv = n_side * n_side
    idx = torch.arange(nv, device=device).reshape(n_side, n_side)
    v00, v01 = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    v10, v11 = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat((torch.stack((v00, v10, v11), dim=1), torch.stack((v00, v11, v01), dim=1)), dim=0)
    pinned = torch.zeros(nv, dtype=torch.bool, device=device)
    pinned[0] = True
    return rest, faces, pinned


def _plane_collider(z: float, device: torch.device, *, extent: float = 0.3):
    """Small two-triangle planar body mesh with +z normal at height `z`."""
    verts = torch.tensor(
        [
            [-0.05, -0.05, z],
            [extent, -0.05, z],
            [extent, extent, z],
            [-0.05, extent, z],
        ],
        dtype=torch.float32,
        device=device,
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    return verts, faces


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestIPCContact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        wp.init()

    def test_ipc_contact_potential_c2_and_fd(self):
        radius = 0.002
        stiffness = 1000.0
        barrier_eps = 1e-3
        d_min = barrier_eps * radius

        pts = torch.tensor(
            [1.5 * radius, 0.999 * radius, 0.5 * radius, 0.05 * radius, d_min * 1.0005, d_min * 0.9995, 0.0, -0.5 * radius],
            device=self.device,
            dtype=torch.float32,
        )
        eps = 1e-6 * radius

        def eval_ipc(d):
            v = torch.empty_like(d)
            l = torch.empty_like(d)
            wp.launch(_eval_ipc_kernel, len(d), inputs=[from_torch(d), radius, stiffness, barrier_eps, from_torch(v), from_torch(l)])
            torch.cuda.synchronize()
            return v, l

        v, l = eval_ipc(pts)
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(l).all())
        self.assertEqual(float(v[0]), 0.0)
        self.assertEqual(float(l[0]), 0.0)

        # Matches cubic at onset (d = 0.999 * radius) to leading order.
        vc = torch.empty(1, device=self.device)
        lc = torch.empty(1, device=self.device)
        wp.launch(_eval_cubic_kernel, 1, inputs=[from_torch(pts[1:2]), radius, stiffness, from_torch(vc), from_torch(lc)])
        torch.cuda.synchronize()
        self.assertLess(abs(float(v[1]) - float(vc[0])) / float(vc[0]), 2e-3)
        self.assertLess(abs(float(l[1]) - float(lc[0])) / float(lc[0]), 2e-3)

        # C^0 and C^1 continuity across d_min.
        self.assertLess(abs(float(v[4]) - float(v[5])) / float(v[4]), 5e-3)
        self.assertLess(abs(float(l[4]) - float(l[5])) / float(l[4]), 5e-3)

        # C^2 second-derivative continuity at d_min: -d(load)/dd matches analytical k0 on both sides.
        pen_m = radius - d_min
        neg_log_m = -math.log(barrier_eps)
        k0_exact = (stiffness / 3.0) * (2.0 * neg_log_m + 4.0 * pen_m / d_min + (pen_m * pen_m) / (d_min * d_min))
        h_min = 1e-3 * d_min
        d2_pts = torch.tensor(
            [d_min + 2.0 * h_min, d_min + h_min, d_min - h_min, d_min - 2.0 * h_min],
            device=self.device,
            dtype=torch.float32,
        )
        _, d2_loads = eval_ipc(d2_pts)
        k_right = float(-(d2_loads[0] - d2_loads[1]) / h_min)
        k_left = float(-(d2_loads[2] - d2_loads[3]) / h_min)
        self.assertLess(abs(k_right - k0_exact) / k0_exact, 2e-2)
        self.assertLess(abs(k_left - k0_exact) / k0_exact, 2e-2)
        self.assertLess(abs(k_right - k_left) / k0_exact, 2e-2)

        # C^2 second-derivative continuity at contact radius: V''(r^-) -> 0 == V''(r^+).
        h_r = 1e-4 * radius
        r_pts = torch.tensor(
            [radius - 2.0 * h_r, radius - h_r, radius + h_r, radius + 2.0 * h_r],
            device=self.device,
            dtype=torch.float32,
        )
        r_vals, r_loads = eval_ipc(r_pts)
        k_r_left = float(-(r_loads[1] - r_loads[0]) / h_r)
        k_r_right = float(-(r_loads[3] - r_loads[2]) / h_r)
        self.assertEqual(float(r_vals[2]), 0.0)
        self.assertEqual(k_r_right, 0.0)
        self.assertLess(abs(k_r_left), 1e-2 * stiffness)

        # Finite-difference check load == -dV/dd on interior and continuation regions.
        check_pts = torch.tensor([0.5 * radius, 0.05 * radius, 0.5 * d_min, -0.2 * radius], device=self.device)
        vp, _ = eval_ipc(check_pts + eps)
        vm, _ = eval_ipc(check_pts - eps)
        _, load_c = eval_ipc(check_pts)
        fd_load = -(vp - vm) / (2.0 * eps)
        rel_err = (fd_load - load_c).abs() / load_c.abs().clamp_min(1e-12)
        self.assertLess(float(rel_err.max()), 5e-3)

    def test_ipc_zero_distance_boundary(self):
        # 1. Scalar IPC barrier remains finite and strictly monotone at and below d = 0.
        radius = 0.002
        stiffness = 1000.0
        barrier_eps = 1e-3
        d_pts = torch.tensor([1e-12, 0.0, -1e-6, -0.5 * radius], device=self.device, dtype=torch.float32)
        vals = torch.empty_like(d_pts)
        loads = torch.empty_like(d_pts)
        wp.launch(
            _eval_ipc_kernel, len(d_pts),
            inputs=[from_torch(d_pts), radius, stiffness, barrier_eps, from_torch(vals), from_torch(loads)],
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(vals).all() and torch.isfinite(loads).all())
        self.assertTrue((vals > 0.0).all() and (loads > 0.0).all())
        self.assertGreater(float(vals[3]), float(vals[1]))
        self.assertGreater(float(loads[3]), float(loads[1]))

        # 2. Coincident cloth sheets (gap == 0.0) and zero/negative-gap body contact stay finite.
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.0, device=self.device)
        net = LearnedOptimizer().to(self.device).eval()
        empty_body = torch.empty((0, 3), dtype=torch.int32, device=self.device)
        body_results = {}
        for contact_model in ("cubic", "ipc_cloth", "ipc"):
            physics = PhysicsConfig(
                dt=1.0 / 60.0,
                contact_model=contact_model,
                barrier_eps=barrier_eps,
                cloth_contact_radius=radius,
                cloth_contact_stiffness=stiffness,
                body_contact_radius=radius,
                body_contact_stiffness=stiffness,
            )
            model = ModelBuilder(rest, faces, pinned=pinned).build(Material(friction=0.0), physics)
            solver = Solver(model, net, empty_body, config=SolverConfig(dat=False, cuda_graph=False, query_radius=0.02))
            snap = solver.detect(rest)
            self.assertGreater(len(snap.contacts.vertex_ids) + len(snap.contacts.edge_a), 0)

            # Cloth-only zero-distance contact: finite energy, finite gradient (degenerate zero normal produces 0 force).
            e_cloth, terms_cloth = solver.energy.evaluate(rest, rest, rest, None, cloth_pairs=snap.contacts)
            g_cloth = solver.energy.gradient(rest, rest, rest, None, cloth_pairs=snap.contacts)
            self.assertTrue(torch.isfinite(e_cloth).all() and torch.isfinite(g_cloth).all())
            self.assertGreater(float(terms_cloth["cloth_contact"]), 0.0)

            # Body contact with zero gap (first half) and negative gap (second half) uses surface normals -> finite + repulsive.
            n = len(rest)
            pts = rest.clone()
            pts[n // 2:, 2] = 0.0005  # negative gap = -0.0005
            normals = torch.zeros_like(rest)
            normals[:, 2] = 1.0
            gaps = torch.zeros(n, device=self.device)
            gaps[n // 2:] = -0.0005
            body = BodyContact.single(
                pts, torch.zeros_like(rest), torch.zeros(n, dtype=torch.int64, device=self.device),
                torch.full((n, 3), 1.0 / 3.0, device=self.device), normals, gaps,
            )
            e_body, terms_body = solver.energy.evaluate(rest, rest, rest, body, cloth_pairs=None, cloth_stiffness=0.0)
            g_body = solver.energy.gradient(rest, rest, rest, body, cloth_pairs=None, cloth_stiffness=0.0)
            self.assertTrue(torch.isfinite(e_body).all() and torch.isfinite(g_body).all())
            self.assertGreater(float(terms_body["body_contact"]), 0.0)
            # Energy gradient points in -normal (-z) so -grad pushes cloth outward in +z.
            self.assertLess(float(g_body[:, 2].max()), 0.0)
            body_results[contact_model] = (float(terms_body["body_contact"]), g_body)

        self.assertAlmostEqual(body_results["ipc_cloth"][0], body_results["cubic"][0], places=5)
        self.assertTrue(torch.allclose(body_results["ipc_cloth"][1], body_results["cubic"][1], atol=1e-6))
        self.assertGreater(body_results["ipc"][0], body_results["cubic"][0])

        # 3. Zero-distance JointBody cross_contact hits <= 1e-9 guard cleanly without NaN/Inf.
        cloth_rest, cloth_faces, cloth_pinned = _single_sheet_mesh(3, z=0.0, device=self.device)
        body_verts, body_faces = _plane_collider(z=0.0, device=self.device, extent=0.22)
        face0_centroid = cloth_rest[cloth_faces[0]].mean(dim=0, keepdim=True)
        body_verts = torch.cat((body_verts, face0_centroid), dim=0)
        body_faces = torch.tensor(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            dtype=torch.int32,
            device=self.device,
        )
        physics = PhysicsConfig(dt=1.0 / 300.0, gravity=0.0, contact_model="ipc_cloth", barrier_eps=barrier_eps)
        model = ModelBuilder(cloth_rest, cloth_faces, pinned=cloth_pinned).build(Material(friction=0.0), physics)
        solver = Solver(model, net, body_faces, config=SolverConfig(iterations=1, dat=True, cuda_graph=False))
        jb = JointBody(solver, body_verts, body_faces, JointBodyConfig(pair_contact_stiffness=stiffness, pair_contact_radius=radius))
        empty_i32 = torch.empty(0, dtype=torch.int32, device=self.device)
        jb.joint.cross_pairs = ContactPairs(
            torch.tensor([len(cloth_rest) + 4], dtype=torch.int32, device=self.device),
            torch.tensor([0], dtype=torch.int32, device=self.device),
            empty_i32,
            empty_i32,
        )
        e_cross = cross_contact(jb.joint, cloth_rest, body_verts, stiffness, gradient=False, radius=radius, friction=0.0)
        g_cross = cross_contact(jb.joint, cloth_rest, body_verts, stiffness, gradient=True, radius=radius, friction=0.0)
        self.assertTrue(torch.isfinite(e_cross).all() and torch.isfinite(g_cross).all())
        self.assertEqual(float(e_cross), 0.0)
        self.assertEqual(float(g_cross.abs().max()), 0.0)

    def test_energy_ipc_and_ipc_cloth_gradient_fd(self):
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.0012, device=self.device)
        half = len(rest) // 2
        c, s = 0.96, 0.28
        top = rest[half:].clone()
        rest[half:, 0] = c * top[:, 0] - s * top[:, 1]
        rest[half:, 1] = s * top[:, 0] + c * top[:, 1]
        rest[half:, 2] += 0.0005 * top[:, 0]

        for contact_model in ("ipc", "ipc_cloth"):
            physics = PhysicsConfig(
                dt=1.0 / 60.0,
                contact_model=contact_model,
                barrier_eps=1e-3,
                cloth_contact_radius=0.002,
                cloth_contact_stiffness=1000.0,
                body_contact_radius=0.002,
                body_contact_stiffness=1000.0,
            )
            material = Material(density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=1e-3, friction=0.0)
            model = ModelBuilder(rest, faces, pinned=pinned).build(material, physics)
            solver_cfg = SolverConfig(dat=False, cuda_graph=False, query_radius=0.02)
            net = LearnedOptimizer().to(self.device).eval()
            solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device), config=solver_cfg)

            x = rest.clone()
            x[half:, 2] -= 0.0003
            snap = solver.detect(x)
            self.assertGreater(len(snap.contacts.vertex_ids) + len(snap.contacts.edge_a), 0)

            n = len(x)
            pts = x.clone()
            pts[:, 2] = -0.0008
            normals = torch.zeros_like(x)
            normals[:, 2] = 1.0
            body = BodyContact.single(
                pts, torch.zeros_like(x), torch.zeros(n, dtype=torch.int64, device=self.device),
                torch.full((n, 3), 1.0 / 3.0, device=self.device), normals, torch.full((n,), 0.0008, device=self.device),
            )

            g_anal = solver.energy.gradient(x, x, x, body, cloth_pairs=snap.contacts)
            _, g_terms = solver.energy._evaluate(x, x, x, body, cloth_pairs=snap.contacts, compute_gradients=True)
            self.assertTrue(torch.isfinite(g_anal).all())
            self.assertLess(float((g_anal - g_terms.sum(0)).norm() / g_anal.norm().clamp_min(1e-12)), 1e-5)

            torch.manual_seed(0)
            v = torch.randn_like(x)
            v = v / v.norm()
            eps = 5e-6
            e_p, _ = solver.energy.evaluate(x + eps * v, x, x, body, cloth_pairs=snap.contacts)
            e_m, _ = solver.energy.evaluate(x - eps * v, x, x, body, cloth_pairs=snap.contacts)
            fd = float((e_p - e_m) / (2.0 * eps))
            anal = float((g_anal * v).sum())
            rel = abs(fd - anal) / max(abs(anal), 1e-8)
            self.assertLess(rel, 1e-2, f"{contact_model}: FD={fd}, anal={anal}, rel={rel}")

    def test_joint_body_ipc_cloth_vs_ipc(self):
        cloth_rest, cloth_faces, pinned = _single_sheet_mesh(4, z=0.0005, device=self.device)
        body_verts, body_faces = _plane_collider(z=0.0, device=self.device, extent=0.22)
        body_verts = torch.cat(
            (body_verts, torch.tensor([[0.1, 0.1, 0.0]], dtype=torch.float32, device=self.device)),
            dim=0,
        )
        body_faces = torch.tensor(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            dtype=torch.int32,
            device=self.device,
        )

        net = LearnedOptimizer().to(self.device).eval()
        with torch.no_grad():
            net.direction_head[-1].weight.zero_()
            net.direction_head[-1].bias.zero_()

        results = {}
        for contact_model in ("cubic", "ipc_cloth", "ipc"):
            physics = PhysicsConfig(
                dt=1.0 / 300.0,
                gravity=0.0,
                contact_model=contact_model,
                barrier_eps=1e-3,
                body_contact_radius=0.002,
                body_contact_stiffness=1000.0,
                cloth_contact_radius=0.002,
                cloth_contact_stiffness=1000.0,
            )
            model = ModelBuilder(cloth_rest, cloth_faces, pinned=pinned).build(Material(friction=0.0), physics)
            solver_cfg = SolverConfig(iterations=2, dat=True, cuda_graph=False, query_radius=0.02, initialization="inertial")
            solver = Solver(model, net, body_faces, config=solver_cfg)
            joint_cfg = JointBodyConfig(pair_contact_stiffness=1000.0, pair_contact_radius=0.002)
            jb = JointBody(solver, body_verts, body_faces, joint_cfg)
            state = State(cloth_rest.clone(), torch.zeros_like(cloth_rest))
            ctrl = Control(body_verts.clone(), body_verts.clone(), cloth_rest[solver.pin_indices].clone())
            terms = jb.step(state, ctrl, compute_energy=True)
            results[contact_model] = (terms, jb)

            if contact_model in ("ipc_cloth", "ipc"):
                cloth_x = cloth_rest.clone()
                g_cross = cross_contact(
                    jb.joint, cloth_x, body_verts, 1000.0, gradient=True, radius=0.002, friction=0.0,
                )
                self.assertGreater(float(g_cross.norm()), 0.0)
                torch.manual_seed(5)
                v = torch.randn_like(cloth_x)
                v = v / v.norm()
                eps = 2e-5
                e_p = cross_contact(jb.joint, cloth_x + eps * v, body_verts, 1000.0, gradient=False, radius=0.002, friction=0.0)
                e_m = cross_contact(jb.joint, cloth_x - eps * v, body_verts, 1000.0, gradient=False, radius=0.002, friction=0.0)
                fd = float((e_p - e_m) / (2.0 * eps))
                anal = float((g_cross * v).sum())
                self.assertLess(abs(fd - anal) / max(abs(anal), 1e-8), 2e-2)

        t_cubic, _ = results["cubic"]
        t_ipc_cloth, _ = results["ipc_cloth"]
        t_ipc, _ = results["ipc"]

        self.assertGreater(t_cubic["body_contact"], 0.0)
        self.assertGreater(t_cubic["pair_contact"], 0.0)
        self.assertAlmostEqual(t_ipc_cloth["body_contact"], t_cubic["body_contact"], places=5)
        self.assertAlmostEqual(t_ipc_cloth["pair_contact"], t_ipc["pair_contact"], places=5)
        self.assertGreater(t_ipc_cloth["pair_contact"], t_cubic["pair_contact"])
        self.assertGreater(t_ipc["body_contact"], t_cubic["body_contact"])

    def test_physics_config_validation_and_cubic_defaults(self):
        self.assertEqual(PhysicsConfig().contact_model, "cubic")
        self.assertEqual(load_config(_REPO_ROOT / "config.yaml").physics.contact_model, "cubic")
        self.assertEqual(load_train_config(_REPO_ROOT / "train.yaml").physics.contact_model, "cubic")

        for bad_eps in (0.0, -1e-3, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PhysicsConfig(barrier_eps=bad_eps)
        with self.assertRaises(ValueError):
            PhysicsConfig(contact_model="unknown")


if __name__ == "__main__":
    unittest.main()
