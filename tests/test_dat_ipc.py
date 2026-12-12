"""GPU unit tests for optional C^2 IPC log-barrier contact and DAT-in-the-loop training."""
import math
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path

import pytest
import torch
import warp as wp

from nedo.collision.joint import JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig, load_checkpoint, load_config
from nedo.data.dataset import Sequence
from nedo.energy.contact import contact_potential, cross_contact, ipc_contact_potential
from nedo.model import ModelBuilder
from nedo.nn import build_optimizer, fused_backend
from nedo.nn.fused import FusedOptimizer
from nedo.nn.network import LearnedOptimizer
from nedo.solver.joint_body import JointBody
from nedo.solver.solver import Solver
from nedo.state import BodyContact, ContactPairs, Control, History, State
from nedo.train.batch import (
    EpisodeCache,
    TrainingBatch,
    _robust_compress_grad,
    _TotalEnergyNormalized,
    prepare_batch,
)
from nedo.train.config import TrainConfig, load_train_config
from nedo.train.pool import EpisodePool
from nedo.train.runner import GraphedOptimizers, build_optimizers
from nedo.train.unroll import UnrolledTrainingBatch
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


def _clone_state(state: State) -> State:
    return State(
        state.positions.clone(),
        state.velocity.clone(),
        previous_velocity=None if state.previous_velocity is None else state.previous_velocity.clone(),
        history=None if state.history is None else state.history.clone(),
        candidate=None if state.candidate is None else state.candidate.clone(),
        inertial=None if state.inertial is None else state.inertial.clone(),
        collision_snapshot=state.collision_snapshot,
        body_contact=state.body_contact,
        iteration=state.iteration,
        frame=state.frame,
    )


@dataclass
class _DummyEpisode:
    solver: Solver
    state: State
    control: Control
    cloth_contact: bool = True
    _cache: EpisodeCache = None

    def __post_init__(self):
        if self._cache is None:
            self._cache = EpisodeCache()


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
        self.assertGreater(float(e_cross), 0.0)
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
        self.assertEqual(load_config(_REPO_ROOT / "configs" / "default.yaml").physics.contact_model, "cubic")
        self.assertEqual(load_train_config(_REPO_ROOT / "configs" / "train" / "cloth.yaml").physics.contact_model, "cubic")

        for bad_eps in (0.0, -1e-3, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PhysicsConfig(barrier_eps=bad_eps)
        with self.assertRaises(ValueError):
            PhysicsConfig(contact_model="unknown")


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestDATTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        wp.init()

    def test_moving_pins_do_not_bypass_dat(self):
        n_side = 5
        nv = n_side * n_side
        rest, faces, _ = _two_sheet_mesh(n_side, gap=0.004, device=self.device)
        pinned = torch.zeros(2 * nv, dtype=torch.bool, device=self.device)
        pinned[0] = True
        pinned[n_side - 1] = True
        pinned[nv - n_side] = True
        pinned[nv - 1] = True
        center_pin = nv + (n_side // 2) * n_side + (n_side // 2)
        pinned[center_pin] = True

        physics = PhysicsConfig(
            dt=1.0 / 60.0,
            contact_model="ipc_cloth",
            barrier_eps=1e-3,
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver_cfg = SolverConfig(
            iterations=10,
            dat=True,
            cuda_graph=False,
            query_radius=0.02,
            dat_gamma=0.85,
            initialization="inertial",
        )
        torch.manual_seed(11)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.02)
            net.scale_head[-1].weight.normal_(std=0.02)

        empty_body = torch.empty((0, 3), dtype=torch.int32, device=self.device)
        solver_train = Solver(model, net, empty_body, config=solver_cfg, prescribe_pins=False)
        solver_ref = Solver(model, net, empty_body, config=solver_cfg, prescribe_pins=False)

        pin_targets = rest[solver_train.pin_indices].clone()
        center_slot = int((solver_train.pin_indices == center_pin).nonzero().item())
        pin_targets[center_slot, 2] = -0.02
        ctrl = Control(
            torch.empty((0, 3), device=self.device),
            torch.empty((0, 3), device=self.device),
            pin_targets,
        )

        state_train = State(rest.clone(), torch.zeros_like(rest))
        state_ref = _clone_state(state_train)
        ep = _DummyEpisode(solver=solver_train, state=state_train, control=ctrl, cloth_contact=True)
        prepare_batch([ep])
        solver_ref.prepare(state_ref, ctrl)

        self.assertGreater(float(state_train.candidate[center_pin, 2]), 0.0)
        self.assertTrue(torch.allclose(state_train.candidate, state_ref.candidate, atol=1e-6))

        batch = TrainingBatch(net)
        completed, losses, finite = batch.iterate_and_backward(
            [ep], [0], body_stiffness=1000.0, cloth_stiffness=1000.0,
        )
        self.assertTrue(finite)
        self.assertEqual(len(completed), 1)
        self.assertTrue(torch.isfinite(losses).all())
        _, train_res = completed[0]

        with torch.no_grad():
            ref_res = solver_ref.iterate(state_ref, ctrl, body_stiffness=1000.0, cloth_stiffness=1000.0)

        self.assertGreater(float(train_res.positions[center_pin, 2]), 0.0)
        self.assertTrue(torch.allclose(train_res.positions, ref_res.positions, atol=1e-5))
        self.assertTrue(torch.allclose(train_res.history.last_update, ref_res.history.last_update, atol=1e-5))
        self.assertGreaterEqual(batch.last_dat_stats["dat_eff"], 0.0)
        self.assertLessEqual(batch.last_dat_stats["dat_eff"], 1.0 + 1e-5)

        solver_p_train = Solver(model, net, empty_body, config=solver_cfg, prescribe_pins=True)
        solver_p_ref = Solver(model, net, empty_body, config=solver_cfg, prescribe_pins=True)
        st_p_train = State(rest.clone(), torch.zeros_like(rest))
        st_p_ref = _clone_state(st_p_train)
        ep_p = _DummyEpisode(solver=solver_p_train, state=st_p_train, control=ctrl, cloth_contact=True)
        prepare_batch([ep_p])
        solver_p_ref.prepare(st_p_ref, ctrl)
        self.assertTrue(torch.equal(st_p_train.positions, st_p_ref.positions))
        self.assertAlmostEqual(float(st_p_train.positions[center_pin, 2]), -0.02, places=6)
        self.assertTrue(torch.allclose(st_p_train.candidate, st_p_ref.candidate, atol=1e-6))

    def test_prepare_batch_matches_solver_prepare(self):
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.005, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.005, device=self.device)
        physics = PhysicsConfig(
            dt=1.0 / 30.0,
            gravity=9.81,
            damping_rate=0.5,
            contact_model="ipc_cloth",
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        net = LearnedOptimizer().to(self.device).train()

        vel = torch.zeros_like(rest)
        vel[:, 1] = -1.5
        vel[len(rest) // 2:, 2] = -0.6
        prev_vel = vel.clone()
        prev_vel[:, 1] += 0.2

        for init_mode in ("inertial", "adaptive", "gravity"):
            for reuse_contacts in (False, True):
                for prescribe_pins in (False, True):
                    solver_cfg = SolverConfig(
                        dat=True,
                        cuda_graph=False,
                        query_radius=0.02,
                        dat_gamma=0.85,
                        initialization=init_mode,
                        reuse_contacts=reuse_contacts,
                    )
                    s_batch = Solver(model, net, body_faces, config=solver_cfg, prescribe_pins=prescribe_pins)
                    s_ref = Solver(model, net, body_faces, config=solver_cfg, prescribe_pins=prescribe_pins)

                    pin_targets = rest[s_batch.pin_indices].clone()
                    pin_targets[:, 1] -= 0.025
                    ctrl = Control(body_verts.clone(), body_verts.clone(), pin_targets)

                    st_batch = State(rest.clone(), vel.clone(), previous_velocity=prev_vel.clone())
                    st_ref = _clone_state(st_batch)

                    if reuse_contacts:
                        shifted = rest.clone()
                        shifted[:, 0] += 0.001
                        st_batch.collision_snapshot = s_batch.detect(shifted)
                        st_ref.collision_snapshot = s_ref.detect(shifted)

                    ep = _DummyEpisode(solver=s_batch, state=st_batch, control=ctrl, cloth_contact=True)
                    prepare_batch([ep])
                    s_ref.prepare(st_ref, ctrl)

                    tag = f"init={init_mode}, reuse={reuse_contacts}, prescribe={prescribe_pins}"
                    self.assertTrue(torch.allclose(st_batch.positions, st_ref.positions, atol=1e-6), tag)
                    self.assertTrue(torch.allclose(st_batch.inertial, st_ref.inertial, atol=1e-6), tag)
                    self.assertTrue(torch.allclose(st_batch.candidate, st_ref.candidate, atol=1e-6), tag)
                    self.assertTrue(
                        torch.allclose(
                            st_batch.collision_snapshot.reference,
                            st_ref.collision_snapshot.reference,
                            atol=1e-6,
                        ),
                        tag,
                    )

    def test_ste_forward_strictly_equals_projected_for_large_updates(self):
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.002, device=self.device)
        physics = PhysicsConfig(
            dt=1.0 / 60.0,
            contact_model="ipc_cloth",
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver_cfg = SolverConfig(
            dat=True,
            dat_clamp_log_scale=False,
            cuda_graph=False,
            query_radius=0.02,
            dat_gamma=0.85,
            initialization="inertial",
        )
        torch.manual_seed(17)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.1)
            net.direction_head[-1].bias.fill_(1.0)
            net.scale_head[-1].weight.zero_()
            net.scale_head[-1].bias.fill_(math.log(3.0))

        solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device), config=solver_cfg)
        state = State(rest.clone(), torch.zeros_like(rest))
        ctrl = Control(
            torch.empty((0, 3), device=self.device),
            torch.empty((0, 3), device=self.device),
            rest[solver.pin_indices].clone(),
        )
        ep = _DummyEpisode(solver=solver, state=state, control=ctrl, cloth_contact=True)
        prepare_batch([ep])
        state.history.log_scale.fill_(math.log(1e5))

        recorded = {}
        orig_project = solver.dat.project

        def _spy_project(snapshot, proposed, current, *args, **kwargs):
            out = orig_project(snapshot, proposed, current, *args, **kwargs)
            recorded["proposed"] = proposed.detach().clone()
            recorded["current"] = current.detach().clone()
            recorded["projected"] = out.positions.detach().clone()
            return out

        solver.dat.project = _spy_project

        batch = TrainingBatch(net)
        completed, losses, finite = batch.iterate_and_backward(
            [ep], [0], body_stiffness=1000.0, cloth_stiffness=1000.0,
        )
        self.assertTrue(finite)
        self.assertEqual(len(completed), 1)
        self.assertTrue(torch.isfinite(losses).all())
        _, res = completed[0]
        raw_update = recorded["proposed"] - recorded["current"]
        self.assertGreater(float(raw_update.abs().max()), 1e4)
        u_proj = recorded["projected"] - recorded["current"]
        naive_ste = recorded["current"] + raw_update + (u_proj - raw_update)
        self.assertGreater(float((naive_ste - recorded["projected"]).abs().max()), 1e-4)
        self.assertTrue(torch.equal(res.positions, recorded["projected"]))
        self.assertGreater(float(net.direction_head[-1].weight.grad.abs().sum()), 0.0)

    def test_dat_contact_buffer_does_not_overflow(self):
        # Even when vt_buffer_size / ee_buffer_size are explicitly capped (e.g., inherited from train.yaml),
        # DAT must uncap its contact detector so dense neighborhoods never silently drop pairs.
        rest, faces, pinned = _two_sheet_mesh(6, gap=0.002, device=self.device)
        physics = PhysicsConfig(dt=1.0 / 60.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0)
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        net = LearnedOptimizer().to(self.device).eval()
        empty_body = torch.empty((0, 3), dtype=torch.int32, device=self.device)

        cfg_capped_nodat = SolverConfig(
            dat=False, cuda_graph=False, query_radius=0.1, vt_buffer_size=2, ee_buffer_size=2,
        )
        cfg_capped_dat = SolverConfig(
            dat=True, cuda_graph=False, query_radius=0.1, vt_buffer_size=2, ee_buffer_size=2,
        )
        cfg_uncapped_dat = SolverConfig(
            dat=True, cuda_graph=False, query_radius=0.1, vt_buffer_size=None, ee_buffer_size=None,
        )

        s_nodat = Solver(model, net, empty_body, config=cfg_capped_nodat)
        s_dat = Solver(model, net, empty_body, config=cfg_capped_dat)
        s_ref = Solver(model, net, empty_body, config=cfg_uncapped_dat)

        self.assertEqual(s_nodat.detector.config.vt_buffer_size, 2)
        self.assertIsNone(s_dat.detector.config.vt_buffer_size)
        self.assertIsNone(s_dat.detector.config.ee_buffer_size)

        snap_nodat = s_nodat.detect(rest)
        snap_dat = s_dat.detect(rest)
        snap_ref = s_ref.detect(rest)

        # Confirm the scene genuinely exceeds the small cap (2 per row) and DAT retains 100% of pairs.
        self.assertGreater(len(snap_ref.contacts.vertex_ids), len(snap_nodat.contacts.vertex_ids))
        self.assertGreater(len(snap_ref.contacts.edge_a), len(snap_nodat.contacts.edge_a))
        self.assertEqual(len(snap_dat.contacts.vertex_ids), len(snap_ref.contacts.vertex_ids))
        self.assertEqual(len(snap_dat.contacts.edge_a), len(snap_ref.contacts.edge_a))

    def test_optimizer_graph_captured_once_under_dat(self):
        # Verify TrainingBatch reuses static p.grad tensors on the dynamic DAT path so
        # GraphedOptimizers captures its CUDA graph once (after 2 warmup steps) and replays thereafter.
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.002, device=self.device)
        physics = PhysicsConfig(
            dt=1.0 / 60.0,
            contact_model="ipc_cloth",
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver_cfg = SolverConfig(iterations=10, dat=True, cuda_graph=False, query_radius=0.02, initialization="inertial")

        torch.manual_seed(29)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        empty_body = torch.empty((0, 3), dtype=torch.int32, device=self.device)
        episodes = []
        for _ in range(2):
            solver = Solver(model, net, empty_body, config=solver_cfg)
            ctrl = Control(
                torch.empty((0, 3), device=self.device),
                torch.empty((0, 3), device=self.device),
                rest[solver.pin_indices].clone(),
            )
            episodes.append(_DummyEpisode(solver=solver, state=State(rest.clone(), torch.zeros_like(rest)), control=ctrl))
        prepare_batch(episodes)

        train_cfg = TrainConfig(batch_size=2, optimizer="muon")
        optimizers = build_optimizers(net, train_cfg)
        optim = GraphedOptimizers(optimizers, net, self.device, batch_size=2)
        batch = TrainingBatch(net)

        captured_graph = None
        first_grad_ids = None
        for step in range(6):
            completed, losses, finite = batch.iterate_and_backward(
                episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0,
            )
            self.assertTrue(finite)
            self.assertEqual(len(completed), 2)
            self.assertTrue(torch.isfinite(losses).all())
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            grad_ids = [id(g) for g in grads]
            if first_grad_ids is None:
                first_grad_ids = grad_ids
            else:
                self.assertEqual(grad_ids, first_grad_ids, f"p.grad tensor identity changed at step {step}")
            optim.step(grads, 2)
            if step < 2:
                self.assertIsNone(optim._graph)
            elif step == 2:
                self.assertIsNotNone(optim._graph)
                captured_graph = optim._graph
            else:
                self.assertIs(optim._graph, captured_graph, f"GraphedOptimizers recaptured graph at step {step}")
            for idx, res in completed:
                episodes[idx].solver.accept(episodes[idx].state, res)

    def test_dat_checkpoint_resume_consistency(self):
        # Mid-frame DAT checkpoint must restore the exact collision_snapshot reference & pairs
        # so the next DAT iteration matches an uninterrupted run bit-for-bit, while still
        # supporting legacy checkpoints that omit `collision_reference`.
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.002, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.01, device=self.device)
        seq = Sequence(
            garment="two_sheet_test",
            rest=rest.cpu(),
            faces=faces.cpu(),
            pin_mask=pinned.cpu(),
            initial_positions=rest.cpu(),
            body_frames=body_verts.cpu().unsqueeze(0).repeat(3, 1, 1),
            body_faces=body_faces.cpu(),
            pin_frames=rest[pinned].cpu().unsqueeze(0).repeat(3, 1, 1),
            dt=1.0 / 60.0,
        )
        physics = PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0)
        solver_cfg = SolverConfig(iterations=6, dat=True, cuda_graph=False, query_radius=0.02, initialization="inertial")

        torch.manual_seed(31)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        pool_stub = EpisodePool.__new__(EpisodePool)
        pool_stub.config = type("_Cfg", (), {"physics": physics, "solver": solver_cfg})()
        pool_stub.network = net
        pool_stub.device = self.device
        pool_stub._builder_cache = {}
        pool_stub._graph_cache = {}
        pool_stub._pin_cache = {}
        pool_stub._detector_pool = {}
        pool_stub._pending = []

        ep_orig = pool_stub.build_episode(seq, Material(), True)
        pool_stub.prepare_pending()

        # Advance 1 iteration so state.candidate != collision_snapshot.reference (without triggering refresh).
        batch = TrainingBatch(net)
        completed, _, finite = batch.iterate_and_backward([ep_orig], [0], body_stiffness=1000.0, cloth_stiffness=1000.0)
        self.assertTrue(finite)
        ep_orig.solver.accept(ep_orig.state, completed[0][1])
        self.assertFalse(torch.equal(ep_orig.state.candidate, ep_orig.state.collision_snapshot.reference))

        record = ep_orig.checkpoint()
        self.assertIn("collision_reference", record)

        def _restore(rec):
            restored_seq = Sequence(**rec["sequence"])
            st_dict = {
                name: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for name, value in rec["state"].items()
            }
            if st_dict["history"] is not None:
                st_dict["history"] = History(**{
                    k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in st_dict["history"].items()
                })
            return pool_stub.build_episode(
                restored_seq, Material(**rec["material"]), rec["cloth_contact"], State(**st_dict),
                iterations=rec["iterations"], collision_reference=rec.get("collision_reference"),
            )

        ep_resumed = _restore(record)
        self.assertTrue(torch.equal(
            ep_resumed.state.collision_snapshot.reference,
            ep_orig.state.collision_snapshot.reference,
        ))
        self.assertTrue(torch.equal(
            ep_resumed.state.collision_snapshot.contacts.vertex_ids,
            ep_orig.state.collision_snapshot.contacts.vertex_ids,
        ))
        self.assertTrue(torch.equal(
            ep_resumed.state.collision_snapshot.contacts.edge_a,
            ep_orig.state.collision_snapshot.contacts.edge_a,
        ))

        # Next training iteration matches the uninterrupted episode bit-for-bit.
        comp_orig, loss_orig, _ = batch.iterate_and_backward([ep_orig], [0], body_stiffness=1000.0, cloth_stiffness=1000.0)
        comp_res, loss_res, _ = batch.iterate_and_backward([ep_resumed], [0], body_stiffness=1000.0, cloth_stiffness=1000.0)
        self.assertTrue(torch.allclose(comp_orig[0][1].positions, comp_res[0][1].positions, atol=1e-6))
        self.assertTrue(torch.allclose(loss_orig, loss_res, atol=1e-6))

        # Legacy checkpoint without `collision_reference` still restores cleanly using `state.candidate`.
        legacy_record = dict(record)
        legacy_record.pop("collision_reference")
        ep_legacy = _restore(legacy_record)
        self.assertTrue(torch.equal(ep_legacy.state.collision_snapshot.reference, ep_legacy.state.candidate))

    def test_default_cubic_non_dat_backward_compatibility(self):
        cfg = load_config(_REPO_ROOT / "configs" / "default.yaml")
        train_cfg = load_train_config(_REPO_ROOT / "configs" / "train" / "cloth.yaml")
        self.assertEqual(cfg.physics.contact_model, "cubic")
        self.assertTrue(cfg.solver.dat)
        self.assertTrue(cfg.solver.dat_clamp_log_scale)
        self.assertEqual(train_cfg.physics.contact_model, "cubic")
        self.assertFalse(train_cfg.solver.dat)
        self.assertIsNone(train_cfg.train.init_weights)

        # Verify existing pretrained checkpoint loads cleanly and uses FusedOptimizer unchanged.
        ckpt = load_checkpoint(_REPO_ROOT / "checkpoints" / "2026-12-05.pt")
        infer_net = build_optimizer(**asdict(cfg.network)).to(self.device).eval()
        infer_net.load_state_dict(ckpt["network"])
        self.assertTrue(FusedOptimizer.supports(infer_net))

        rest, faces, pinned = _two_sheet_mesh(4, gap=0.0015, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.01, device=self.device)
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), PhysicsConfig(dt=1.0 / 60.0))
        solver_cfg = SolverConfig(iterations=5, dat=False, cuda_graph=False, initialization="inertial")
        torch.manual_seed(21)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        episodes = []
        for _ in range(2):
            solver = Solver(model, net, body_faces, config=solver_cfg)
            state = State(rest.clone(), torch.zeros_like(rest))
            ctrl = Control(body_verts.clone(), body_verts.clone(), rest[solver.pin_indices].clone())
            episodes.append(_DummyEpisode(solver=solver, state=state, control=ctrl, cloth_contact=True))
        prepare_batch(episodes)

        batch = TrainingBatch(net)
        completed, losses, finite = batch.iterate_and_backward(
            episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0,
        )
        self.assertTrue(finite)
        self.assertEqual(len(completed), 2)
        self.assertTrue(torch.isfinite(losses).all())
        self.assertEqual(len(batch._buckets), 1)
        self.assertEqual(batch.last_dat_stats, {})
        for head in (net.direction_head[-1], net.scale_head[-1]):
            self.assertIsNotNone(head.weight.grad)
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad.abs().sum()), 0.0)

    def test_cuda_graph_matches_eager_inference(self):
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.0018, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.004, device=self.device)
        torch.manual_seed(42)
        net = LearnedOptimizer().to(self.device).eval()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        for contact_model in ("cubic", "ipc_cloth", "ipc"):
            for clamp_log_scale in (True, False):
                physics = PhysicsConfig(
                    dt=1.0 / 60.0,
                    contact_model=contact_model,
                    barrier_eps=1e-3,
                    cloth_contact_radius=0.002,
                    cloth_contact_stiffness=1000.0,
                )
                model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
                cfg_eager = SolverConfig(
                    iterations=6,
                    dat=True,
                    dat_clamp_log_scale=clamp_log_scale,
                    reuse_contacts=True,
                    cuda_graph=False,
                    query_radius=0.02,
                    initialization="adaptive",
                )
                cfg_graph = SolverConfig(
                    iterations=6,
                    dat=True,
                    dat_clamp_log_scale=clamp_log_scale,
                    reuse_contacts=True,
                    cuda_graph=True,
                    query_radius=0.02,
                    initialization="adaptive",
                )
                s_eager = Solver(model, net, body_faces, config=cfg_eager)
                s_graph = Solver(model, net, body_faces, config=cfg_graph)

                vel = torch.zeros_like(rest)
                vel[len(rest) // 2:, 2] = -0.15
                st_eager = State(rest.clone(), vel.clone())
                st_graph = _clone_state(st_eager)

                controls = []
                for step_i in range(4):
                    b_cur = body_verts.clone()
                    b_cur[:, 2] += 0.0005 * step_i
                    b_nxt = body_verts.clone()
                    b_nxt[:, 2] += 0.0005 * (step_i + 1)
                    controls.append(Control(b_cur, b_nxt, rest[s_eager.pin_indices].clone()))

                s_eager.step_many(st_eager, controls, compute_last_energy=True)
                s_graph.step_many(st_graph, controls, compute_last_energy=True)

                tag = f"contact={contact_model}, clamp={clamp_log_scale}"
                self.assertTrue(torch.allclose(st_graph.positions, st_eager.positions, atol=1e-4, rtol=1e-3), tag)
                self.assertTrue(torch.allclose(st_graph.velocity, st_eager.velocity, atol=1e-2, rtol=1e-2), tag)
                self.assertTrue(
                    torch.allclose(st_graph.history.log_scale, st_eager.history.log_scale, atol=1e-2, rtol=1e-2),
                    tag,
                )


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestDATStabilization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        wp.init()

    def test_robust_asinh_and_tangent_projection(self):
        torch.manual_seed(7)
        n1, n2 = 200, 150
        n = n1 + n2
        g = torch.randn(n, 3, device=self.device)
        g[0] = torch.tensor([1e5, -2e5, 5e4], device=self.device)
        lengths = torch.tensor([n1, n2], dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(torch.arange(2, device=self.device), lengths)

        compressed = _robust_compress_grad(g, node_ids, (n1, n2), 1.0)
        cos = (g * compressed).sum(-1) / (g.norm(dim=-1) * compressed.norm(dim=-1)).clamp_min(1e-12)
        self.assertGreater(float(cos.min()), 1.0 - 1e-5)

        cand = torch.zeros(n, 3, device=self.device, requires_grad=True)
        tot = torch.zeros(2, device=self.device)
        out_l2 = _TotalEnergyNormalized.apply(cand, tot, g, node_ids, lengths, (n1, n2), "l2", 1.0, None, None)
        out_l2.sum().backward()
        self.assertLess(float(cand.grad[1:n1].norm()), 1e-3)

        wall_dir = torch.zeros(n, 3, device=self.device)
        wall_dir[1, 2] = 1.0
        wall_dir[2, 2] = 1.0
        g_test = g.clone()
        g_test[1] = torch.tensor([1.0, 0.0, -5.0], device=self.device)
        g_test[2] = torch.tensor([1.0, 0.0, 5.0], device=self.device)

        cand2 = torch.zeros(n, 3, device=self.device, requires_grad=True)
        out_tan = _TotalEnergyNormalized.apply(cand2, tot, g_test, node_ids, lengths, (n1, n2), "asinh", 1.0, None, wall_dir)
        out_tan.sum().backward()
        self.assertGreater(float(cand2.grad[1:n1].norm()), 0.5)
        self.assertAlmostEqual(float(cand2.grad[1, 2]), 0.0, places=6)
        self.assertGreater(float(cand2.grad[2, 2]), 0.0)

        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[0] = True
        pinned[n1] = True
        g_small_pin = g.clone()
        g_small_pin[pinned] = 1.0
        g_huge_pin = g.clone()
        g_huge_pin[pinned] = 1e8

        for mode in ("l2", "asinh"):
            c_small = torch.zeros(n, 3, device=self.device, requires_grad=True)
            c_huge = torch.zeros(n, 3, device=self.device, requires_grad=True)
            _TotalEnergyNormalized.apply(
                c_small, tot, g_small_pin, node_ids, lengths, (n1, n2), mode, 1.0, None, None, pinned,
            ).sum().backward()
            _TotalEnergyNormalized.apply(
                c_huge, tot, g_huge_pin, node_ids, lengths, (n1, n2), mode, 1.0, None, None, pinned,
            ).sum().backward()
            self.assertTrue(torch.equal(c_small.grad[pinned], torch.zeros_like(c_small.grad[pinned])))
            self.assertTrue(torch.equal(c_huge.grad[pinned], torch.zeros_like(c_huge.grad[pinned])))
            self.assertTrue(torch.allclose(c_small.grad[~pinned], c_huge.grad[~pinned], atol=1e-6, rtol=1e-6))
            self.assertAlmostEqual(float(c_huge.grad[1:n1].norm()), 1.0, places=5)
            self.assertAlmostEqual(float(c_huge.grad[n1 + 1:].norm()), 1.0, places=5)

    def test_stabilization_parameter_validation_and_defaults(self):
        train_cfg = load_train_config(_REPO_ROOT / "configs" / "train" / "cloth.yaml")
        self.assertEqual(train_cfg.train.grad_norm_mode, "l2")
        self.assertEqual(train_cfg.train.dat_ste_mode, "ste")
        self.assertEqual(train_cfg.train.dat_waste_weight, 0.0)
        self.assertEqual(train_cfg.train.dat_unproj_weight, 0.0)

        net = LearnedOptimizer().to(self.device)
        self.assertTrue(TrainingBatch(net)._use_static_bucket)

        for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TrainConfig(grad_asinh_scale=bad_scale)
            with self.assertRaises(ValueError):
                TrainingBatch(net, grad_asinh_scale=bad_scale)

        for bad_waste in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TrainConfig(dat_waste_weight=bad_waste)
            with self.assertRaises(ValueError):
                TrainingBatch(net, dat_waste_weight=bad_waste)

        for bad_unproj in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TrainConfig(dat_unproj_weight=bad_unproj)
            with self.assertRaises(ValueError):
                TrainingBatch(net, dat_unproj_weight=bad_unproj)

        with self.assertRaises(ValueError):
            TrainConfig(grad_norm_mode="bad")
        with self.assertRaises(ValueError):
            TrainConfig(dat_ste_mode="bad")

    def test_dat_in_the_loop_tangent_ste_and_anchor(self):
        rest, faces, pinned = _two_sheet_mesh(5, gap=0.0014, device=self.device)
        torch.manual_seed(3)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.2)
            net.direction_head[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.0], device=self.device))
            net.scale_head[-1].weight.normal_(std=0.05)

        for contact_model in ("cubic", "ipc_cloth", "ipc"):
            for ste_mode in ("ste", "tangent"):
                physics = PhysicsConfig(
                    dt=1.0 / 60.0,
                    contact_model=contact_model,
                    barrier_eps=1e-3,
                    cloth_contact_radius=0.002,
                    cloth_contact_stiffness=1000.0,
                )
                model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
                solver_cfg = SolverConfig(
                    iterations=12,
                    dat=True,
                    cuda_graph=False,
                    query_radius=0.01,
                    dat_gamma=0.85,
                    initialization="inertial",
                )
                episodes = []
                for _ in range(2):
                    solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device), config=solver_cfg)
                    pos = rest.clone()
                    vel = torch.zeros_like(pos)
                    vel[len(pos) // 2:, 2] = -0.3
                    state = State(pos, vel)
                    ctrl = Control(
                        torch.empty((0, 3), device=self.device),
                        torch.empty((0, 3), device=self.device),
                        pos[solver.pin_indices].clone(),
                    )
                    episodes.append(_DummyEpisode(solver=solver, state=state, control=ctrl, cloth_contact=True))

                prepare_batch(episodes)
                initial_refs = [ep.state.collision_snapshot.reference.clone() for ep in episodes]
                for ep in episodes:
                    ep.state.history.log_scale.fill_(math.log(0.05))

                batch = TrainingBatch(
                    net,
                    grad_norm_mode="asinh",
                    grad_asinh_scale=1.0,
                    dat_ste_mode=ste_mode,
                    dat_waste_weight=0.25,
                    dat_unproj_weight=0.35 if ste_mode == "tangent" else 0.0,
                )
                completed, losses, finite = batch.iterate_and_backward(
                    episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0,
                )
                self.assertTrue(finite)
                self.assertEqual(len(completed), 2)
                self.assertTrue(torch.isfinite(losses).all())
                self.assertGreater(batch.last_dat_stats["dat_trunc"], 0.0)
                self.assertGreaterEqual(batch.last_dat_stats["dat_eff"], 0.0)
                self.assertLess(batch.last_dat_stats["dat_eff"], 0.99)
                self.assertGreater(batch.last_dat_stats["dat_refreshes"], 0.0)
                for ep, init_ref in zip(episodes, initial_refs):
                    self.assertFalse(torch.equal(ep.state.collision_snapshot.reference, init_ref))
                for head in (net.direction_head[-1], net.scale_head[-1]):
                    self.assertIsNotNone(head.weight.grad)
                    self.assertTrue(torch.isfinite(head.weight.grad).all())
                    self.assertGreater(float(head.weight.grad.abs().sum()), 0.0)

    def test_unprojected_anchor_detects_new_collision_pairs(self):
        n_side = 4
        nv = n_side * n_side
        rest, faces, _ = _two_sheet_mesh(n_side, gap=0.015, device=self.device)
        pinned = torch.zeros(2 * nv, dtype=torch.bool, device=self.device)
        pinned[:nv] = True

        dt = 1.0 / 60.0
        physics = PhysicsConfig(
            dt=dt,
            gravity=0.0,
            contact_model="ipc_cloth",
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=5000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(friction=0.0), physics)
        solver_cfg = SolverConfig(
            dat=True,
            dat_clamp_log_scale=False,
            cuda_graph=False,
            query_radius=0.01,
            dat_gamma=0.85,
            initialization="inertial",
        )
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.zero_()
            net.direction_head[-1].bias.copy_(torch.tensor([0.0, 0.0, -5.0], device=self.device))
            net.scale_head[-1].weight.zero_()
            net.scale_head[-1].bias.fill_(math.log(3.0))

        def make_episode():
            solver = Solver(model, net, torch.empty((0, 3), dtype=torch.int32, device=self.device), config=solver_cfg)
            vel = torch.zeros_like(rest)
            vel[nv:, 2] = -0.014 / dt
            state = State(rest.clone(), vel)
            ctrl = Control(
                torch.empty((0, 3), device=self.device),
                torch.empty((0, 3), device=self.device),
                rest[solver.pin_indices].clone(),
            )
            ep = _DummyEpisode(solver=solver, state=state, control=ctrl, cloth_contact=True)
            prepare_batch([ep])
            state.history.log_scale.fill_(math.log(0.00975))
            return ep

        ep_with_contact = make_episode()
        ep_no_contact = make_episode()
        self.assertEqual(len(ep_with_contact.state.collision_snapshot.contacts.vertex_ids), 0)
        self.assertEqual(len(ep_with_contact.state.collision_snapshot.contacts.edge_a), 0)

        batch_anchor = TrainingBatch(
            net,
            grad_norm_mode="asinh",
            dat_ste_mode="tangent",
            dat_waste_weight=0.0,
            dat_unproj_weight=1.0,
        )
        completed_c, loss_with_contact, finite_c = batch_anchor.iterate_and_backward(
            [ep_with_contact], [0], body_stiffness=0.0, cloth_stiffness=5000.0,
        )
        grad_bias_z_with_contact = float(net.direction_head[-1].bias.grad[2])

        _, loss_no_contact, finite_0 = batch_anchor.iterate_and_backward(
            [ep_no_contact], [0], body_stiffness=0.0, cloth_stiffness=0.0,
        )
        grad_bias_z_no_contact = float(net.direction_head[-1].bias.grad[2])

        self.assertTrue(finite_c and finite_0)
        self.assertAlmostEqual(float(loss_no_contact[0]), 0.0, places=5)
        self.assertGreater(float(loss_with_contact[0]), 1e-4)
        self.assertLess(grad_bias_z_with_contact, -1e-4)
        self.assertGreater(grad_bias_z_no_contact, 1e-4)
        self.assertGreater(float(ep_with_contact.state.collision_snapshot.reference[nv:, 2].min()), 0.006)
        self.assertGreater(float(completed_c[0][1].positions[nv:, 2].min()), 0.006)

    def test_optimizer_graph_captured_once_with_stabilization(self):
        rest, faces, pinned = _two_sheet_mesh(4, gap=0.002, device=self.device)
        physics = PhysicsConfig(
            dt=1.0 / 60.0,
            contact_model="ipc_cloth",
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver_cfg = SolverConfig(iterations=10, dat=True, cuda_graph=False, query_radius=0.02, initialization="inertial")

        torch.manual_seed(37)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        empty_body = torch.empty((0, 3), dtype=torch.int32, device=self.device)
        episodes = []
        for _ in range(2):
            solver = Solver(model, net, empty_body, config=solver_cfg)
            ctrl = Control(
                torch.empty((0, 3), device=self.device),
                torch.empty((0, 3), device=self.device),
                rest[solver.pin_indices].clone(),
            )
            episodes.append(_DummyEpisode(solver=solver, state=State(rest.clone(), torch.zeros_like(rest)), control=ctrl))
        prepare_batch(episodes)

        optimizers = build_optimizers(net, TrainConfig(batch_size=2, optimizer="muon"))
        optim = GraphedOptimizers(optimizers, net, self.device, batch_size=2)
        batch = TrainingBatch(
            net,
            grad_norm_mode="asinh",
            grad_asinh_scale=1.0,
            dat_ste_mode="tangent",
            dat_waste_weight=0.5,
            dat_unproj_weight=0.25,
        )

        captured_graph = None
        for step in range(5):
            completed, losses, finite = batch.iterate_and_backward(
                episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0,
            )
            self.assertTrue(finite)
            self.assertTrue(torch.isfinite(losses).all())
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            optim.step(grads, 2)
            if step == 2:
                self.assertIsNotNone(optim._graph)
                captured_graph = optim._graph
            elif step > 2:
                self.assertIs(optim._graph, captured_graph)
            for idx, res in completed:
                episodes[idx].solver.accept(episodes[idx].state, res)

    def test_pretrained_dat_ipc_weights_and_config(self):
        train_cfg = load_train_config(_REPO_ROOT / "configs" / "train" / "dat_ipc.yaml")
        self.assertEqual(train_cfg.physics.contact_model, "ipc_cloth")
        self.assertTrue(train_cfg.solver.dat)
        self.assertIsNone(train_cfg.solver.vt_buffer_size)
        self.assertIsNone(train_cfg.solver.ee_buffer_size)
        self.assertEqual(train_cfg.train.grad_norm_mode, "asinh")
        self.assertEqual(train_cfg.train.dat_ste_mode, "tangent")

        cfg = load_config(_REPO_ROOT / "configs" / "default.yaml")
        ckpt = load_checkpoint(_REPO_ROOT / "checkpoints" / "2026-12-09-dat-ipc.pt")
        net = build_optimizer(**asdict(cfg.network)).to(self.device).eval()
        net.load_state_dict(ckpt["network"])
        self.assertTrue(FusedOptimizer.supports(net))

        rest, faces, pinned = _two_sheet_mesh(4, gap=0.0018, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.004, device=self.device)
        physics = PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_stiffness=5000.0)
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver = Solver(model, net, body_faces, config=SolverConfig(iterations=5, dat=True, cuda_graph=True))
        state = State(rest.clone(), torch.zeros_like(rest))
        ctrl = Control(body_verts.clone(), body_verts.clone(), rest[solver.pin_indices].clone())
        terms = solver.step(state, ctrl, compute_energy=True)
        self.assertTrue(torch.isfinite(state.positions).all())
        self.assertTrue(all(math.isfinite(v) for v in terms.values()))

    @pytest.mark.slow
    def test_multigrid_short_unroll_composes_with_dat_ipc(self):
        rest, faces, pinned = _two_sheet_mesh(5, gap=0.0018, device=self.device)
        body_verts, body_faces = _plane_collider(z=-0.004, device=self.device)
        physics = PhysicsConfig(
            dt=1.0 / 60.0,
            contact_model="ipc_cloth",
            barrier_eps=1e-3,
            cloth_contact_radius=0.002,
            cloth_contact_stiffness=1000.0,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), physics)
        solver_cfg = SolverConfig(iterations=10, dat=True, cuda_graph=False, query_radius=0.02, initialization="inertial")

        torch.manual_seed(43)
        net = build_optimizer(width=48, depth=1, initial_scale=1e-4, multigrid=True).to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        episodes = []
        for _ in range(2):
            solver = Solver(model, net, body_faces, config=solver_cfg)
            ctrl = Control(body_verts.clone(), body_verts.clone(), rest[solver.pin_indices].clone())
            episodes.append(_DummyEpisode(solver=solver, state=State(rest.clone(), torch.zeros_like(rest)), control=ctrl))
        prepare_batch(episodes)

        optimizers = build_optimizers(net, TrainConfig(batch_size=2, optimizer="muon"))
        optim = GraphedOptimizers(optimizers, net, self.device, batch_size=2)
        batch = UnrolledTrainingBatch(
            net,
            unroll_steps=2,
            unroll_weight_mode="linear",
            grad_norm_mode="asinh",
            grad_asinh_scale=1.0,
            dat_ste_mode="tangent",
            dat_waste_weight=0.5,
            dat_unproj_weight=0.25,
        )

        captured_graph = None
        for step in range(4):
            completed, losses, finite = batch.iterate_and_backward(
                episodes, [0, 1], body_stiffness=1000.0, cloth_stiffness=1000.0,
            )
            self.assertTrue(finite)
            self.assertEqual(len(completed), 2)
            self.assertTrue(torch.isfinite(losses).all())
            self.assertIn("dat_eff", batch.last_dat_stats)
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            optim.step(grads, 2)
            if step == 2:
                self.assertIsNotNone(optim._graph)
                captured_graph = optim._graph
            elif step > 2:
                self.assertIs(optim._graph, captured_graph)
            for idx, res in completed:
                episodes[idx].solver.accept(episodes[idx].state, res)

        # Pretrained 2-level Multigrid checkpoint runs fused CUDA Graph inference under ipc_cloth + DAT.
        mg_ckpt = load_checkpoint(_REPO_ROOT / "checkpoints" / "2026-12-09-multigrid.pt")
        mg_net = build_optimizer(**mg_ckpt["config"]["network"]).to(self.device).eval()
        mg_net.load_state_dict(mg_ckpt["network"])
        mg_solver = Solver(model, mg_net, body_faces, config=SolverConfig(iterations=5, dat=True, cuda_graph=True))
        self.assertIsNotNone(fused_backend(mg_net, mg_solver.graph))
        st = State(rest.clone(), torch.zeros_like(rest))
        ctrl = Control(body_verts.clone(), body_verts.clone(), rest[mg_solver.pin_indices].clone())
        terms = mg_solver.step(st, ctrl, compute_energy=True)
        self.assertTrue(torch.isfinite(st.positions).all())
        self.assertTrue(all(math.isfinite(v) for v in terms.values()))


if __name__ == "__main__":
    unittest.main()
