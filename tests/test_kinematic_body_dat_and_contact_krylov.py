"""Unit tests for O(3)-equivariant kinematic-yield BodyDAT and contact-gated Krylov/V2 stability.

Run locally with ``.venv/bin/pytest -q tests/test_kinematic_body_dat_and_contact_krylov.py`` or on CUDA with
``python -m unittest -v tests/test_kinematic_body_dat_and_contact_krylov.py``.
"""
from __future__ import annotations

import math
import unittest

import torch

from nedo.collision.joint import BodyDAT, JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from nedo.nn import build_graph, build_optimizer
from nedo.nn.fused import FusedMultigridOptimizer


def _single_tri_cloth(device: torch.device, *, pinned: bool = False):
    """Create a 2-triangle square cloth patch in the y=0 plane (4 vertices, 2 faces)."""
    rest = torch.tensor(
        [
            [-0.05, 0.0, -0.05],
            [0.05, 0.0, -0.05],
            [0.05, 0.0, 0.05],
            [-0.05, 0.0, 0.05],
        ],
        dtype=torch.float32,
        device=device,
    )
    faces = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.int64, device=device)
    pin_mask = torch.full((4,), pinned, dtype=torch.bool, device=device)
    model = ModelBuilder(rest, faces, pinned=pin_mask).build(Material(), PhysicsConfig())
    return model


def _pyramid_tip(apex_y: float, base_y: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a small closed 4-vertex tetrahedron rigid body with sharp apex at (0, apex_y, 0)."""
    verts = torch.tensor(
        [
            [0.0, apex_y, 0.0],
            [-0.01, base_y, -0.01],
            [0.01, base_y, -0.01],
            [0.0, base_y, 0.01],
        ],
        dtype=torch.float32,
        device=device,
    )
    faces = torch.tensor(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 1],
            [1, 3, 2],
        ],
        dtype=torch.int64,
        device=device,
    )
    return verts, faces


def _random_so3(seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn((3, 3), generator=gen, dtype=torch.float64))
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs[None, :]
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(device=device, dtype=torch.float32)


def _planar_grid_mesh(n_side: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 0.2, n_side, device=device),
        torch.linspace(0.0, 0.2, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, torch.zeros_like(xs), ys), dim=-1).reshape(-1, 3)
    idx = torch.arange(n_side * n_side, device=device).reshape(n_side, n_side)
    v00, v11 = idx[:-1, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    undir = torch.cat(
        (
            torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1),
            torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1),
            torch.stack((v00, v11), dim=1),
        ),
        dim=0,
    )
    loops = torch.arange(len(rest), device=device).expand(2, -1)
    return rest, torch.cat((undir.T, undir.T.flip(0), loops), dim=1)


def _v2_sa_amg_network(device: torch.device):
    cfg = dict(
        width=128,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        offset_min=-5.0,
        offset_max=1.0,
        coarse_skip=True,
        interface_features=True,
        spectral_film=True,
        secant_momentum=True,
        hessian_frame=True,
        stiff_msg=True,
        rodrigues_coarse=True,
        conserve_momentum=True,
        geom_features=True,
        zero_dir_bias=True,
        krylov_dim=12,
        krylov_pre_residual=True,
        krylov_res_encoder=True,
        sa_amg_precond=True,
        sa_amg_nn_residual=0.0,
    )
    torch.manual_seed(42)
    net = build_optimizer(**cfg).to(device).eval()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if any(k in name for k in ("coarse_rot_head", "momentum_head", "coarse_update_head", "scale_head")):
                p.normal_(0.0, 0.05)
    return net


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton spatial hash detector")
class TestKinematicYieldBodyDAT(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_kinematic_yield_lifts_unrepelled_cloth_face_and_is_o3_equivariant(self):
        cloth = _single_tri_cloth(self.device, pinned=False)
        body, body_faces = _pyramid_tip(apex_y=-0.0005, base_y=-0.015, device=self.device)
        scfg = SolverConfig(query_radius=0.02, dat_gamma=0.85)
        bdat = BodyDAT(cloth, body, body_faces, scfg, JointBodyConfig(refresh_interval=1))

        # Cloth proposal stays fixed at y=0 (no body-vertex/cloth-face energy repulsion),
        # while the sharp rigid apex rises by +4 mm across y=0.
        cloth_cur = cloth.rest.clone()
        body_cur = body.clone()
        cloth_prop = cloth_cur.clone()
        body_prop = body_cur.clone()
        body_prop[:, 1] += 0.004

        x_out, b_out = bdat.project(cloth_cur, body_cur, cloth_prop, body_prop)

        # Rigid corner advances well past the original 0.5 mm clearance, and cloth yields above it with strict clearance.
        apex_y = float(b_out[0, 1].item())
        cloth_min_y = float(x_out[:, 1].min().item())
        self.assertGreater(apex_y, 0.0020, f"Rigid apex should advance past y=0, got {apex_y:.6f}")
        self.assertGreater(cloth_min_y, apex_y, f"Cloth must stay strictly above apex ({cloth_min_y:.6f} vs {apex_y:.6f})")

        # O(3) rotation equivariance check under a random 3D rotation R in SO(3).
        rot = _random_so3(123, self.device)
        cloth_r = ModelBuilder(
            cloth.rest @ rot.T, cloth.faces, pinned=cloth.pinned,
        ).build(Material(), PhysicsConfig())
        bdat_r = BodyDAT(cloth_r, body @ rot.T, body_faces, scfg, JointBodyConfig(refresh_interval=1))
        x_rot, b_rot = bdat_r.project(
            cloth_cur @ rot.T, body_cur @ rot.T, cloth_prop @ rot.T, body_prop @ rot.T,
        )
        x_err = float((x_rot - x_out @ rot.T).abs().max().item())
        b_err = float((b_rot - b_out @ rot.T).abs().max().item())
        self.assertLess(x_err, 5e-5, f"Cloth kinematic-yield DAT broke O(3) equivariance: err={x_err:.3e}")
        self.assertLess(b_err, 5e-5, f"Body kinematic-yield DAT broke O(3) equivariance: err={b_err:.3e}")

        # Pinned cloth vertices must never be moved by kinematic push.
        cloth_pin = _single_tri_cloth(self.device, pinned=True)
        bdat_p = BodyDAT(cloth_pin, body, body_faces, scfg, JointBodyConfig(refresh_interval=1))
        x_pin, b_pin = bdat_p.project(cloth_cur, body_cur, cloth_prop, body_prop)
        self.assertEqual(float((x_pin - cloth_cur).abs().max().item()), 0.0)
        self.assertLess(float(b_pin[0, 1].item()), 0.0, "Rigid body must stop before pinned cloth plane")

    def test_symmetric_bilateral_jam_cancels_kinematic_push(self):
        cloth = _single_tri_cloth(self.device, pinned=False)
        bot_v, bot_f = _pyramid_tip(apex_y=-0.0005, base_y=-0.015, device=self.device)
        top_v, top_f = _pyramid_tip(apex_y=+0.0005, base_y=+0.015, device=self.device)
        body = torch.cat((bot_v, top_v), dim=0)
        body_faces = torch.cat((bot_f, top_f + len(bot_v)), dim=0)
        scfg = SolverConfig(query_radius=0.02, dat_gamma=0.85)
        bdat = BodyDAT(cloth, body, body_faces, scfg, JointBodyConfig(refresh_interval=1))

        cloth_cur = cloth.rest.clone()
        body_cur = body.clone()
        body_prop = body_cur.clone()
        body_prop[: len(bot_v), 1] += 0.003
        body_prop[len(bot_v) :, 1] -= 0.003

        x_out, b_out = bdat.project(cloth_cur, body_cur, cloth_cur.clone(), body_prop)
        # Opposing kinematic pushes cancel symmetrically; cloth stays centered and plates do not cross y=0.
        self.assertLess(float(x_out[:, 1].abs().max().item()), 1e-5)
        self.assertLess(float(b_out[0, 1].item()), 0.0)
        self.assertGreater(float(b_out[len(bot_v), 1].item()), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton parity test")
class TestContactStabilityTriadCUDA(unittest.TestCase):
    def test_contact_gated_suppression_trust_cap_and_eager_fused_parity(self):
        dev = torch.device("cuda:0")
        rest, edge_index = _planar_grid_mesh(5, dev)
        n = rest.shape[0]
        pinned = torch.zeros(n, dtype=torch.bool, device=dev)
        pinned[0] = True
        inertia = torch.full((n,), 1.0, dtype=torch.float32, device=dev)

        # Planar elastic Hessian: strong in-plane (x, z), near-zero normal (y).
        h_smooth = torch.zeros((n, 6), dtype=torch.float32, device=dev)
        h_smooth[:, 0] = 200.0 + inertia
        h_smooth[:, 1] = 1.0 + inertia
        h_smooth[:, 2] = 200.0 + inertia

        # Planar normal IPC contact barrier spike (large normal y stiffness).
        h_contact = h_smooth.clone()
        h_contact[:, 1] = 50000.0 + inertia

        net = _v2_sa_amg_network(dev)
        graph = build_graph(
            edge_index,
            n,
            multigrid=True,
            coarse_levels=2,
            coarsen_mode="stiffness_twin_amg",
            vertex_stiffness=torch.full((n,), 135.0, dtype=torch.float32, device=dev),
        )
        fused = FusedMultigridOptimizer(net, graph, n, dtype=torch.float32)

        torch.manual_seed(7)
        h_e = net.initial_history(rest[None])
        h_f = net.initial_history(rest[None])
        x_pos = rest[None].clone()

        # 1. Smooth non-contact steps: contact_cooldown stays 0 and eager == fused.
        for step in range(3):
            g = torch.randn((1, n, 3), device=dev) * 0.5
            g[:, 0] = 0.0
            with torch.no_grad():
                u_e, h_e = net(
                    gradient=g, history=h_e, pinned=pinned, graph=graph,
                    hessian6=h_smooth, inertia_diag=inertia, positions=x_pos,
                )
                u_f, h_f = fused(
                    gradient=g, history=h_f, pinned=pinned, graph=graph,
                    hessian6=h_smooth, inertia_diag=inertia, positions=x_pos,
                )
            cd_e = net._sa_amg_cache.peek_contact_cooldown(graph, n, dev)
            assert cd_e is not None and fused._v2 is not None and fused._v2._sa_bufs is not None
            self.assertEqual(int(cd_e.item()), 0)
            self.assertEqual(int(fused._v2._sa_bufs.contact_cooldown.item()), 0)
            self.assertLess(
                float((u_e - u_f).abs().max().item()),
                2e-4,
                f"Smooth step {step} eager/fused mismatch",
            )

        # 2. Contact-active steps + forced barrier-slam backtrack: verify latch, trust cap, -ln(4) damp, and parity.
        g_base = torch.randn((1, n, 3), device=dev) * 5.0
        g_base[:, 0] = 0.0
        for step in range(4):
            # Step 2 reverses & amplifies gradient along last_update to trigger did_bt_krylov under contact.
            if step == 2:
                g = g_base + 12.0 * h_e.last_update / h_e.last_update.norm().clamp_min(1e-6) * g_base.norm()
            else:
                g = g_base * (1.0 + 0.1 * step)
            g[:, 0] = 0.0
            ls_before_e = h_e.log_scale.clone()
            with torch.no_grad():
                u_e, h_e = net(
                    gradient=g, history=h_e, pinned=pinned, graph=graph,
                    hessian6=h_contact, inertia_diag=inertia, positions=x_pos,
                )
                u_f, h_f = fused(
                    gradient=g, history=h_f, pinned=pinned, graph=graph,
                    hessian6=h_contact, inertia_diag=inertia, positions=x_pos,
                )
            cd_e = net._sa_amg_cache.peek_contact_cooldown(graph, n, dev)
            assert cd_e is not None and fused._v2 is not None and fused._v2._sa_bufs is not None
            self.assertEqual(int(cd_e.item()), 60)
            self.assertEqual(int(fused._v2._sa_bufs.contact_cooldown.item()), 60)
            u_err = float((u_e - u_f).abs().max().item())
            ls_err = float((h_e.log_scale - h_f.log_scale).abs().max().item())
            self.assertLess(u_err, 5e-4, f"Contact step {step} update eager/fused mismatch: {u_err:.3e}")
            self.assertLess(ls_err, 5e-4, f"Contact step {step} log_scale eager/fused mismatch: {ls_err:.3e}")
            if step == 2:
                # Confirm 4x backtrack log_scale damping (-ln 4) engaged under contact.
                expected_ls = (ls_before_e - math.log(4.0)).clamp(min=-20.0, max=0.0)
                self.assertLess(float((h_e.log_scale - expected_ls).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
