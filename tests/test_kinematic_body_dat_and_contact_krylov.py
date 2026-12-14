"""Unit tests for O(3)-equivariant kinematic-yield BodyDAT.

Run on CUDA with ``.venv/bin/pytest -q tests/test_kinematic_body_dat_and_contact_krylov.py``.
"""
from __future__ import annotations

import unittest

import pytest
import torch

from nedo.collision.joint import BodyDAT, JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder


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


@pytest.mark.cuda
class TestKinematicYieldBodyDAT(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")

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


if __name__ == "__main__":
    unittest.main()
