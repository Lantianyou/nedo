"""Unit tests for PROB-008 procedural HOI rigid-deformable & joint-PD curriculum generator."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from nedo.data.hoi import (
    HOI_MU_RANGE,
    HOI_REGIMES,
    HOI_TRAIN_SEED_DOMAIN,
    HOICurriculumSampler,
    HOISample,
    eval_hoi_system,
)
from nedo.energy.tet_hessian import tet_deformation_det
from nedo.physics.abd import unpack_sym3x3

REPO_ROOT = Path(__file__).resolve().parents[1]
HOI_SOURCE_PATH = REPO_ROOT / "src" / "nedo" / "data" / "hoi.py"

# Disjointness guards from NEDO_HOI_SPEC.md L2/L3 guard sets
_OOD_TET_CELLS = frozenset({(8, 3, 3), (6, 3, 3), (6, 4, 4), (4, 3, 4)})
_OOD_CLOTH_LATTICES = frozenset({(21, 5), (5, 21), (12, 12), (10, 10), (16, 16)})
_GUARD_EXACT_MU = (0.08, 0.25, 0.50, 0.55, 0.60)


def test_hoi_zero_guard_leakage_static_imports() -> None:
    """Generator module must never import or reference locked eval/guard suites or guard scene IDs."""
    src = HOI_SOURCE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_modules = ("nedo.eval", "nedo.bench_v2", "nedo.bench_hoi")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for fm in forbidden_modules:
                    assert not alias.name.startswith(fm), f"Forbidden import {alias.name!r} in hoi.py"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for fm in forbidden_modules:
                assert not node.module.startswith(fm), f"Forbidden import-from {node.module!r} in hoi.py"
    for guard_scene in (
        "hoi_rigid_block_grasp_lift",
        "hoi_soft_pad_rigid_twist",
        "hoi_peg_in_hole_compliant",
        "hoi_canary_low_fric_slip",
        "hoi_dex_hand_inhand_reorient",
        "hoi_soft_hand_cloth_pinch_fold",
    ):
        assert guard_scene not in src, f"Hardcoded guard scene ID {guard_scene!r} found in hoi.py"


def test_hoi_32_random_samples_zero_penetration_and_wide_distribution() -> None:
    """48 randomized HOI samples across all 6 regimes have zero init pen, SPD Hessians, wide mu & no guard leakage."""
    sampler = HOICurriculumSampler(seed=202608, device="cpu", enable_rigid_dat=True)
    samples = [sampler.sample(i) for i in range(48)]

    regimes: set[str] = set()
    link_counts: set[int] = set()
    finger_counts: set[int] = set()
    joint_types: set[str] = set()
    mus: list[float] = []
    derived_seeds: set[int] = set()
    unique_extents: set[tuple[tuple[float, float, float], ...]] = set()
    rot_matrices: list[np.ndarray] = []
    tet_count = 0
    cloth_count = 0
    rigid_only_count = 0

    for idx, s in enumerate(samples):
        assert isinstance(s, HOISample)
        sys = s.system
        meta = s.meta
        x0 = sys.initial_positions

        # 1. Zero initial penetration
        n_inter = sys.count_surface_intersections(x0)
        assert n_inter == 0, f"Sample {idx} ({meta.regime}) had {n_inter} initial surface intersections"

        # 2. Finite energy, finite gradient, strictly SPD 3x3 Hessian blocks
        e0, g0, h0 = eval_hoi_system(sys, x0, x0, x0, need_energy=True, need_grad=True, need_hess=True)
        assert e0 is not None and bool(torch.isfinite(e0)), f"Sample {idx} non-finite energy"
        assert g0 is not None and bool(torch.isfinite(g0).all()), f"Sample {idx} non-finite gradient"
        assert h0 is not None and bool(torch.isfinite(h0).all()), f"Sample {idx} non-finite hess6"
        min_eig = float(torch.linalg.eigvalsh(unpack_sym3x3(h0)).min().item())
        assert min_eig > 0.0, f"Sample {idx} ({meta.regime}) non-SPD hess6 min_eig={min_eig}"

        # 3. Domain-separated seed & SO(3) rotation validity
        assert meta.seed_domain == HOI_TRAIN_SEED_DOMAIN
        assert meta.derived_seed > 100_000, "Derived training seed must stay disjoint from low guard seeds"
        derived_seeds.add(meta.derived_seed)

        q = meta.rot_so3
        assert q.shape == (3, 3)
        np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-6)
        assert abs(float(np.linalg.det(q)) - 1.0) < 1e-6
        assert float(np.linalg.norm(q - np.eye(3))) > 1e-3, f"Sample {idx} was not rotated in SO(3)"
        rot_matrices.append(q)

        # 4. Wide physical domain & parameter checks
        assert 2 <= meta.num_links <= 9, f"Sample {idx} num_links={meta.num_links} out of [2, 9]"
        assert meta.num_limits >= 1 and meta.num_servos >= 1
        assert all(v > 0.0 and np.isfinite(v) for v in meta.kp_values)
        assert all(v > 0.0 and np.isfinite(v) for v in meta.kd_values)
        assert all(v > 0.0 and np.isfinite(v) for v in meta.tau_max_values)
        assert HOI_MU_RANGE[0] <= meta.mu <= HOI_MU_RANGE[1]
        for g_mu in _GUARD_EXACT_MU:
            assert abs(meta.mu - g_mu) >= 5e-4, f"Sample {idx} mu={meta.mu} collided with guard mu={g_mu}"

        if sys.tet is not None:
            tet_count += 1
            assert meta.tet_youngs_modulus is not None and 2.0e3 <= meta.tet_youngs_modulus <= 8.0e4
            assert meta.tet_poisson_ratio is not None and 0.28 <= meta.tet_poisson_ratio <= 0.485
            assert meta.tet_cells is not None and meta.tet_cells not in _OOD_TET_CELLS
            tet_sl = sys.slices["tet"].sl
            det_f = tet_deformation_det(x0[tet_sl], sys.tet.tets, sys.tet.dm_inv)
            assert bool((det_f > 0.99).all().item()), f"Sample {idx} had deformed/inverted rest tet"
        else:
            rigid_only_count += 1

        if sys.cloth_model is not None:
            cloth_count += 1
            assert meta.has_cloth is True
            assert meta.cloth_layers == 2
            assert meta.cloth_lattice is not None and meta.cloth_lattice not in _OOD_CLOTH_LATTICES

        if meta.regime == "multi_finger_articulated_manip":
            assert meta.num_fingers in (2, 3)
            assert 4 <= meta.num_links <= 9
            finger_counts.add(meta.num_fingers)

        regimes.add(meta.regime)
        link_counts.add(meta.num_links)
        joint_types.update(meta.joint_types)
        mus.append(meta.mu)
        unique_extents.add(tuple((round(a, 5), round(b, 5), round(c, 5)) for a, b, c in meta.body_extents))

    # Aggregate distribution coverage assertions across all 48 samples
    assert len(derived_seeds) == 48
    assert len(unique_extents) == 48, "Procedural geometry must continuously randomize without hardcoded duplicates"
    assert regimes == set(HOI_REGIMES), f"Missing regimes: {set(HOI_REGIMES) - regimes}"
    assert {2, 3, 4}.issubset(link_counts), f"Missing baseline link counts {{2, 3, 4}} in {link_counts}"
    assert any(n >= 6 for n in link_counts), f"Expected multi-finger chains (>=6 DOF), got {link_counts}"
    assert finger_counts == {2, 3}, f"Expected 2- and 3-finger hands, got {finger_counts}"
    assert {"RevoluteJoint", "PrismaticJoint", "FixedJoint"}.issubset(joint_types), f"Got {joint_types}"
    assert tet_count >= 12 and rigid_only_count >= 8 and cloth_count >= 4

    # Bimodal wide friction coverage: both low-mu slip (<0.16) and high-mu grasp (>0.45)
    low_slip = [m for m in mus if m < 0.16]
    high_grasp = [m for m in mus if m > 0.45]
    assert len(low_slip) >= 6, f"Insufficient low-mu slip coverage: {low_slip}"
    assert len(high_grasp) >= 10, f"Insufficient high-mu grasp coverage: {high_grasp}"
    assert max(mus) - min(mus) >= 0.55, f"Friction span too narrow: [{min(mus):.3f}, {max(mus):.3f}]"

    # Pairwise distinct random SO(3) rotations
    for i in range(0, 48, 4):
        for j in range(i + 1, min(i + 4, 48)):
            assert float(np.linalg.norm(rot_matrices[i] - rot_matrices[j])) > 1e-2


@pytest.mark.parametrize("regime", HOI_REGIMES)
def test_hoi_so3_equivariance_all_regimes(regime: str) -> None:
    """Energy is SO(3)-invariant and gradient, 3x3 Hessian, and rigid DAT are SO(3)-equivariant."""
    rng = np.random.default_rng(777 + HOI_REGIMES.index(regime))
    a = rng.standard_normal((3, 3))
    q_np, r_np = np.linalg.qr(a)
    d = np.sign(np.diag(r_np))
    d[d == 0.0] = 1.0
    q_np = q_np * d[None, :]
    if np.linalg.det(q_np) < 0.0:
        q_np[:, 0] *= -1.0
    q_t = torch.as_tensor(q_np, dtype=torch.float32)

    sampler = HOICurriculumSampler(seed=9191, device="cpu", enable_rigid_dat=True)
    s0 = sampler.sample(5, regime_override=regime, rotation_override=np.eye(3), gravity_override=0.0)
    s1 = sampler.sample(5, regime_override=regime, rotation_override=q_np, gravity_override=0.0)

    # Advance PD servo targets symmetrically so PD + limits + contact are active
    s0.step_servo_prev(s0.system.initial_positions)
    s1.step_servo_prev(s1.system.initial_positions)
    s0.update_targets(0.25)
    s1.update_targets(0.25)

    x0 = s0.system.initial_positions
    x1 = s1.system.initial_positions
    torch.testing.assert_close(x1, x0 @ q_t.T, atol=1e-5, rtol=1e-5)

    # Small random perturbation on free nodes
    g_gen = torch.Generator().manual_seed(1234)
    dx = 2.0e-3 * torch.randn(x0.shape, generator=g_gen, dtype=torch.float32)
    dx[s0.system.pinned] = 0.0
    x0_p = x0 + dx
    x1_p = x1 + dx @ q_t.T

    e0, g0, h0 = eval_hoi_system(s0.system, x0_p, x0, x0, need_energy=True, need_grad=True, need_hess=True)
    e1, g1, h1 = eval_hoi_system(s1.system, x1_p, x1, x1, need_energy=True, need_grad=True, need_hess=True)
    assert e0 is not None and e1 is not None and g0 is not None and g1 is not None and h0 is not None and h1 is not None

    e_rel = float((e1 - e0).abs().item()) / max(float(e0.abs().item()), 1.0)
    assert e_rel < 5e-4, f"{regime}: SO(3) energy invariance error {e_rel:.3e}"

    g_err = float((g1 - g0 @ q_t.T).norm().item()) / max(float(g0.norm().item()), 1.0)
    assert g_err < 5e-4, f"{regime}: SO(3) gradient equivariance error {g_err:.3e}"

    h0_mat = unpack_sym3x3(h0)
    h1_mat = unpack_sym3x3(h1)
    h0_rot = q_t.unsqueeze(0) @ h0_mat @ q_t.T.unsqueeze(0)
    h_err = float((h1_mat - h0_rot).norm().item()) / max(float(h0_mat.norm().item()), 1.0)
    assert h_err < 5e-4, f"{regime}: SO(3) hess6 equivariance error {h_err:.3e}"

    # Verify RigidConsistentDAT preserves zero surface intersections in both frames
    dat0 = s0.system.project_dat(x0_p, x0).positions
    dat1 = s1.system.project_dat(x1_p, x1).positions
    assert s0.system.count_surface_intersections(dat0) == 0
    assert s1.system.count_surface_intersections(dat1) == 0


@pytest.mark.cuda
def test_hoi_eval_cpu_vs_cuda_warp_parity() -> None:
    """Verify CPU Tet & Cloth fallback matches canonical CUDA CoupledSystem.eval_all across regimes."""
    dev = torch.device("cuda")
    for reg in ("soft_pad_gripper_manip", "multi_finger_articulated_manip", "soft_finger_cloth_pinch_release"):
        s_cpu = HOICurriculumSampler(seed=4242, device="cpu").sample(0, regime_override=reg)
        s_gpu = HOICurriculumSampler(seed=4242, device=dev).sample(0, regime_override=reg)
        e_c, g_c, h_c = eval_hoi_system(
            s_cpu.system, s_cpu.system.initial_positions, s_cpu.system.initial_positions, s_cpu.system.initial_positions,
        )
        e_g, g_g, h_g = s_gpu.system.eval_all(
            s_gpu.system.initial_positions, s_gpu.system.initial_positions, s_gpu.system.initial_positions,
        )
        assert e_c is not None and e_g is not None and g_c is not None and g_g is not None and h_c is not None and h_g is not None
        torch.testing.assert_close(e_c, e_g.cpu(), atol=1e-4, rtol=1e-4)
        g_rel = float((g_c - g_g.cpu()).norm().item()) / max(float(g_g.cpu().norm().item()), 1.0)
        assert g_rel < 1e-3, f"{reg}: CPU vs CUDA grad relative norm mismatch: {g_rel:.3e}"
        torch.testing.assert_close(g_c, g_g.cpu(), atol=5e-3, rtol=1e-4)
        h_rel = float((h_c - h_g.cpu()).norm().item()) / max(float(h_g.cpu().norm().item()), 1.0)
        assert h_rel < 1e-5, f"{reg}: CPU vs CUDA hess6 relative norm mismatch: {h_rel:.3e}"
        if "tet" in s_cpu.system.slices:
            tet_sl = s_cpu.system.slices["tet"].sl
            torch.testing.assert_close(h_c[tet_sl], h_g.cpu()[tet_sl], atol=1e-2, rtol=1e-4)
        if "cloth" in s_cpu.system.slices:
            cl_sl = s_cpu.system.slices["cloth"].sl
            torch.testing.assert_close(h_c[cl_sl], h_g.cpu()[cl_sl], atol=1e-2, rtol=1e-4)


def test_hoi_soft_finger_cloth_covers_articulated_revolute_and_prismatic() -> None:
    """soft_finger_cloth_pinch_release generates both 5-body articulated RevoluteJoint and 3-body prismatic variants
    spanning compact and medium-res asymmetric double-layer cloth lattices."""
    sampler = HOICurriculumSampler(seed=202806, device="cpu", enable_rigid_dat=True)
    saw_articulated = False
    saw_prismatic = False
    saw_med_res = False
    for idx in range(20):
        s = sampler.sample(idx, regime_override="soft_finger_cloth_pinch_release")
        sys = s.system
        assert sys.count_surface_intersections(sys.initial_positions) == 0
        assert sys.cloth_model is not None and sys.tet is not None and sys.abd is not None
        assert s.meta.cloth_layers == 2
        assert s.meta.cloth_lattice is not None and s.meta.cloth_lattice not in _OOD_CLOTH_LATTICES
        if s.meta.cloth_lattice[0] * s.meta.cloth_lattice[1] >= 56:
            saw_med_res = True
        e0, g0, h0 = eval_hoi_system(sys, sys.initial_positions, sys.initial_positions, sys.initial_positions)
        assert e0 is not None and bool(torch.isfinite(e0))
        assert g0 is not None and bool(torch.isfinite(g0).all())
        assert h0 is not None and float(torch.linalg.eigvalsh(unpack_sym3x3(h0)).min().item()) > 0.0
        if "RevoluteJoint" in s.meta.joint_types:
            saw_articulated = True
            assert s.meta.num_links == 5
            assert s.meta.joint_types.count("RevoluteJoint") == 4
            assert len(s.target_schedule(0.15)) == 5
        else:
            saw_prismatic = True
            assert s.meta.num_links == 3
            assert len(s.target_schedule(0.15)) == 3
    assert saw_articulated and saw_prismatic, "Expected both articulated revolute and prismatic cloth-pinch variants"
    assert saw_med_res, "Expected medium-resolution asymmetric double-layer cloth lattice coverage (>=56 verts/layer)"
