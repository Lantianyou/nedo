"""Parity & regression tests for GPU Warp RigidConsistentDAT, Warp UnifiedSurfaceIPC, and batched ABDSystem."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from nedo.bench_hoi.scenes_stories import (
    build_story_dex_hand_inhand_reorient,
    build_story_soft_fingers_cloth_fold,
)
from nedo.collision.dat import RigidConsistentDAT, _project_halfspaces_pgs
from nedo.collision.rigid_dat_kernels import project_halfspaces_pgs_np
from nedo.nn.dynamic_contact_amg import extract_surface_ipc_contact_pack


@pytest.mark.cpu
def test_nnls_6dof_halfspace_projection_matches_pgs_cpu() -> None:
    """Pure-NumPy dual NNLS 6-DOF contact-pivot QP matches reference PyTorch PGS to ~1e-12."""
    rng = np.random.default_rng(12345)
    for m in (1, 3, 12, 40):
        xi_0 = rng.normal(size=(6,))
        normals_a = rng.normal(size=(m, 6))
        # Include near-duplicate and near-antiparallel rows to stress active-set polish
        if m >= 6:
            normals_a[1] = normals_a[0] + 1e-8 * rng.normal(size=(6,))
            normals_a[2] = -normals_a[0] + 0.05 * rng.normal(size=(6,))
        rho = 0.08
        ref = _project_halfspaces_pgs(
            torch.from_numpy(xi_0), torch.from_numpy(normals_a), rho
        ).numpy()
        fast = project_halfspaces_pgs_np(xi_0, normals_a, rho)
        assert np.allclose(fast, ref, atol=1e-10, rtol=1e-10), (
            f"6-DOF QP mismatch (m={m}): max_diff={np.max(np.abs(fast - ref)):.3e}"
        )


@pytest.mark.cpu
def test_abd_batched_joints_and_energy_only_exact_parity_cpu() -> None:
    """Batched RevoluteJoint + JointLimit + JointPDServo and need_grad=False match unbatched ABD to <=1e-12."""
    prob = build_story_dex_hand_inhand_reorient(device=torch.device("cpu"))
    sys = prob.system
    assert sys._abd_f64 is not None
    abd = sys._abd_f64
    sl = sys.slices["abd"].sl

    x0 = prob.initial_positions[sl].double()
    ctrl = prob.control_at(5)
    prob.prepare_step(prob.initial_positions, None, ctrl)
    torch.manual_seed(7)
    q = x0 + 0.004 * torch.randn_like(x0)
    inertial = x0 + 0.002 * torch.randn_like(x0)

    # Evaluate with batched path
    res_batched = abd.energy_grad_hess(q, inertial, need_grad=True, need_hess=True, spd_eps=1e-6)
    res_e_only = abd.energy_grad_hess(q, inertial, need_grad=False, need_hess=False, spd_eps=1e-6)

    # Evaluate unbatched reference by disabling batching cleanly
    abd._batched_joints = {"rev": None, "lim": None, "srv": None, "other": abd.joints}
    abd._batched_joints_key = (q.dtype, q.device)
    res_ref = abd.energy_grad_hess(q, inertial, need_grad=True, need_hess=True, spd_eps=1e-6)
    abd._batched_joints = None
    abd._batched_joints_key = None

    e_rel = abs(float(res_batched.energy - res_ref.energy)) / max(abs(float(res_ref.energy)), 1e-12)
    eo_rel = abs(float(res_e_only.energy - res_ref.energy)) / max(abs(float(res_ref.energy)), 1e-12)
    g_rel = float((res_batched.grad - res_ref.grad).norm() / res_ref.grad.norm().clamp_min(1e-12))
    assert res_batched.hess6 is not None and res_ref.hess6 is not None
    h_rel = float((res_batched.hess6 - res_ref.hess6).norm() / res_ref.hess6.norm().clamp_min(1e-12))

    assert e_rel < 1e-12, f"batched ABD energy mismatch: {e_rel:.3e}"
    assert eo_rel < 1e-12, f"ABD energy-only mismatch: {eo_rel:.3e}"
    assert g_rel < 1e-12, f"batched ABD grad mismatch: {g_rel:.3e}"
    assert h_rel < 1e-12, f"batched ABD hess6 mismatch: {h_rel:.3e}"


@pytest.mark.cuda
def test_warp_rigid_dat_and_surface_ipc_parity_cuda() -> None:
    """GPU Warp RigidConsistentDAT & UnifiedSurfaceIPC match PyTorch float64 references within <= 1e-6."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda:0")
    prob = build_story_soft_fingers_cloth_fold(device=dev)
    sys = prob.system
    ipc = sys.surface_ipc_engine
    dat_wp = sys.rigid_dat
    assert ipc is not None and dat_wp is not None

    x0 = prob.initial_positions.clone()
    torch.manual_seed(11)
    x_pert = x0 + 0.0012 * torch.randn_like(x0)

    # 1. RigidConsistentDAT parity (Pass 1 + 6-DOF re-projection)
    dat_ref = RigidConsistentDAT(
        ipc,
        abd_extents=dat_wp.abd_extents,
        pinned=dat_wp.pinned,
        query_radius=dat_wp.query_radius,
        gamma=dat_wp.gamma,
        max_reproject_passes=dat_wp.max_reproject_passes,
        max_substep_angle=dat_wp.max_substep_angle,
        enable_reprojection=dat_wp.enable_reprojection,
        use_warp=False,
    )
    r_wp = dat_wp.project(x_pert, x0)
    r_ref = dat_ref.project(x_pert, x0)
    assert float((r_wp.body_fractions - r_ref.body_fractions).abs().max().item()) < 1e-6
    assert float((r_wp.positions - r_ref.positions).abs().max().item()) < 1e-6
    assert sys.count_surface_intersections(r_wp.positions) == 0

    # 2. UnifiedSurfaceIPC parity (float64 & float32, energy_only, ContactPack cache)
    x64 = r_wp.positions.double()
    xp64 = x0.double()

    ipc.use_warp = False
    ipc._lag_cache_x64 = None
    ipc._last_cp_cache = None
    ct_ref = ipc.eval_all(x64, xp64, need_grad=True, need_hess=True, project_spd=True)
    cp_ref = extract_surface_ipc_contact_pack(ipc, x64, xp64, abd_contact_h12=ct_ref.abd_hess12)

    ipc.use_warp = True
    ipc._lag_cache_x64 = None
    ipc._last_cp_cache = None
    ct_wp64 = ipc.eval_all(x64, xp64, need_grad=True, need_hess=True, project_spd=True)
    ct_wpe = ipc.eval_all(x64, xp64, need_grad=False, need_hess=False)
    cp_wp = extract_surface_ipc_contact_pack(ipc, x64, xp64, abd_contact_h12=ct_wp64.abd_hess12)
    ct_wp32 = ipc.eval_all(x64.float(), xp64.float(), need_grad=True, need_hess=True, project_spd=True)

    assert ct_wp64.active_vt_count == ct_ref.active_vt_count
    assert ct_wp64.active_ee_count == ct_ref.active_ee_count
    assert abs(float(ct_wp64.energy - ct_ref.energy)) / max(abs(float(ct_ref.energy)), 1e-12) < 1e-10
    assert abs(float(ct_wpe.energy - ct_ref.energy)) / max(abs(float(ct_ref.energy)), 1e-12) < 1e-10
    assert ct_wp64.grad is not None and ct_ref.grad is not None
    assert float((ct_wp64.grad - ct_ref.grad).norm() / ct_ref.grad.norm().clamp_min(1e-12)) < 1e-10
    assert ct_wp64.hess6 is not None and ct_ref.hess6 is not None
    assert float((ct_wp64.hess6 - ct_ref.hess6).norm() / ct_ref.hess6.norm().clamp_min(1e-12)) < 1e-10
    assert ct_wp64.abd_hess12 is not None and ct_ref.abd_hess12 is not None
    assert float((ct_wp64.abd_hess12 - ct_ref.abd_hess12).norm() / ct_ref.abd_hess12.norm().clamp_min(1e-12)) < 1e-10

    # float32 fast-path parity
    assert abs(float(ct_wp32.energy.double() - ct_ref.energy)) / max(abs(float(ct_ref.energy)), 1e-12) < 1e-5
    assert ct_wp32.grad is not None and ct_wp32.hess6 is not None
    assert float((ct_wp32.grad.double() - ct_ref.grad).norm() / ct_ref.grad.norm().clamp_min(1e-12)) < 1e-5
    assert float((ct_wp32.hess6.double() - ct_ref.hess6).norm() / ct_ref.hess6.norm().clamp_min(1e-12)) < 5e-5

    # ContactPack quadratic form parity (ensures cache hit produces identical operator!)
    torch.manual_seed(99)
    rv = torch.randn((prob.num_nodes, 3), dtype=torch.float64, device=dev)

    def _cp_quad(pack) -> float:
        if pack.stencil_nodes.shape[0] == 0:
            return 0.0
        dv = (pack.stencil_weights.unsqueeze(-1) * rv[pack.stencil_nodes]).sum(dim=1)
        return float((dv * torch.bmm(pack.stencil_k33, dv.unsqueeze(-1)).squeeze(-1)).sum().item())

    q_ref = _cp_quad(cp_ref)
    q_wp = _cp_quad(cp_wp)
    assert abs(q_wp - q_ref) / max(abs(q_ref), 1e-12) < 1e-6
