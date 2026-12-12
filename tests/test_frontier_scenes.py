"""Unit and GPU verification tests for `nedo.frontier_scenes` (Wave-3 + Tier-4 60Hz Suite)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nedo.bench_v2.manifest import ALL_SCENE_MANIFESTS, SceneManifest
from nedo.bench_v2.reference import assert_energy_contract_compatible, load_or_build_reference
from nedo.bench_v2.solvers import BlockJacobiPCGSolver, LearnedNeDOSolver
from nedo.frontier_scenes.manifest import (
    ALL_FRONTIER_MANIFESTS,
    ALL_FRONTIER_SCENE_IDS,
    FRAME_BUDGET_60HZ_MS,
    TIER4_SCENE_IDS,
    TIER4_SCENE_MANIFESTS,
    WAVE3_SCENE_IDS,
    WAVE3_SCENE_MANIFESTS,
    FrontierSceneManifest,
    export_frontier_manifests,
    get_frontier_manifest,
    list_frontier_manifests,
    load_frontier_manifest,
)
from nedo.frontier_scenes.runner import (
    Tier4SolverMetrics,
    build_dry_run_plan,
    build_frontier_scene,
    evaluate_tier4_scene,
    render_frontier_markdown,
    run_frontier_benchmark,
)
from nedo.frontier_scenes.tier4_scale import build_tier4_scene
from nedo.frontier_scenes.wave3_frontier import (
    _make_cloth_sleeve_tube_np,
    _make_watertight_cylinder_np,
    build_wave3_scene,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# CPU-Only Fast Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_frontier_manifests_deterministic_hashes_and_roundtrip(tmp_path: Path) -> None:
    assert len(TIER4_SCENE_IDS) == 3
    assert len(TIER4_SCENE_MANIFESTS) == 3
    assert len(WAVE3_SCENE_IDS) == 6
    assert len(WAVE3_SCENE_MANIFESTS) == 6
    assert len(ALL_FRONTIER_SCENE_IDS) == 9
    assert len(ALL_FRONTIER_MANIFESTS) == 9

    # Strict non-pollution of bench_v2 catalog
    assert len(ALL_SCENE_MANIFESTS) == 31
    assert set(ALL_FRONTIER_SCENE_IDS).isdisjoint(set(ALL_SCENE_MANIFESTS.keys()))

    seen_hashes: set[str] = set()
    for sid in ALL_FRONTIER_SCENE_IDS:
        m = get_frontier_manifest(sid)
        assert isinstance(m, SceneManifest)
        assert isinstance(m, FrontierSceneManifest)
        assert m.implemented is True
        h1 = m.spec_sha256()
        h2 = get_frontier_manifest(sid).spec_sha256()
        assert h1 == h2 and len(h1) == 64
        assert h1 not in seen_hashes
        seen_hashes.add(h1)

    for m in list_frontier_manifests(suite="tier4"):
        assert m.tier == 4
        assert m.suite == "tier4"
        assert m.target_frame_budget_ms == pytest.approx(FRAME_BUDGET_60HZ_MS)
    for m in list_frontier_manifests(suite="wave3"):
        assert m.tier == 3
        assert m.suite == "wave3"

    written = export_frontier_manifests(tmp_path / "manifests", suite="all")
    assert len(written) == 9
    reloaded = load_frontier_manifest(tmp_path / "manifests" / "tier4_cloth_76k_60hz.json")
    assert reloaded.spec_sha256() == get_frontier_manifest("tier4_cloth_76k_60hz").spec_sha256()

    with pytest.raises(ValueError):
        FrontierSceneManifest(
            scene_id="bad_tier",
            tier=5,
            suite="tier4",
            group="tier4_scale",
            stress_axes=("conditioning",),
            seed=1,
            dt=1.0 / 60.0,
            num_frames=5,
            energy_contract="coupled_smooth",
            dat_enabled=False,
            mesh_params={},
            material_params={},
            kinematic_fn="none",
            snapshot_frames=(0,),
        )
    with pytest.raises(ValueError):
        FrontierSceneManifest(
            scene_id="bad_ipc",
            tier=3,
            suite="wave3",
            group="frontier_contact",
            stress_axes=("contact_codim",),
            seed=1,
            dt=1.0 / 60.0,
            num_frames=5,
            energy_contract="ipc",
            dat_enabled=False,
            mesh_params={},
            material_params={},
            kinematic_fn="none",
            snapshot_frames=(0,),
        )


@pytest.mark.cpu
def test_frontier_geometry_primitives_watertight_and_outward() -> None:
    for axis in (0, 1, 2):
        verts, faces = _make_watertight_cylinder_np(0.04, 0.20, axis=axis, n_theta=16, n_axial=6)
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        vol = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)
        assert vol > 0.0, f"axis={axis} cylinder must have positive outward volume, got {vol}"
        # Check watertightness: every directed edge (u, v) has an opposite edge (v, u)
        dir_edges: dict[tuple[int, int], int] = {}
        for a, b, c in faces:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                dir_edges[(u, v)] = dir_edges.get((u, v), 0) + 1
        assert all(cnt == 1 for cnt in dir_edges.values())
        assert all((v, u) in dir_edges for (u, v) in dir_edges)

    sv, sf = _make_cloth_sleeve_tube_np(0.044, -0.10, 0.04, n_theta=12, n_axial=6)
    assert sv.shape == (72, 3)
    assert sf.shape == (120, 3)
    radii = np.sqrt(sv[:, 1] ** 2 + sv[:, 2] ** 2)
    assert np.allclose(radii, 0.044, atol=1e-12)


@pytest.mark.cpu
def test_tier4_cable_bundle_cpu_scale_smoke_and_f32_f64_parity() -> None:
    """Pure CPU smoke test verifying scaling, f32/f64 parity, and Tier-4 latency metrics."""
    p_small = build_tier4_scene("tier4_cable_bundle_10k", device="cpu", scale=0.01)
    p_med = build_tier4_scene("tier4_cable_bundle_10k", device="cpu", scale=0.04)
    assert p_med.num_nodes > p_small.num_nodes >= 32
    assert p_small.manifest.spec_sha256() != p_med.manifest.spec_sha256()
    assert p_small.manifest.spec_sha256() == build_tier4_scene("tier4_cable_bundle_10k", device="cpu", scale=0.01).manifest.spec_sha256()

    x = p_small.initial_positions.clone()
    v = p_small.initial_velocity.clone()
    ctrl = p_small.control_at(0)
    inertial = p_small.predict(x, v, ctrl)
    ctx = p_small.prepare_step(x, None, ctrl)

    gen = torch.Generator(device="cpu").manual_seed(7)
    x_pert = x + 1e-4 * torch.randn(x.shape, generator=gen, dtype=torch.float32)
    x_pert[p_small.pinned] = x[p_small.pinned]

    e32, g32, h32 = p_small.eval_f32(x_pert, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
    e64, g64, _ = p_small.eval_f64(x_pert, inertial, x, ctx, need_grad=True, need_hess_diag=False)
    assert e32 is not None and g32 is not None and h32 is not None and g64 is not None

    free = ~p_small.pinned
    rel_e = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1e-6)
    g_diff = float((g32[free].double() - g64[free]).norm().item()) / max(float(g64[free].norm().item()), 1e-6)
    assert rel_e < 1e-3, f"CPU f32/f64 energy mismatch: {rel_e:.3e}"
    assert g_diff < 2e-2, f"CPU f32/f64 grad mismatch: {g_diff:.3e}"

    metrics = evaluate_tier4_scene(
        p_small,
        BlockJacobiPCGSolver(),
        K=6,
        warmup_steps=1,
        measure_steps=3,
    )
    assert not metrics.exploded
    assert metrics.nan_steps == 0
    assert metrics.steps_measured == 3
    assert math.isfinite(metrics.step_wall_ms_p50) and metrics.step_wall_ms_p50 > 0.0
    assert math.isfinite(metrics.ms_per_iter) and metrics.ms_per_iter > 0.0
    assert metrics.precond_grad_ratio_median < 1.0


@pytest.mark.cpu
def test_frontier_cli_dry_run_and_markdown_rendering(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_dry"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "frontier_bench.py"),
        "--suite",
        "all",
        "--ckpt",
        "checkpoints/2026-12-10-foundation-v2-w128.pt",
        "--name",
        "v2_candidate",
        "--include-original-nedo",
        "--compare-classical",
        "--device",
        "cpu",
        "--tier4-scale",
        "0.05",
        "--dry-run",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI dry-run failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    plan_file = out_dir / "frontier_dry_run_plan.json"
    assert plan_file.exists()
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert len(plan["tier4_scenes"]) == 3
    assert len(plan["wave3_scenes"]) == 6
    assert "v2_candidate" in plan["solvers"]
    assert "original_nedo_2026_12_05" in plan["solvers"]
    assert "baseline_block_jacobi_pcg" in plan["solvers"]
    assert "baseline_damped_newton_ccd" in plan["solvers"]

    # Direct dry-run plan + Markdown rendering smoke
    plan2 = build_dry_run_plan(suite="wave3", compare_classical=True)
    assert len(plan2["tier4_scenes"]) == 0
    assert len(plan2["wave3_scenes"]) == 6

    m = Tier4SolverMetrics(
        scene_id="tier4_cloth_76k_60hz",
        solver_name="v2_candidate",
        is_learned=True,
        backend="fused_triton",
        num_nodes=76050,
        num_dofs=228150,
        scale=1.0,
        K=15,
        steps_measured=8,
        exploded=False,
        nan_steps=0,
        step_wall_ms_p50=12.4,
        step_wall_ms_p95=13.9,
        step_wall_ms_mean=12.6,
        ms_per_iter=0.83,
        budget_60hz_ms=FRAME_BUDGET_60HZ_MS,
        meets_60hz_p50=True,
        meets_60hz_p95=True,
        peak_mem_mb=512.0,
        precond_grad_init_mean=1.0,
        precond_grad_end_mean=1e-3,
        precond_grad_ratio_median=1e-3,
        energy_drop_mean=2.5,
        speedup_vs_pcg=4.2,
        speedup_vs_newton=18.5,
    )
    md = render_frontier_markdown(
        {
            "frontier_version": "frontier_v1.0",
            "git_sha": "deadbeef",
            "device": "cpu",
            "suite": "tier4",
            "K": 15,
            "tier4_scale": 1.0,
            "tier4": {"scene_ids": ["tier4_cloth_76k_60hz"], "results": {"tier4_cloth_76k_60hz": {"v2_candidate": m.to_dict()}}},
            "wave3": {"scene_ids": []},
        }
    )
    assert "tier4_cloth_76k_60hz" in md
    assert "76,050" in md
    assert "**PASS**" in md


# ---------------------------------------------------------------------------
# CUDA GPU Verification Tests (Full Warp / Triton / IPC / Coupled Parity)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp/Triton physics kernels require CUDA")
def test_tier4_all_scenes_downscaled_parity_and_full_vertex_counts() -> None:
    # Verify small-scale f32/f64 parity & solver smoke for all 3 Tier-4 scenes
    for sid in TIER4_SCENE_IDS:
        prob = build_tier4_scene(sid, device=DEVICE, scale=0.01)
        ctrl = prob.control_at(0)
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        inertial = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, None, ctrl)

        gen = torch.Generator(device=DEVICE).manual_seed(42)
        x_pert = x + 1e-4 * torch.randn(x.shape, generator=gen, device=DEVICE, dtype=torch.float32)
        if bool(prob.pinned.any()):
            x_pert[prob.pinned] = x[prob.pinned]

        e32, g32, h32 = prob.eval_f32(x_pert, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
        e64, g64, _ = prob.eval_f64(x_pert, inertial, x, ctx, need_grad=True, need_hess_diag=False)
        assert e32 is not None and g32 is not None and h32 is not None and g64 is not None

        free = ~prob.pinned
        rel_e = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1e-6)
        g_diff = float((g32[free].double() - g64[free]).norm().item()) / max(float(g64[free].norm().item()), 1e-6)
        assert rel_e < 1e-3, f"{sid}: f32/f64 energy mismatch {rel_e:.3e}"
        assert g_diff < 2e-2, f"{sid}: f32/f64 grad mismatch {g_diff:.3e}"

        m = evaluate_tier4_scene(prob, BlockJacobiPCGSolver(), K=6, warmup_steps=1, measure_steps=2)
        assert not m.exploded and m.nan_steps == 0

    # Verify full scale=1.0 target vertex counts
    p76 = build_tier4_scene("tier4_cloth_76k_60hz", device=DEVICE, scale=1.0)
    assert p76.num_nodes == 76_050
    del p76
    p30 = build_tier4_scene("tier4_coupled_30k_multiphysics", device=DEVICE, scale=1.0)
    assert p30.num_nodes >= 29_500
    del p30
    p10 = build_tier4_scene("tier4_cable_bundle_10k", device=DEVICE, scale=1.0)
    assert p10.num_nodes == 10_048
    del p10
    torch.cuda.empty_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp/Triton IPC & Tet kernels require CUDA")
def test_wave3_all_scenes_zero_init_penetration_parity_and_certification(tmp_path: Path) -> None:
    ref_cache = tmp_path / "wave3_refs"
    for sid in WAVE3_SCENE_IDS:
        prob = build_wave3_scene(sid, device=DEVICE)

        # Contract binding check
        assert_energy_contract_compatible(
            prob,
            solver_dat=prob.dat_enabled,
            solver_contact_model=prob.energy_contract if prob.energy_contract in ("ipc", "ipc_cloth", "cubic") else None,
        )
        if prob.dat_enabled:
            with pytest.raises(ValueError):
                assert_energy_contract_compatible(prob, solver_dat=False)

        # Hard init_penetrations == 0 invariant
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b = prob.initial_body()
        rep0 = prob.audit_penetrations(x, x, b, b)
        assert rep0.total_violations == 0, f"{sid}: init_penetrations violation {rep0}"
        if prob.dat_enabled:
            assert rep0.min_clearance_m > 1e-4, f"{sid}: insufficient initial clearance {rep0.min_clearance_m}"

        # Scene-specific physical regime assertions
        if sid == "frontier_hetero_extreme_mass_1e6":
            mass_ratio = float(prob.inertia_diag.max().item() / prob.inertia_diag.min().item())
            assert mass_ratio >= 1e6, f"Expected >=1e6 mass ratio, got {mass_ratio:.2e}"
        elif sid == "frontier_recovery_perturbed_init":
            assert prob.dt == pytest.approx(1.0 / 20.0)
            assert float(prob.initial_velocity.norm().item()) > 1.0

        # f32/f64 energy & gradient parity
        ctrl = prob.control_at(0)
        inertial = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, b, ctrl)

        gen = torch.Generator(device=DEVICE).manual_seed(99)
        x_pert = x + 1e-4 * torch.randn(x.shape, generator=gen, device=DEVICE, dtype=torch.float32)
        if bool(prob.pinned.any()):
            x_pert[prob.pinned] = x[prob.pinned]

        e32, g32, h32 = prob.eval_f32(x_pert, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
        e64, g64, _ = prob.eval_f64(x_pert, inertial, x, ctx, need_grad=True, need_hess_diag=False)
        assert e32 is not None and g32 is not None and h32 is not None and g64 is not None

        free = ~prob.pinned
        rel_e = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1e-6)
        g_diff = float((g32[free].double() - g64[free]).norm().item()) / max(float(g64[free].norm().item()), 1e-6)
        assert rel_e < 1e-3, f"{sid}: f32/f64 energy mismatch {rel_e:.3e}"
        assert g_diff < 2e-2, f"{sid}: f32/f64 grad mismatch {g_diff:.3e}"

        # Short 2-frame float64 reference certification + non-degenerate motion check
        ref = load_or_build_reference(prob, ref_cache, num_frames=2)
        cert = ref["certificate"]
        assert cert["init_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_tunneling"] == 0, f"{sid}: {cert}"
        assert cert["status"] == "CERTIFIED", f"{sid}: not certified: {cert}"

        x_traj = ref["x_traj_f64"]
        free_cpu = free.cpu()
        disp = float((x_traj[-1, free_cpu] - x_traj[0, free_cpu]).norm(dim=-1).mean().item())
        assert disp > 1e-5, f"{sid}: degenerate/frozen motion disp={disp:.3e} m"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FusedMultigridOptimizer requires CUDA")
def test_frontier_shadow_runner_end_to_end_cuda(tmp_path: Path) -> None:
    ckpt = REPO_ROOT / "checkpoints" / "2026-12-10-foundation-v2-w128.pt"
    if not ckpt.exists():
        pytest.skip("Local V2 checkpoint not available")

    solvers = [
        BlockJacobiPCGSolver(),
        LearnedNeDOSolver.from_checkpoint(ckpt, device=DEVICE, name="v2_w128", use_fused=True),
    ]
    out_dir = tmp_path / "shadow_e2e"
    summary = run_frontier_benchmark(
        suite="all",
        solvers=solvers,
        out_dir=out_dir,
        device=DEVICE,
        scene_ids=["tier4_cloth_76k_60hz", "frontier_multibody_stack_collapse"],
        K=8,
        tier4_scale=0.01,
        tier4_warmup=1,
        tier4_steps=2,
        rollout_frames=2,
    )
    assert (out_dir / "frontier_summary.json").exists()
    assert (out_dir / "frontier_report.md").exists()
    t4_v2 = summary["tier4"]["results"]["tier4_cloth_76k_60hz"]["v2_w128"]
    assert t4_v2["backend"] == "fused_triton"
    assert not t4_v2["exploded"]
    assert len(t4_v2["amg_level_nodes"]) >= 2

    w3_agg = summary["wave3"]["solver_summary"]["v2_w128"]
    assert w3_agg["total_scenes"] == 1
    assert build_frontier_scene("tier4_cable_bundle_10k", device="cpu", scale=0.01).num_nodes >= 32
