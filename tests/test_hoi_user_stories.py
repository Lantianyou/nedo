"""CPU unit tests for NeDO-HOI User-Story scenes (US-1 & US-2) on unified ``CoupledSystem``."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from nedo.bench_hoi.coupled_hoi import CoupledHOIBenchProblem
from nedo.bench_hoi.scenes_stories import (
    USER_STORY_SCENE_IDS,
    build_story_dex_hand_inhand_reorient,
    build_story_soft_fingers_cloth_fold,
    build_user_story_scene,
)


def _load_viz_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "viz_hoi_stories.py"
    spec = importlib.util.spec_from_file_location("viz_hoi_stories", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.cpu
def test_us1_and_us2_node_counts_zero_init_penetration_and_joints() -> None:
    us1 = build_story_dex_hand_inhand_reorient(device="cpu")
    assert 350 <= us1.num_nodes <= 480, f"US-1 node count {us1.num_nodes} outside [350, 480]"
    assert set(us1.system.slices.keys()) == {"abd", "tet"}
    assert len(us1.revolute_joints_f32) == 9
    assert len(us1.limits_f32) == 9
    assert len(us1.servos_f32) == 9
    assert len(us1.servos_f64) == 9
    assert us1.system.count_surface_intersections(us1.initial_positions) == 0

    us1_neg = build_story_dex_hand_inhand_reorient(device="cpu", negative_control=True)
    assert us1_neg.manifest.material_params["friction"] == pytest.approx(0.08)
    assert us1_neg.manifest.material_params["negative_control"] is True
    assert us1_neg.system.count_surface_intersections(us1_neg.initial_positions) == 0

    us2 = build_story_soft_fingers_cloth_fold(device="cpu")
    assert 450 <= us2.num_nodes <= 550, f"US-2 node count {us2.num_nodes} outside [450, 550]"
    assert set(us2.system.slices.keys()) == {"abd", "tet", "cloth"}
    assert len(us2.revolute_joints_f32) == 4
    assert len(us2.limits_f32) == 4
    assert len(us2.servos_f32) == 4
    assert len(us2.servos_f64) == 4
    assert len(us2.cloth_layer_sizes) == 2
    assert us2.system.count_surface_intersections(us2.initial_positions) == 0

    # Factory covers all registered user stories
    for sid in USER_STORY_SCENE_IDS:
        p = build_user_story_scene(sid, device="cpu", num_frames=4)
        assert isinstance(p, CoupledHOIBenchProblem)


@pytest.mark.cpu
def test_zero_initial_penetration_assertion_catches_overlap() -> None:
    prob = build_story_dex_hand_inhand_reorient(device="cpu", pad_cells=(1, 1, 1), num_frames=4)
    # Push free prism straight down into the tabletop so edge-triangle intersection occurs
    x_bad = prob.initial_positions.clone()
    obj_sl = slice(4 * 11, 4 * 11 + 4)
    x_bad[obj_sl, 1] -= 0.045
    prob.initial_positions = x_bad
    with pytest.raises(ValueError, match="zero-penetration"):
        prob.assert_zero_initial_penetration()


@pytest.mark.cpu
@pytest.mark.parametrize("scene_kind", ["us1", "us2"])
def test_energy_and_gradient_fd_consistency(scene_kind: str) -> None:
    if scene_kind == "us1":
        prob = build_story_dex_hand_inhand_reorient(device="cpu", pad_cells=(1, 1, 1), num_frames=6)
    else:
        prob = build_story_soft_fingers_cloth_fold(
            device="cpu", cloth_res=(5, 5), pad_cells=(1, 1, 1), num_frames=6
        )

    x0 = prob.initial_positions.clone()
    ctrl = prob.control_at(2)
    ctx = prob.prepare_step(x0, None, ctrl)

    # Verify f32 and f64 servos are strictly synchronized after prepare_step
    for s32, s64 in zip(prob.servos_f32, prob.servos_f64, strict=True):
        assert torch.allclose(s32.target.double(), s64.target, atol=1e-6)
        assert s32.prev_coord is not None and s64.prev_coord is not None
        assert torch.allclose(s32.prev_coord.double(), s64.prev_coord, atol=1e-6)

    # Perturb free DOFs slightly to exercise nonzero elastic + joint + servo + IPC terms
    gen = torch.Generator(device="cpu").manual_seed(42)
    dx_pert = 1.5e-4 * torch.randn(x0.shape, generator=gen, dtype=torch.float64)
    dx_pert[prob.pinned] = 0.0
    x_test64 = x0.double() + dx_pert
    inertial64 = prob.predict(x0, prob.initial_velocity, ctrl).double()
    curr64 = x0.double()

    e64, g64, h64 = prob.eval_f64(x_test64, inertial64, curr64, ctx, need_grad=True, need_hess_diag=True)
    e32, g32, h32 = prob.eval_f32(x_test64.float(), inertial64.float(), curr64.float(), ctx)
    assert g64 is not None and h64 is not None
    assert e32 is not None and g32 is not None and h32 is not None
    assert torch.isfinite(e64) and bool(torch.isfinite(g64).all())
    assert torch.isfinite(e32) and bool(torch.isfinite(g32).all()) and bool(torch.isfinite(h32).all())

    # Central finite-difference directional derivative check on float64 potential
    d_dir = torch.randn(x0.shape, generator=gen, dtype=torch.float64)
    d_dir[prob.pinned] = 0.0
    d_dir = d_dir / d_dir.norm().clamp_min(1e-12)
    eps = 1.0e-6
    ep, _, _ = prob.eval_f64(x_test64 + eps * d_dir, inertial64, curr64, ctx, need_grad=False, need_hess_diag=False)
    em, _, _ = prob.eval_f64(x_test64 - eps * d_dir, inertial64, curr64, ctx, need_grad=False, need_hess_diag=False)
    fd_dir = float((ep - em).item()) / (2.0 * eps)
    ana_dir = float((g64 * d_dir).sum().item())
    rel_err = abs(fd_dir - ana_dir) / max(abs(ana_dir), 1e-6)
    assert rel_err < 1e-4, f"{scene_kind} FD directional derivative mismatch: fd={fd_dir}, ana={ana_dir}, rel={rel_err}"

    # Verify f32 analytical energy and gradient agree closely with f64
    e_rel = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1.0)
    assert e_rel < 1e-3, f"{scene_kind} e32 vs e64 mismatch: {e32.item()} vs {e64.item()}"
    free = ~prob.pinned
    g_rel = float((g32.double()[free] - g64[free]).norm().item()) / max(float(g64[free].norm().item()), 1e-6)
    assert g_rel < 5e-3, f"{scene_kind} g32 vs g64 mismatch: rel={g_rel}"


@pytest.mark.cpu
def test_dynamic_contact_pack_extraction_invariants() -> None:
    prob = build_story_dex_hand_inhand_reorient(device="cpu", pad_cells=(1, 1, 1), num_frames=4)
    x0 = prob.initial_positions
    ctrl = prob.control_at(0)
    ctx = prob.prepare_step(x0, None, ctrl)
    prob.eval_f32(x0, x0, x0, ctx)
    pack = prob.extract_dynamic_contact_pack(x0, x0, ctx)
    assert pack is not None
    # Prism sits 2.2mm above table with d_hat=2.5mm -> active contact stencils must exist!
    assert pack.stencil_nodes.shape[0] > 0
    assert bool(torch.isfinite(pack.stencil_weights).all())
    assert bool(torch.isfinite(pack.stencil_k33).all())
    # Exact rigid co-motion nullspace: sum_k w_{s,k} == 0 for every contact stencil
    w_sum_max = float(pack.stencil_weights.sum(dim=-1).abs().max().item())
    assert w_sum_max < 1e-5, f"Contact stencil weights must sum to 0, got max |sum|={w_sum_max}"
    assert pack.abd_contact_h12 is not None
    assert pack.abd_contact_h12.shape == (prob.system.abd.num_bodies, 12, 12)  # type: ignore[union-attr]


@pytest.mark.cpu
def test_html_visualizer_export_smoke_zero_cdn(tmp_path: Path) -> None:
    viz = _load_viz_module()
    for name, prob in [
        ("us1", build_story_dex_hand_inhand_reorient(device="cpu", pad_cells=(1, 1, 1), num_frames=1)),
        ("us2", build_story_soft_fingers_cloth_fold(device="cpu", cloth_res=(5, 5), pad_cells=(1, 1, 1), num_frames=1)),
    ]:
        # Run a tiny 1-frame reference rollout and verify self-contained HTML export
        rec = viz.run_story_rollout(
            prob,
            mode="ref",
            label="f64_ref",
            num_frames=1,
            ref_max_iter=3,
            ref_dense_dof_limit=600,
            verbose=False,
        )
        assert len(rec.frames_x) == 2
        assert len(rec.telemetry) == 2
        assert not rec.exploded

        out_html = tmp_path / f"{name}.html"
        exported = viz.export_story_html(prob, [rec], out_html)
        assert exported.exists()
        html = exported.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html
        assert "http://" not in html and "https://" not in html, "HTML replay must have zero external CDN links"
        assert prob.manifest.scene_id in html
        assert "abd_v" in html
        assert "tet_v" in html
        if name == "us2":
            assert "cloth_v" in html
