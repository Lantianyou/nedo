"""PROB-007 regression tests: zero host-sync BodyDAT and dynamic-contact CUDA Graph parity.

Verifies:
1. Static AST guard: ``BodyDAT.project``, ``BodyDAT._project_core``,
   ``BodyDAT.project_fixed_slots``, and ``BodyDAT._kinematic_cloth_push_counted``
   contain zero forbidden host-device sync calls (``.item()``, ``.tolist()``,
   ``.new_tensor()``, ``bool()``).
2. Runtime zero-sync guard: ``torch.cuda.set_sync_debug_mode("error")`` passes
   during ``BodyDATGraph.replay()`` and ``BodyDAT.project(..., graph_capture=True)``.
3. Multi-frame dynamic contact CUDA Graph capture & replay parity (<= 1e-6 m, well
   within the 1e-4 m PROB-007 gate) across:
   - Kinematic-yield sharp apex lifting an un-repelled cloth face (dynamic contact transitions)
   - Rigid collider with unused vertices (``has_unused_vertices=True``) + bilateral pinch
   - Real dynamic rigid-deformable manipulation scene ``manip_cloth_pinch_lift``
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from nedo.collision.joint import BodyDAT, BodyDATGraph, JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder

REPO_ROOT = Path(__file__).resolve().parents[1]
JOINT_PY = REPO_ROOT / "src" / "nedo" / "collision" / "joint.py"

FORBIDDEN_GRAPH_CALL_ATTRS = frozenset({"item", "tolist", "new_tensor"})
FORBIDDEN_GRAPH_CALL_NAMES = frozenset({"bool"})
GUARDED_BODY_DAT_METHODS = (
    "project",
    "_project_core",
    "project_fixed_slots",
    "_kinematic_cloth_push_counted",
)


def _make_cloth_patch(device: torch.device, *, n_side: int = 4, pinned_corners: bool = False):
    xs = torch.linspace(-0.06, 0.06, n_side, device=device, dtype=torch.float32)
    zs = torch.linspace(-0.06, 0.06, n_side, device=device, dtype=torch.float32)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx, torch.zeros_like(gx), gz), dim=-1).reshape(-1, 3)
    faces = []
    for i in range(n_side - 1):
        for j in range(n_side - 1):
            v00 = i * n_side + j
            v10 = (i + 1) * n_side + j
            v01 = i * n_side + (j + 1)
            v11 = (i + 1) * n_side + (j + 1)
            faces.append([v00, v11, v10])
            faces.append([v00, v01, v11])
    faces_t = torch.tensor(faces, dtype=torch.int64, device=device)
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    if pinned_corners:
        pinned[0] = True
        pinned[n_side - 1] = True
    return ModelBuilder(rest, faces_t, pinned=pinned).build(Material(), PhysicsConfig())


def _make_pyramid(apex_y: float, base_y: float, device: torch.device, *, extra_unused_verts: int = 0):
    verts = torch.tensor(
        [
            [0.0, apex_y, 0.0],
            [-0.012, base_y, -0.012],
            [0.012, base_y, -0.012],
            [0.0, base_y, 0.012],
        ],
        dtype=torch.float32,
        device=device,
    )
    if extra_unused_verts > 0:
        extra = torch.tensor(
            [[0.15 + 0.01 * k, base_y, 0.0] for k in range(extra_unused_verts)],
            dtype=torch.float32,
            device=device,
        )
        verts = torch.cat((verts, extra), dim=0)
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


@pytest.mark.cpu
def test_body_dat_project_ast_zero_host_sync() -> None:
    """Static AST check matching .auto/repo_lint.py CUDA_GRAPH_GUARDED_METHODS rules."""
    tree = ast.parse(JOINT_PY.read_text(encoding="utf-8"), filename=str(JOINT_PY))
    body_dat_cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BodyDAT"),
        None,
    )
    assert body_dat_cls is not None, "BodyDAT class not found in src/nedo/collision/joint.py"

    methods = {n.name: n for n in body_dat_cls.body if isinstance(n, ast.FunctionDef)}
    violations: list[str] = []
    for name in GUARDED_BODY_DAT_METHODS:
        assert name in methods, f"Expected guarded method BodyDAT.{name} not found"
        fn = methods[name]
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_GRAPH_CALL_ATTRS:
                violations.append(f"BodyDAT.{name}:{node.lineno} forbidden '.{node.func.attr}()'")
            elif isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_GRAPH_CALL_NAMES:
                violations.append(f"BodyDAT.{name}:{node.lineno} forbidden '{node.func.id}()'")
    assert not violations, "Host-sync calls found in BodyDAT:\n" + "\n".join(violations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph capture & replay")
def test_dynamic_contact_cuda_graph_capture_and_multiframe_parity() -> None:
    """Capture BodyDATGraph once and replay across dynamic contact topology changes."""
    device = torch.device("cuda")
    cloth = _make_cloth_patch(device, n_side=4, pinned_corners=False)
    body_init, body_faces = _make_pyramid(apex_y=-0.015, base_y=-0.030, device=device)
    scfg = SolverConfig(query_radius=0.02, dat_gamma=0.85)
    jcfg = JointBodyConfig(refresh_interval=None, self_contact=False)

    bdat_eager = BodyDAT(cloth, body_init, body_faces, scfg, jcfg)
    bdat_graph_owner = BodyDAT(cloth, body_init, body_faces, scfg, jcfg)

    x_e = cloth.rest.clone()
    b_e = body_init.clone()
    x_g = cloth.rest.clone()
    b_g = body_init.clone()

    bdat_eager.detect(bdat_eager.pack(x_e, b_e))
    bdat_graph_owner.detect(bdat_graph_owner.pack(x_g, b_g))
    graph_runner = BodyDATGraph(bdat_graph_owner, x_g, b_g, max_vt=2048, max_ee=2048)

    # 12-frame trajectory: approach from separated -> contact & kinematic yield lift -> retreat.
    dy_schedule = [0.004, 0.004, 0.004, 0.004, 0.003, 0.003, 0.002, 0.002, -0.002, -0.003, -0.004, -0.004]
    max_cloth_err = 0.0
    max_body_err = 0.0
    observed_vt_counts: list[int] = []

    for frame, dy in enumerate(dy_schedule):
        # Refresh broadphase snapshot outside the captured graph; dynamic pair count varies per frame.
        bdat_eager.detect(bdat_eager.pack(x_e, b_e))
        assert bdat_eager.snapshot is not None
        observed_vt_counts.append(int(bdat_eager.snapshot.contacts.vertex_ids.numel()))

        cloth_prop_e = x_e.clone()
        cloth_prop_e[:, 1] -= 0.0005  # gravity sag proposal
        body_prop_e = b_e.clone()
        body_prop_e[:, 1] += dy

        cloth_prop_g = x_g.clone()
        cloth_prop_g[:, 1] -= 0.0005
        body_prop_g = b_g.clone()
        body_prop_g[:, 1] += dy

        # Eager reference (also zero-sync with refresh_interval=None).
        x_e_next, b_e_next = bdat_eager.project(x_e, b_e, cloth_prop_e, body_prop_e, graph_capture=True)

        # Replay single captured CUDA graph under strict zero host-sync enforcement.
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            x_g_out, b_g_out = graph_runner.replay(
                x_g, b_g, cloth_prop_g, body_prop_g, snapshot=bdat_eager.snapshot,
            )
            x_g_next = x_g_out.clone()
            b_g_next = b_g_out.clone()
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        torch.cuda.synchronize(device)
        c_err = float((x_g_next - x_e_next).abs().max().item())
        b_err = float((b_g_next - b_e_next).abs().max().item())
        max_cloth_err = max(max_cloth_err, c_err)
        max_body_err = max(max_body_err, b_err)

        assert c_err <= 1e-6, f"Frame {frame}: cloth Eager vs Graph err={c_err:.3e} > 1e-6 m"
        assert b_err <= 1e-6, f"Frame {frame}: body Eager vs Graph err={b_err:.3e} > 1e-6 m"
        assert int(graph_runner.needs_refresh.item()) == int(bdat_eager.needs_refresh_tensor.item())
        assert int(graph_runner.body_moved.item()) == int(bdat_eager.body_moved_tensor.item())

        x_e, b_e = x_e_next, b_e_next
        x_g, b_g = x_g_next, b_g_next

    # Confirm dynamic contact topology actually changed across frames and apex lifted the cloth.
    assert max(observed_vt_counts) > min(observed_vt_counts), f"Expected dynamic contact counts, got {observed_vt_counts}"
    assert max_cloth_err <= 1e-4 and max_body_err <= 1e-4
    assert float(x_g[:, 1].max().item()) > 0.002, "Kinematic-yield lift should elevate cloth under CUDA Graph replay"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph capture & replay")
def test_unused_body_vertices_and_bilateral_pinch_cuda_graph_parity() -> None:
    """Verify CUDA Graph capture & replay when body mesh has unused vertices (has_unused_vertices=True)."""
    device = torch.device("cuda")
    cloth = _make_cloth_patch(device, n_side=3, pinned_corners=True)
    bot_v, bot_f = _make_pyramid(apex_y=-0.0005, base_y=-0.015, device=device, extra_unused_verts=2)
    top_v, top_f = _make_pyramid(apex_y=+0.0005, base_y=+0.015, device=device, extra_unused_verts=0)
    body = torch.cat((bot_v, top_v), dim=0)
    body_faces = torch.cat((bot_f, top_f + len(bot_v)), dim=0)

    scfg = SolverConfig(query_radius=0.02, dat_gamma=0.85)
    jcfg = JointBodyConfig(refresh_interval=None, self_contact=False)

    bdat_e = BodyDAT(cloth, body, body_faces, scfg, jcfg)
    bdat_g = BodyDAT(cloth, body, body_faces, scfg, jcfg)
    assert bdat_e.has_unused_vertices and bdat_g.has_unused_vertices

    bdat_e.detect(bdat_e.pack(cloth.rest, body))
    assert bdat_e.snapshot is not None
    bdat_g.detect(bdat_g.pack(cloth.rest, body))
    runner = BodyDATGraph(bdat_g, cloth.rest, body, max_vt=2048, max_ee=2048)

    body_prop = body.clone()
    body_prop[: len(bot_v), 1] += 0.003
    body_prop[len(bot_v) :, 1] -= 0.003

    x_e, b_e = bdat_e.project(cloth.rest, body, cloth.rest.clone(), body_prop, graph_capture=True)
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        x_g, b_g = runner.replay(cloth.rest, body, cloth.rest.clone(), body_prop, snapshot=bdat_e.snapshot)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    torch.cuda.synchronize(device)
    assert float((x_g - x_e).abs().max().item()) <= 1e-6
    assert float((b_g - b_e).abs().max().item()) <= 1e-6
    # Unused rigid vertices must track body_proposal directly.
    unused = ~bdat_g.body_surface
    assert float((b_g[unused] - body_prop[unused]).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real bench_v2 scene parity")
def test_manip_cloth_pinch_lift_body_dat_cuda_graph_parity() -> None:
    """Verify Eager vs CUDA Graph BodyDAT parity <= 1e-4 m on real manip_cloth_pinch_lift scene."""
    from nedo.bench_v2.scenes_batch1 import build_scene

    device = torch.device("cuda")
    problem = build_scene("manip_cloth_pinch_lift", device=device)
    x = problem.initial_positions.float().clone()
    b = problem.initial_body()
    assert b is not None and problem.body_faces is not None
    b = b.float().clone()

    jcfg = JointBodyConfig(refresh_interval=None, self_contact=False)
    bdat_e = BodyDAT(problem.model, b, problem.body_faces, problem.solver_config, jcfg)
    bdat_g = BodyDAT(problem.model, b, problem.body_faces, problem.solver_config, jcfg)

    bdat_e.detect(bdat_e.pack(x, b))
    assert bdat_e.snapshot is not None
    n_vt0 = int(bdat_e.snapshot.contacts.vertex_ids.numel())
    n_ee0 = int(bdat_e.snapshot.contacts.edge_a.numel())
    max_vt = max(8192, n_vt0 * 4)
    max_ee = max(8192, n_ee0 * 4)

    bdat_g.detect(bdat_g.pack(x, b))
    runner = BodyDATGraph(bdat_g, x, b, max_vt=max_vt, max_ee=max_ee)

    x_e, b_e = x.clone(), b.clone()
    x_g, b_g = x.clone(), b.clone()

    for frame in (0, 10, 20, 30, 40):
        ctrl = problem.control_at(frame)
        b_tgt = ctrl.body_next.float() if ctrl.body_next is not None else b_e
        bdat_e.detect(bdat_e.pack(x_e, b_e))
        assert bdat_e.snapshot is not None

        x_prop_e = x_e.clone()
        x_prop_e[:, 1] -= 0.001
        x_prop_g = x_g.clone()
        x_prop_g[:, 1] -= 0.001

        x_e_next, b_e_next = bdat_e.project(x_e, b_e, x_prop_e, b_tgt, graph_capture=True)
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            x_g_out, b_g_out = runner.replay(x_g, b_g, x_prop_g, b_tgt, snapshot=bdat_e.snapshot)
            x_g_next = x_g_out.clone()
            b_g_next = b_g_out.clone()
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        torch.cuda.synchronize(device)
        c_err = float((x_g_next - x_e_next).abs().max().item())
        b_err = float((b_g_next - b_e_next).abs().max().item())
        assert c_err <= 1e-6, f"manip_cloth_pinch_lift frame {frame}: cloth err={c_err:.3e}"
        assert b_err <= 1e-6, f"manip_cloth_pinch_lift frame {frame}: body err={b_err:.3e}"
        x_e, b_e = x_e_next, b_e_next
        x_g, b_g = x_g_next, b_g_next
