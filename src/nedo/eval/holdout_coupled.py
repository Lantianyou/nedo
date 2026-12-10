"""Sealed Holdout Coupled Multi-Physics Benchmark Suite (8 unseen scenes).

Strictly excluded from `autoresearch` dev loops; unlocked only at milestone freeze
(`--include-holdout`) and SHA256-locked by `.auto/checks.sh` to guard against
dev-set overfitting.

Covers all 5 coupling combinations (abd+cloth, abd+tet, rod+cloth, rod+abd, 4way)
plus explicit zero-gravity free-floating rigid-soft conservation checks.
"""
from __future__ import annotations

import torch

from ..config import Material, PhysicsConfig
from ..model import ModelBuilder
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from .coupled_benchmarks import (
    CoupledCrucibleSpec,
    _make_cloth_grid,
    _make_rod_chain,
    _make_tet_cuboid,
    _multi_strand_rod,
)


def _make_cloth_grid_custom(
    nx: int,
    ny: int,
    *,
    width: float,
    height: float,
    origin: tuple[float, float, float],
    plane: str = "xy",
    dt: float = 1.0 / 60.0,
    gravity: float = 9.81,
    density: float = 0.2,
    tri_ke: float = 20.0,
    tri_ka: float = 40.0,
    edge_ke: float = 1e-3,
    device: torch.device,
):
    xs = torch.linspace(0.0, width, nx, device=device, dtype=torch.float32)
    ys = torch.linspace(0.0, height, ny, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    ox, oy, oz = origin
    if plane == "xy":
        rest = torch.stack((ox + gx.reshape(-1), oy - gy.reshape(-1), torch.full((nx * ny,), oz, device=device)), dim=-1)
    else:
        rest = torch.stack((ox + gx.reshape(-1), torch.full((nx * ny,), oy, device=device), oz + gy.reshape(-1)), dim=-1)
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    f1 = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3)
    f2 = torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3)
    faces = torch.cat((f1, f2), dim=0)
    pins = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    mat = Material(density=density, tri_ke=tri_ke, tri_ka=tri_ka, edge_ke=edge_ke, friction=0.3)
    phys = PhysicsConfig(dt=dt, gravity=gravity, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0)
    model = ModelBuilder(rest, faces, pinned=pins).build(mat, phys)
    return model, ids


def build_holdout_coupled_crucibles(device: torch.device | str = "cuda") -> list[CoupledCrucibleSpec]:
    """Construct the fixed 8-scene Sealed Holdout Coupled OOD Suite."""
    dev = torch.device(device)
    dt = 1.0 / 60.0
    dt30 = 1.0 / 30.0
    specs: list[CoupledCrucibleSpec] = []

    # 1. Zero-gravity free-floating ABD + Cloth assembly with initial linear velocity (conservation test)
    cloth1, ids1 = _make_cloth_grid_custom(
        10, 10, width=0.32, height=0.32, origin=(-0.16, 0.36, 0.0),
        plane="xy", dt=dt, gravity=0.0, density=0.25, tri_ke=25.0, tri_ka=50.0, device=dev,
    )
    abd1 = ABDSystem(
        lengths=torch.tensor([0.16], device=dev),
        masses=torch.tensor([3.0], device=dev),
        extents=torch.tensor([[0.34, 0.05, 0.05]], device=dev),
        kappa=torch.tensor([2e6], device=dev),
        dt=dt,
        gravity=0.0,
        dtype=torch.float32,
        device=dev,
    )
    q1 = abd1.rest_positions(torch.tensor([[0.0, 0.38, 0.0]], device=dev))
    v_abd1 = torch.zeros_like(q1)
    v_abd1[0] = torch.tensor([0.35, -0.15, 0.10], device=dev)  # pure rigid translation
    v_cloth1 = torch.tensor([0.35, -0.15, 0.10], device=dev).expand_as(cloth1.rest).clone()
    top1 = ids1[:, 0]
    bv1 = BodyVertexCoupling(
        body_idx=torch.zeros(len(top1), dtype=torch.long, device=dev),
        local_a=cloth1.rest[top1] - torch.tensor([0.0, 0.38, 0.0], device=dev),
        vertex_idx=4 + top1,
        stiffness=torch.full((len(top1),), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_abd_cloth_zerog_free_dt60", "abd+cloth",
        CoupledSystem(
            name="holdout_abd_cloth_zerog_free_dt60", dt=dt, device=dev,
            abd=abd1, abd_x0=q1, abd_v0=v_abd1,
            cloth_model=cloth1, cloth_v0=v_cloth1,
            body_vertex_couplings=[bv1],
            stiffness_span=8e4, mass_ratio=120.0, combination="abd+cloth",
        ),
        frames=30, K=15, stiffness_span=8e4, mass_ratio=120.0,
    ))

    # 2. Asymmetric hinged ABD pennant waving a tall cloth banner at dt=1/30
    cloth2, ids2 = _make_cloth_grid(
        8, 14, width=0.28, height=0.52, origin=(0.08, 0.70, 0.0),
        dt=dt30, density=0.15, tri_ke=18.0, tri_ka=36.0, device=dev,
    )
    abd2 = ABDSystem(
        lengths=torch.tensor([0.18], device=dev),
        masses=torch.tensor([5.0], device=dev),
        extents=torch.tensor([[0.36, 0.05, 0.05]], device=dev),
        kappa=torch.tensor([4e6], device=dev),
        dt=dt30,
        joints=(
            RevoluteJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.18, 0.0, 0.0]], device=dev),
                axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                stiffness=torch.tensor([4e6], device=dev),
                stiffness_axis=torch.tensor([4e6], device=dev),
                world_b=torch.tensor([[0.0, 0.72, 0.0]], device=dev),
                world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q2 = abd2.rest_positions(torch.tensor([[0.18, 0.72, 0.0]], device=dev))
    top2 = ids2[:, 0]
    bv2 = BodyVertexCoupling(
        body_idx=torch.zeros(len(top2), dtype=torch.long, device=dev),
        local_a=cloth2.rest[top2] - torch.tensor([0.18, 0.72, 0.0], device=dev),
        vertex_idx=4 + top2,
        stiffness=torch.full((len(top2),), 1.5e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_abd_cloth_pennant_dt30", "abd+cloth",
        CoupledSystem(
            name="holdout_abd_cloth_pennant_dt30", dt=dt30, device=dev,
            abd=abd2, abd_x0=q2, cloth_model=cloth2, body_vertex_couplings=[bv2],
            stiffness_span=1e5, mass_ratio=250.0, combination="abd+cloth",
        ),
        frames=25, K=15, stiffness_span=1e5, mass_ratio=250.0,
    ))

    # 3. ABD + Heterogeneous Tet soft bumper sandwich (2 rigid plates + elastic core dropping onto ground)
    tet3 = _make_tet_cuboid(
        (4, 3, 4), 0.04, origin=(-0.08, 0.14, -0.08), dt=dt,
        young=3.5e4, nu=0.47, stiff_ratio=50.0, has_ground=True, ground_y=0.0, ground_k=2e4, device=dev,
    )
    abd3 = ABDSystem(
        lengths=torch.tensor([0.10], device=dev),
        masses=torch.tensor([4.5], device=dev),
        extents=torch.tensor([[0.18, 0.05, 0.18]], device=dev),
        kappa=torch.tensor([3e6], device=dev),
        dt=dt,
        ground_y=0.0,
        ground_k=2e4,
        dtype=torch.float32,
        device=dev,
    )
    q3 = abd3.rest_positions(torch.tensor([[0.0, 0.285, 0.0]], device=dev))
    tet3_top = (tet3.rest[:, 1] > tet3.rest[:, 1].max() - 1e-4).nonzero().flatten()
    bv3 = BodyVertexCoupling(
        body_idx=torch.zeros(len(tet3_top), dtype=torch.long, device=dev),
        local_a=tet3.rest[tet3_top] - torch.tensor([0.0, 0.285, 0.0], device=dev),
        vertex_idx=4 + tet3_top,
        stiffness=torch.full((len(tet3_top),), 2e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_abd_tet_bumper_drop_dt60", "abd+tet",
        CoupledSystem(
            name="holdout_abd_tet_bumper_drop_dt60", dt=dt, device=dev,
            abd=abd3, abd_x0=q3, tet=tet3, body_vertex_couplings=[bv3],
            stiffness_span=8e4, mass_ratio=400.0, combination="abd+tet",
        ),
        frames=30, K=15, stiffness_span=8e4, mass_ratio=400.0,
    ))

    # 4. Zero-gravity free-floating ABD + Tet dumbbell (strict linear & angular momentum conservation)
    tet4 = _make_tet_cuboid(
        (3, 3, 3), 0.04, origin=(0.06, 0.30, -0.06), dt=dt,
        young=4e4, nu=0.44, stiff_ratio=1.0, has_ground=False, device=dev,
    )
    tet4.gravity = 0.0
    abd4 = ABDSystem(
        lengths=torch.tensor([0.08], device=dev),
        masses=torch.tensor([2.5], device=dev),
        extents=torch.tensor([[0.12, 0.12, 0.12]], device=dev),
        kappa=torch.tensor([2e6], device=dev),
        dt=dt,
        gravity=0.0,
        dtype=torch.float32,
        device=dev,
    )
    q4 = abd4.rest_positions(torch.tensor([[0.0, 0.36, 0.0]], device=dev))
    v_abd4 = torch.zeros_like(q4)
    v_abd4[0] = torch.tensor([-0.20, 0.25, 0.0], device=dev)
    v_tet4 = torch.tensor([-0.20, 0.25, 0.0], device=dev).expand_as(tet4.rest).clone()
    tet4_left = (tet4.rest[:, 0] < tet4.rest[:, 0].min() + 1e-4).nonzero().flatten()
    bv4 = BodyVertexCoupling(
        body_idx=torch.zeros(len(tet4_left), dtype=torch.long, device=dev),
        local_a=tet4.rest[tet4_left] - torch.tensor([0.0, 0.36, 0.0], device=dev),
        vertex_idx=4 + tet4_left,
        stiffness=torch.full((len(tet4_left),), 1.5e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_abd_tet_zerog_free_dt60", "abd+tet",
        CoupledSystem(
            name="holdout_abd_tet_zerog_free_dt60", dt=dt, device=dev,
            abd=abd4, abd_x0=q4, abd_v0=v_abd4,
            tet=tet4, tet_v0=v_tet4,
            body_vertex_couplings=[bv4],
            stiffness_span=5e4, mass_ratio=200.0, combination="abd+tet",
        ),
        frames=30, K=15, stiffness_span=5e4, mass_ratio=200.0,
    ))

    # 5. Rod + Cloth triangular awning suspended from 3 diagonal cables
    cloth5, ids5 = _make_cloth_grid(
        11, 11, width=0.40, height=0.40, origin=(-0.20, 0.55, -0.20),
        plane="xz", dt=dt, density=0.18, tri_ke=15.0, tri_ka=35.0, device=dev,
    )
    corners5 = [ids5[0, 0], ids5[-1, 0], ids5[5, -1]]
    starts5 = [(-0.24, 0.92, -0.24), (0.24, 0.92, -0.24), (0.0, 0.92, 0.26)]
    ends5: list[tuple[float, float, float]] = [
        (float(cloth5.rest[int(c), 0]), float(cloth5.rest[int(c), 1]), float(cloth5.rest[int(c), 2]))
        for c in corners5
    ]
    rod5, rends5 = _multi_strand_rod(starts5, ends5, 11, dt=dt, k_stretch=1.5e5, k_bend=1.5, device=dev)
    nc5 = len(cloth5.rest)
    sp5 = VertexSpringCoupling(
        vertex_a=torch.tensor([int(c) for c in corners5], dtype=torch.long, device=dev),
        vertex_b=nc5 + torch.tensor(rends5, dtype=torch.long, device=dev),
        stiffness=torch.full((3,), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_rod_cloth_awning_dt60", "rod+cloth",
        CoupledSystem(
            name="holdout_rod_cloth_awning_dt60", dt=dt, device=dev,
            cloth_model=cloth5, rod=rod5, vertex_spring_couplings=[sp5],
            stiffness_span=1e5, mass_ratio=35.0, combination="rod+cloth",
        ),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=35.0,
    ))

    # 6. Rod + ABD twin-cable gantry carrying offset rigid payload
    rod6, rends6 = _multi_strand_rod(
        [(-0.22, 0.95, 0.0), (0.22, 0.95, 0.0)],
        [(-0.14, 0.48, 0.0), (0.14, 0.48, 0.0)],
        15, dt=dt, k_stretch=2.5e5, k_bend=1.5, mass_per_len=0.06, device=dev,
    )
    abd6 = ABDSystem(
        lengths=torch.tensor([0.14], device=dev),
        masses=torch.tensor([10.0], device=dev),
        extents=torch.tensor([[0.32, 0.10, 0.10]], device=dev),
        kappa=torch.tensor([5e6], device=dev),
        dt=dt,
        dtype=torch.float32,
        device=dev,
    )
    q6 = abd6.rest_positions(torch.tensor([[0.04, 0.43, 0.0]], device=dev))
    bv6 = BodyVertexCoupling(
        body_idx=torch.tensor([0, 0], dtype=torch.long, device=dev),
        local_a=torch.tensor([[-0.18, 0.05, 0.0], [0.10, 0.05, 0.0]], device=dev),
        vertex_idx=4 + torch.tensor(rends6, dtype=torch.long, device=dev),
        stiffness=torch.tensor([4e5, 4e5], device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_rod_abd_gantry_dt60", "rod+abd",
        CoupledSystem(
            name="holdout_rod_abd_gantry_dt60", dt=dt, device=dev,
            abd=abd6, abd_x0=q6, rod=rod6, body_vertex_couplings=[bv6],
            stiffness_span=1e5, mass_ratio=800.0, combination="rod+abd",
        ),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=800.0,
    ))

    # 7. 4-Way Composite: Double-jointed articulated ABD arm + Rod + Tet + Cloth flag (dt=1/60)
    abd7 = ABDSystem(
        lengths=torch.tensor([0.14, 0.14], device=dev),
        masses=torch.tensor([3.0, 3.0], device=dev),
        extents=torch.tensor([[0.28, 0.05, 0.05], [0.28, 0.05, 0.05]], device=dev),
        kappa=torch.tensor([3e6, 3e6], device=dev),
        dt=dt,
        joints=(
            RevoluteJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.14, 0.0, 0.0]], device=dev),
                axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                stiffness=torch.tensor([3e6], device=dev),
                stiffness_axis=torch.tensor([3e6], device=dev),
                world_b=torch.tensor([[0.0, 0.85, 0.0]], device=dev),
                world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
            BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-0.14, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([3e6], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[0.14, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32,
        device=dev,
    )
    q7 = abd7.rest_positions(torch.tensor([[0.14, 0.85, 0.0], [0.42, 0.85, 0.0]], device=dev))
    tet7 = _make_tet_cuboid((3, 3, 3), 0.04, origin=(0.50, 0.32, -0.06), dt=dt, young=3e4, nu=0.46, device=dev)
    cloth7, cids7 = _make_cloth_grid(7, 7, width=0.14, height=0.20, origin=(0.50, 0.32, 0.0), dt=dt, density=0.15, tri_ke=12.0, tri_ka=25.0, device=dev)
    rod7 = _make_rod_chain((0.56, 0.85, 0.0), (0.56, 0.44, 0.0), 10, dt=dt, k_stretch=1.5e5, k_bend=1.0, mass_per_len=0.08, pin_start=False, device=dev)
    tet_off7 = abd7.num_nodes
    cloth_off7 = tet_off7 + len(tet7.rest)
    rod_off7 = cloth_off7 + len(cloth7.rest)
    bv7 = BodyVertexCoupling(
        body_idx=torch.tensor([1], device=dev),
        local_a=torch.tensor([[0.14, 0.0, 0.0]], device=dev),
        vertex_idx=torch.tensor([rod_off7 + 0], device=dev),
        stiffness=torch.tensor([4e5], device=dev),
    )
    t7_top = (tet7.rest[:, 1] > tet7.rest[:, 1].max() - 1e-4).nonzero().flatten()
    d7 = (tet7.rest[t7_top] - rod7.rest[-1]).norm(dim=-1)
    near7 = t7_top[torch.topk(-d7, min(4, len(t7_top))).indices]
    t7_bot = (tet7.rest[:, 1] < tet7.rest[:, 1].min() + 1e-4).nonzero().flatten()
    ctop7 = cids7[:, 0]
    match7 = t7_bot[(cloth7.rest[ctop7].unsqueeze(1) - tet7.rest[t7_bot].unsqueeze(0)).norm(dim=-1).argmin(dim=1)]
    sp7_rt = VertexSpringCoupling(
        vertex_a=torch.full((len(near7),), rod_off7 + len(rod7.rest) - 1, dtype=torch.long, device=dev),
        vertex_b=tet_off7 + near7,
        stiffness=torch.full((len(near7),), 1e5, device=dev),
        rest_length=(rod7.rest[-1] - tet7.rest[near7]).norm(dim=-1),
    )
    sp7_tc = VertexSpringCoupling(
        vertex_a=tet_off7 + match7,
        vertex_b=cloth_off7 + ctop7,
        stiffness=torch.full((len(ctop7),), 5e4, device=dev),
        rest_length=(tet7.rest[match7] - cloth7.rest[ctop7]).norm(dim=-1),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_4way_double_arm_dt60", "4way",
        CoupledSystem(
            name="holdout_4way_double_arm_dt60", dt=dt, device=dev,
            abd=abd7, abd_x0=q7, tet=tet7, cloth_model=cloth7, rod=rod7,
            body_vertex_couplings=[bv7], vertex_spring_couplings=[sp7_rt, sp7_tc],
            stiffness_span=8e4, mass_ratio=600.0, combination="4way",
        ),
        frames=30, K=15, stiffness_span=8e4, mass_ratio=600.0,
    ))

    # 8. 4-Way Composite: Ground impact drop with stiff rod & soft cloth skirt at dt=1/30
    abd8 = ABDSystem(
        lengths=torch.tensor([0.14], device=dev),
        masses=torch.tensor([4.0], device=dev),
        extents=torch.tensor([[0.24, 0.06, 0.06]], device=dev),
        kappa=torch.tensor([4e6], device=dev),
        dt=dt30,
        ground_y=0.0,
        ground_k=2e4,
        dtype=torch.float32,
        device=dev,
    )
    q8 = abd8.rest_positions(torch.tensor([[0.12, 0.65, 0.0]], device=dev))
    tet8 = _make_tet_cuboid((3, 3, 3), 0.04, origin=(0.18, 0.22, -0.06), dt=dt30, young=4.5e4, nu=0.45, has_ground=True, ground_y=0.0, ground_k=2e4, device=dev)
    cloth8, cids8 = _make_cloth_grid(7, 7, width=0.14, height=0.16, origin=(0.18, 0.22, 0.0), dt=dt30, density=0.15, tri_ke=15.0, tri_ka=30.0, device=dev)
    rod8 = _make_rod_chain((0.24, 0.65, 0.0), (0.24, 0.34, 0.0), 10, dt=dt30, k_stretch=1.5e5, k_bend=1.0, mass_per_len=0.08, pin_start=False, has_ground=True, ground_y=0.0, ground_k=1e4, device=dev)
    tet_off8 = abd8.num_nodes
    cloth_off8 = tet_off8 + len(tet8.rest)
    rod_off8 = cloth_off8 + len(cloth8.rest)
    bv8 = BodyVertexCoupling(
        body_idx=torch.tensor([0], device=dev),
        local_a=torch.tensor([[0.12, 0.0, 0.0]], device=dev),
        vertex_idx=torch.tensor([rod_off8 + 0], device=dev),
        stiffness=torch.tensor([3e5], device=dev),
    )
    t8_top = (tet8.rest[:, 1] > tet8.rest[:, 1].max() - 1e-4).nonzero().flatten()
    d8 = (tet8.rest[t8_top] - rod8.rest[-1]).norm(dim=-1)
    near8 = t8_top[torch.topk(-d8, min(4, len(t8_top))).indices]
    t8_bot = (tet8.rest[:, 1] < tet8.rest[:, 1].min() + 1e-4).nonzero().flatten()
    ctop8 = cids8[:, 0]
    match8 = t8_bot[(cloth8.rest[ctop8].unsqueeze(1) - tet8.rest[t8_bot].unsqueeze(0)).norm(dim=-1).argmin(dim=1)]
    sp8_rt = VertexSpringCoupling(
        vertex_a=torch.full((len(near8),), rod_off8 + len(rod8.rest) - 1, dtype=torch.long, device=dev),
        vertex_b=tet_off8 + near8,
        stiffness=torch.full((len(near8),), 1e5, device=dev),
        rest_length=(rod8.rest[-1] - tet8.rest[near8]).norm(dim=-1),
    )
    sp8_tc = VertexSpringCoupling(
        vertex_a=tet_off8 + match8,
        vertex_b=cloth_off8 + ctop8,
        stiffness=torch.full((len(ctop8),), 5e4, device=dev),
        rest_length=(tet8.rest[match8] - cloth8.rest[ctop8]).norm(dim=-1),
    )
    specs.append(CoupledCrucibleSpec(
        "holdout_4way_drop_dt30", "4way",
        CoupledSystem(
            name="holdout_4way_drop_dt30", dt=dt30, device=dev,
            abd=abd8, abd_x0=q8, tet=tet8, cloth_model=cloth8, cloth_ground_y=0.0, cloth_ground_k=1e4, rod=rod8,
            body_vertex_couplings=[bv8], vertex_spring_couplings=[sp8_rt, sp8_tc],
            stiffness_span=8e4, mass_ratio=500.0, combination="4way",
        ),
        frames=25, K=15, stiffness_span=8e4, mass_ratio=500.0,
    ))

    assert len(specs) == 8, f"Expected 8 holdout coupled crucibles, got {len(specs)}"
    return specs


__all__ = ["build_holdout_coupled_crucibles"]
