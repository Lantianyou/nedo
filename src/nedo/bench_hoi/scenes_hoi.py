"""L2-MVP Flagship HOI Guard Set Scenes (`src/nedo/bench_hoi/scenes_hoi.py`).

Implements the 4 orthogonal L2-MVP scenes defined in `docs/NEDO_HOI_SPEC.md` §4.2:
  1. `hoi_rigid_block_grasp_lift`  — 2-jaw dynamic ABD gripper lifts & carries free dynamic ABD block (mu=0.55)
  2. `hoi_soft_pad_rigid_twist`    — 2 ABD fingers + bonded Neo-Hookean Tet pads squeeze, lift & twist dynamic ABD prism (mu=0.65)
  3. `hoi_peg_in_hole_compliant`   — Compliant PD+limit wrist inserts 4-deg misaligned dynamic ABD peg into narrow chamfered slot
  4. `hoi_canary_low_fric_slip`    — Anti-cheating negative control (mu=0.08, 2*mu*F_max < mg -> MUST slip & drop)
"""
from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import torch

from ..bench_v2.scenes_batch1 import _smoothstep
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..physics.abd import ABDSystem, BallJoint
from ..scenes import _cuboid_tets
from .physics_hoi import (
    BodyPairContact,
    CompliantWristServo,
    HOIBenchProblem,
    HOISceneManifest,
    StaticOBBWall,
    TetBodyContact,
    box_surface_samples_with_area,
)

L2_MVP_SCENE_IDS: tuple[str, ...] = (
    "hoi_rigid_block_grasp_lift",
    "hoi_soft_pad_rigid_twist",
    "hoi_peg_in_hole_compliant",
    "hoi_canary_low_fric_slip",
)

HOI_GROUPS: tuple[str, ...] = (
    "hoi_grasp",
    "hoi_soft_contact",
    "hoi_compliant_insert",
    "hoi_canary_neg",
)


def _rot_x(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _abd_nodes_from_poses(
    centers: list[tuple[float, float, float]],
    rotations: list[np.ndarray],
    lengths: list[float],
    device: torch.device,
) -> torch.Tensor:
    rows: list[np.ndarray] = []
    for c, r, L in zip(centers, rotations, lengths, strict=True):
        c_arr = np.asarray(c, dtype=np.float64)
        rows.append(c_arr)
        rows.append(c_arr + L * r[:, 0])
        rows.append(c_arr + L * r[:, 1])
        rows.append(c_arr + L * r[:, 2])
    return torch.as_tensor(np.asarray(rows, dtype=np.float64), dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Scene 1 & Scene 4 Shared Builder: Parallel-Jaw Dynamic Grasp & Lift
# ---------------------------------------------------------------------------


def build_hoi_grasp_lift(
    device: torch.device | str = "cuda",
    *,
    scene_id: str = "hoi_rigid_block_grasp_lift",
    friction: float = 0.55,
    jaw_f_max: float = 10.0,
    block_mass: float = 0.20,
    block_size: float = 0.060,
    num_frames: int = 48,
    dt: float = 1.0 / 60.0,
    negative_control: bool = False,
) -> HOIBenchProblem:
    """Build dynamic 2-jaw ABD grasp-lift-carry scene (or low-friction negative control canary)."""
    dev = torch.device(device)
    d_hat = 0.003
    half = 0.5 * block_size
    jaw_ext = (0.020, 0.050, 0.050)
    jaw_hx = 0.5 * jaw_ext[0]

    # Body 0: free dynamic block resting gently on table (clearance = 2.4mm < d_hat=3.0mm)
    # Body 1: left dynamic ABD jaw; Body 2: right dynamic ABD jaw (initial gap = 4.5mm > d_hat)
    extents = torch.tensor(
        [
            [block_size, block_size, block_size],
            list(jaw_ext),
            list(jaw_ext),
        ],
        dtype=torch.float64,
        device=dev,
    )
    lengths = [0.06, 0.05, 0.05]
    masses = [block_mass, 0.12, 0.12]
    abd = ABDSystem(
        lengths=lengths,
        masses=masses,
        extents=extents,
        kappa=2.5e7,
        dt=dt,
        gravity=9.81,
        dtype=torch.float64,
        device=dev,
    )

    x_jaw0 = half + jaw_hx + 0.0045  # 4.5mm initial clearance > d_hat=3mm
    y_block0 = half + 0.0024
    y_jaw0 = y_block0
    eye3 = np.eye(3, dtype=np.float64)
    q0 = _abd_nodes_from_poses(
        centers=[
            (0.0, y_block0, 0.0),
            (-x_jaw0, y_jaw0, 0.0),
            (+x_jaw0, y_jaw0, 0.0),
        ],
        rotations=[eye3, eye3, eye3],
        lengths=lengths,
        device=dev,
    )

    # Surface samples with exact Voronoi area weights
    samples_loc = []
    samples_w = []
    for b in range(3):
        c_loc, w_a = box_surface_samples_with_area(extents[b], subdiv=2, dtype=torch.float64, device=dev)
        samples_loc.append(c_loc)
        samples_w.append(w_a)

    # Compliant 6-DOF wrist servos on left & right jaws (with Huber force saturation!)
    # Jaw pinch inward -> lift +38mm -> lateral translate +18mm -> hold for static creep audit
    t_total = num_frames * dt
    t_pinch = 0.25 * t_total
    t_lift = 0.60 * t_total
    t_carry = 0.80 * t_total

    x_pinch_tgt = half + jaw_hx - 0.008  # 8mm virtual penetration into Huber spring -> saturates cleanly at jaw_f_max
    y_lift_tgt = y_jaw0 + 0.040
    z_carry_tgt = 0.018

    def servo_target_fn(t: float) -> torch.Tensor:
        s_pinch = _smoothstep(t / max(t_pinch, 1e-6))
        s_lift = _smoothstep((t - t_pinch) / max(t_lift - t_pinch, 1e-6))
        s_carry = _smoothstep((t - t_lift) / max(t_carry - t_lift, 1e-6))
        xj = x_jaw0 + s_pinch * (x_pinch_tgt - x_jaw0)
        yj = y_jaw0 + s_lift * (y_lift_tgt - y_jaw0)
        zj = s_carry * z_carry_tgt
        r_flat = torch.eye(3, dtype=torch.float32).reshape(-1)
        left = torch.cat((torch.tensor([-xj, yj, zj], dtype=torch.float32), r_flat))
        right = torch.cat((torch.tensor([+xj, yj, zj], dtype=torch.float32), r_flat))
        return torch.cat((left, right))

    wrist_servos = (
        CompliantWristServo(
            body_id=1,
            kp_pos=1500.0,
            kd_pos=14.0,
            f_max=jaw_f_max,
            kp_rot=60.0,
            kd_rot=0.8,
            tau_max=3.0,
            target_slice=0,
            tilt_limit_deg=8.0,
        ),
        CompliantWristServo(
            body_id=2,
            kp_pos=1500.0,
            kd_pos=14.0,
            f_max=jaw_f_max,
            kp_rot=60.0,
            kd_rot=0.8,
            tau_max=3.0,
            target_slice=12,
            tilt_limit_deg=8.0,
        ),
    )

    group = "hoi_canary_neg" if negative_control else "hoi_grasp"
    axes = (
        ("friction_viscosity", "grasp_force_closure")
        if negative_control
        else ("two_way_rigid_deform", "grasp_force_closure", "articulated_compliance")
    )
    snaps = (8, 16, 24, 34, 42)
    manifest = HOISceneManifest(
        scene_id=scene_id,
        tier=2,
        group=group,
        title=(
            "HOI Negative Control Canary: Low-Friction Grasp Must Slip"
            if negative_control
            else "HOI L2-MVP #1: Dynamic 2-Jaw ABD Parallel Grasp, Lift & Carry"
        ),
        energy_contract="ipc_hoi_two_way",
        dat_enabled=True,
        families=("abd",),
        stress_axes=axes,
        seed=1004 if negative_control else 1001,
        dt=dt,
        num_frames=num_frames,
        snapshot_frames=tuple(f for f in snaps if f < num_frames),
        material_params={
            "friction": friction,
            "jaw_f_max": jaw_f_max,
            "block_mass": block_mass,
            "block_size": block_size,
            "d_hat": d_hat,
            "query_radius": 0.015,
            "dat_gamma": 0.85,
            "negative_control": negative_control,
            "hold_start_frame": int(0.80 * num_frames),
        },
        implemented=True,
    )

    return HOIBenchProblem(
        manifest=manifest,
        abd=abd,
        tet=None,
        body_samples_local=samples_loc,
        body_samples_weights=samples_w,
        body_pair_contacts=(
            BodyPairContact(body_a=0, body_b=1, friction=friction),
            BodyPairContact(body_a=0, body_b=2, friction=friction),
        ),
        table_y=0.0,
        table_friction=0.30,
        table_body_ids=(0,),
        wrist_servos=wrist_servos,
        servo_target_fn=servo_target_fn,
        initial_q_abd=q0,
        object_body_id=0,
        object_char_size_m=block_size,
        d_hat=d_hat,
        contact_k=2.0e4,
        barrier_eps=0.05,
        friction_eps=0.0025,
        dat_gamma=0.85,
        extra_metadata={
            "negative_control": negative_control,
            "hold_start_frame": int(0.80 * num_frames),
            "expected_lift_min_mm": 0.0 if negative_control else 18.0,
            "expected_slip_max_lift_mm": 12.0 if negative_control else None,
        },
    )


# ---------------------------------------------------------------------------
# Scene 2: Soft Silicone Tet Finger Pads Squeeze, Lift & Twist Dynamic ABD Prism
# ---------------------------------------------------------------------------


def build_hoi_soft_pad_rigid_twist(
    device: torch.device | str = "cuda",
    *,
    friction: float = 0.65,
    pad_youngs: float = 5.0e4,
    pad_poisson: float = 0.45,
    object_mass: float = 0.16,
    twist_deg: float = 35.0,
    num_frames: int = 48,
    dt: float = 1.0 / 60.0,
) -> HOIBenchProblem:
    """Build L2-MVP #2: 2 ABD fingers with bonded soft Tet pads twisting a free dynamic ABD prism."""
    dev = torch.device(device)
    d_hat = 0.003
    prism_ext = (0.052, 0.052, 0.064)
    half_x = 0.5 * prism_ext[0]
    half_y = 0.5 * prism_ext[1]

    pad_thick = 0.016
    pad_h = 0.044
    pad_w = 0.044
    jaw_ext = (0.014, 0.046, 0.046)
    jaw_hx = 0.5 * jaw_ext[0]

    # Build two 1x2x2 cuboid Tet pads (18 verts / 24 tets per pad -> 36 verts, 48 tets total)
    # Note: `_cuboid_tets(nx, ny, nz, spacing)` takes per-cell spacing and starts at [0, 0, 0].
    pad_spacing: Any = (pad_thick, pad_h / 2.0, pad_w / 2.0)
    verts_l, tets_l = _cuboid_tets(1, 2, 2, cast(float, pad_spacing))
    verts_r, tets_r = _cuboid_tets(1, 2, 2, cast(float, pad_spacing))
    verts_l = verts_l - 0.5 * (verts_l.min(axis=0) + verts_l.max(axis=0))
    verts_r = verts_r - 0.5 * (verts_r.min(axis=0) + verts_r.max(axis=0))

    gap_init = 0.0042  # > d_hat=3mm
    y_prism0 = half_y + 0.0024
    # Left pad center in x: inner face at -(half_x + gap_init), outer face at -(half_x + gap_init + pad_thick)
    cx_pad = half_x + gap_init + 0.5 * pad_thick
    verts_l[:, 0] += -cx_pad
    verts_l[:, 1] += y_prism0
    verts_r[:, 0] += +cx_pad
    verts_r[:, 1] += y_prism0

    n_vl = len(verts_l)
    verts_all = np.concatenate([verts_l, verts_r], axis=0)
    tets_all = np.concatenate([tets_l, tets_r + n_vl], axis=0)

    # Identify outer vertices (bonded to ABD finger bones) and inner vertices (contacting dynamic prism)
    x_l_outer = -cx_pad - 0.5 * pad_thick
    x_l_inner = -cx_pad + 0.5 * pad_thick
    x_r_outer = +cx_pad + 0.5 * pad_thick
    x_r_inner = +cx_pad - 0.5 * pad_thick

    l_outer_vids = [i for i in range(n_vl) if abs(verts_l[i, 0] - x_l_outer) < 1e-5]
    l_inner_vids = [i for i in range(n_vl) if abs(verts_l[i, 0] - x_l_inner) < 1e-5]
    r_outer_vids = [n_vl + i for i in range(n_vl) if abs(verts_r[i, 0] - x_r_outer) < 1e-5]
    r_inner_vids = [n_vl + i for i in range(n_vl) if abs(verts_r[i, 0] - x_r_inner) < 1e-5]

    # Finger bone centers flush against outer pad faces
    x_jaw0 = half_x + gap_init + pad_thick + jaw_hx
    extents = torch.tensor(
        [
            list(prism_ext),
            list(jaw_ext),
            list(jaw_ext),
        ],
        dtype=torch.float64,
        device=dev,
    )
    lengths = [0.055, 0.046, 0.046]
    masses = [object_mass, 0.12, 0.12]

    # Bond outer pad vertices to left (body 1) & right (body 2) ABD finger bones via BallJoint(mode="vertex")
    bind_bodies: list[int] = []
    bind_locals: list[list[float]] = []
    bind_vids: list[int] = []
    for vid in l_outer_vids:
        bind_bodies.append(1)
        bind_locals.append([float(verts_all[vid, 0] - (-x_jaw0)), float(verts_all[vid, 1] - y_prism0), float(verts_all[vid, 2])])
        bind_vids.append(vid)
    for vid in r_outer_vids:
        bind_bodies.append(2)
        bind_locals.append([float(verts_all[vid, 0] - (+x_jaw0)), float(verts_all[vid, 1] - y_prism0), float(verts_all[vid, 2])])
        bind_vids.append(vid)

    pad_bond = BallJoint(
        body_a=bind_bodies,
        local_a=bind_locals,
        stiffness=1.5e5,
        vertex_b=bind_vids,
        dtype=torch.float64,
        device=dev,
    )

    abd = ABDSystem(
        lengths=lengths,
        masses=masses,
        extents=extents,
        kappa=2.5e7,
        dt=dt,
        gravity=9.81,
        joints=(pad_bond,),
        dtype=torch.float64,
        device=dev,
    )

    # Soft Neo-Hookean Tet system for silicone pads
    rest_t = torch.as_tensor(verts_all, dtype=torch.float32, device=dev)
    tets_t = torch.as_tensor(tets_all, dtype=torch.int64, device=dev)
    mu_lame = pad_youngs / (2.0 * (1.0 + pad_poisson))
    lam_lame = pad_youngs * pad_poisson / ((1.0 + pad_poisson) * (1.0 - 2.0 * pad_poisson))
    tet = HeterogeneousTetSystem(
        rest=rest_t,
        tets=tets_t,
        tet_mu=torch.full((len(tets_t),), mu_lame, dtype=torch.float32, device=dev),
        tet_lam=torch.full((len(tets_t),), lam_lame, dtype=torch.float32, device=dev),
        tet_density=torch.full((len(tets_t),), 1100.0, dtype=torch.float32, device=dev),
        dt=dt,
        gravity=9.81,
        pinned=torch.zeros(len(rest_t), dtype=torch.bool, device=dev),
    )

    eye3 = np.eye(3, dtype=np.float64)
    q0 = _abd_nodes_from_poses(
        centers=[
            (0.0, y_prism0, 0.0),
            (-x_jaw0, y_prism0, 0.0),
            (+x_jaw0, y_prism0, 0.0),
        ],
        rotations=[eye3, eye3, eye3],
        lengths=lengths,
        device=dev,
    )

    samples_loc = []
    samples_w = []
    for b in range(3):
        c_loc, w_a = box_surface_samples_with_area(extents[b], subdiv=2, dtype=torch.float64, device=dev)
        samples_loc.append(c_loc)
        samples_w.append(w_a)

    # Inner pad contact vertices (equalized area weights on the 3x3 face grid)
    inner_vids = tuple(l_inner_vids + r_inner_vids)
    # 3x3 grid Voronoi weights: corner=0.25, edge=0.5, center=1.0 -> normalized to mean=1.0
    def _grid_weights(vids: list[int]) -> list[float]:
        ys = sorted({round(float(verts_all[v, 1]), 5) for v in vids})
        zs = sorted({round(float(verts_all[v, 2]), 5) for v in vids})
        ws = []
        for v in vids:
            by = 0.5 if (round(float(verts_all[v, 1]), 5) in (ys[0], ys[-1])) else 1.0
            bz = 0.5 if (round(float(verts_all[v, 2]), 5) in (zs[0], zs[-1])) else 1.0
            ws.append(by * bz)
        mean_w = sum(ws) / max(len(ws), 1)
        return [w / mean_w for w in ws]

    inner_weights = tuple(_grid_weights(l_inner_vids) + _grid_weights(r_inner_vids))

    t_total = num_frames * dt
    t_pinch = 0.25 * t_total
    t_lift = 0.55 * t_total
    t_twist = 0.85 * t_total
    x_pinch_tgt = x_jaw0 - 0.0085  # compresses soft silicone pad ~4mm on each side
    y_lift_tgt = y_prism0 + 0.032
    twist_rad = math.radians(twist_deg)

    def servo_target_fn(t: float) -> torch.Tensor:
        s_pinch = _smoothstep(t / max(t_pinch, 1e-6))
        s_lift = _smoothstep((t - t_pinch) / max(t_lift - t_pinch, 1e-6))
        s_twist = _smoothstep((t - t_lift) / max(t_twist - t_lift, 1e-6))
        xj = x_jaw0 + s_pinch * (x_pinch_tgt - x_jaw0)
        yj = y_prism0 + s_lift * (y_lift_tgt - y_prism0)
        ang = s_twist * twist_rad
        r_mat = torch.as_tensor(_rot_x(ang), dtype=torch.float32).reshape(-1)
        left = torch.cat((torch.tensor([-xj, yj, 0.0], dtype=torch.float32), r_mat))
        right = torch.cat((torch.tensor([+xj, yj, 0.0], dtype=torch.float32), r_mat))
        return torch.cat((left, right))

    wrist_servos = (
        CompliantWristServo(
            body_id=1,
            kp_pos=1400.0,
            kd_pos=12.0,
            f_max=10.0,
            kp_rot=50.0,
            kd_rot=0.8,
            tau_max=3.0,
            target_slice=0,
        ),
        CompliantWristServo(
            body_id=2,
            kp_pos=1400.0,
            kd_pos=12.0,
            f_max=10.0,
            kp_rot=50.0,
            kd_rot=0.8,
            tau_max=3.0,
            target_slice=12,
        ),
    )

    snaps = (8, 16, 26, 36, 44)
    manifest = HOISceneManifest(
        scene_id="hoi_soft_pad_rigid_twist",
        tier=2,
        group="hoi_soft_contact",
        title="HOI L2-MVP #2: Soft Silicone Tet Finger Pads Squeeze, Lift & Twist Dynamic ABD Prism",
        energy_contract="ipc_hoi_two_way",
        dat_enabled=True,
        families=("abd", "tet"),
        stress_axes=("grasp_force_closure", "two_way_rigid_deform", "friction_viscosity", "conditioning"),
        seed=1002,
        dt=dt,
        num_frames=num_frames,
        snapshot_frames=tuple(f for f in snaps if f < num_frames),
        material_params={
            "friction": friction,
            "pad_youngs": pad_youngs,
            "pad_poisson": pad_poisson,
            "object_mass": object_mass,
            "twist_deg": twist_deg,
            "d_hat": d_hat,
            "query_radius": 0.015,
            "dat_gamma": 0.85,
            "hold_start_frame": int(0.85 * num_frames),
        },
        implemented=True,
    )

    return HOIBenchProblem(
        manifest=manifest,
        abd=abd,
        tet=tet,
        body_samples_local=samples_loc,
        body_samples_weights=samples_w,
        body_pair_contacts=(),
        tet_body_contacts=(
            TetBodyContact(tet_vids=inner_vids, tet_weights=inner_weights, body_id=0, friction=friction),
        ),
        table_y=0.0,
        table_friction=0.30,
        table_body_ids=(0,),
        wrist_servos=wrist_servos,
        servo_target_fn=servo_target_fn,
        initial_q_abd=q0,
        object_body_id=0,
        object_char_size_m=0.056,
        d_hat=d_hat,
        contact_k=1.8e4,
        barrier_eps=0.05,
        friction_eps=0.0025,
        dat_gamma=0.85,
        extra_metadata={
            "negative_control": False,
            "hold_start_frame": int(0.85 * num_frames),
            "l_inner_vids": l_inner_vids,
            "r_inner_vids": r_inner_vids,
            "l_outer_vids": l_outer_vids,
            "r_outer_vids": r_outer_vids,
        },
    )


# ---------------------------------------------------------------------------
# Scene 3: Compliant PD Wrist Peg-in-Hole Insertion with Chamfer & Narrow Slot
# ---------------------------------------------------------------------------


def build_hoi_peg_in_hole_compliant(
    device: torch.device | str = "cuda",
    *,
    friction: float = 0.25,
    misalign_deg: float = 4.0,
    lateral_offset_m: float = 0.003,
    slot_clearance_m: float = 0.004,
    kp_pos: float = 450.0,
    kp_rot: float = 5.0,
    num_frames: int = 48,
    dt: float = 1.0 / 60.0,
) -> HOIBenchProblem:
    """Build L2-MVP #3: Misaligned dynamic ABD peg guided by compliant PD+limit wrist into narrow chamfered slot."""
    dev = torch.device(device)
    d_hat = 0.0025
    peg_w = 0.030
    peg_h = 0.080
    peg_ext = (peg_w, peg_h, peg_w)
    extents = torch.tensor([list(peg_ext)], dtype=torch.float64, device=dev)
    lengths = [0.05]
    masses = [0.18]

    abd = ABDSystem(
        lengths=lengths,
        masses=masses,
        extents=extents,
        kappa=2.5e7,
        dt=dt,
        gravity=9.81,
        dtype=torch.float64,
        device=dev,
    )

    # Vertical narrow slot walls (y in [0.0, 0.060], inner faces at x = +-(peg_w/2 + slot_clearance_m))
    slot_half = 0.5 * peg_w + slot_clearance_m
    wall_thick = 0.030
    wall_h = 0.060
    wall_d = 0.080
    eye_t = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    # 30-deg chamfer funnels at top of slot (y around 0.070)
    chamf_ang = math.radians(30.0)
    r_chamf_l = tuple(tuple(float(v) for v in row) for row in _rot_z(+chamf_ang))
    r_chamf_r = tuple(tuple(float(v) for v in row) for row in _rot_z(-chamf_ang))

    static_walls = (
        StaticOBBWall(
            center=(-(slot_half + 0.5 * wall_thick), 0.5 * wall_h, 0.0),
            rot=eye_t,
            half_extents=(0.5 * wall_thick, 0.5 * wall_h, 0.5 * wall_d),
            friction=friction,
        ),
        StaticOBBWall(
            center=(+(slot_half + 0.5 * wall_thick), 0.5 * wall_h, 0.0),
            rot=eye_t,
            half_extents=(0.5 * wall_thick, 0.5 * wall_h, 0.5 * wall_d),
            friction=friction,
        ),
        # Left & right top chamfer ramps
        StaticOBBWall(
            center=(-(slot_half + 0.017), wall_h + 0.010, 0.0),
            rot=r_chamf_l,
            half_extents=(0.010, 0.018, 0.5 * wall_d),
            friction=friction,
        ),
        StaticOBBWall(
            center=(+(slot_half + 0.017), wall_h + 0.010, 0.0),
            rot=r_chamf_r,
            half_extents=(0.010, 0.018, 0.5 * wall_d),
            friction=friction,
        ),
    )

    # Peg starts cleanly above chamfer entrance with lateral offset & tilt misalignment
    y_start = wall_h + 0.5 * peg_h + 0.016  # bottom of peg at y = 0.076, well above slot mouth
    y_end = 0.5 * peg_h + 0.008             # slides 52mm deep into narrow slot
    r_init = _rot_z(math.radians(misalign_deg))
    q0 = _abd_nodes_from_poses(
        centers=[(lateral_offset_m, y_start, 0.0)],
        rotations=[r_init],
        lengths=lengths,
        device=dev,
    )

    c_loc, w_a = box_surface_samples_with_area(extents[0], subdiv=3, dtype=torch.float64, device=dev)
    t_total = num_frames * dt

    def servo_target_fn(t: float) -> torch.Tensor:
        s = _smoothstep(t / max(0.85 * t_total, 1e-6))
        y_tgt = y_start + s * (y_end - y_start)
        # Wrist commands straight vertical insertion (slight offset remains so contact compliance must yield & align!)
        x_tgt = lateral_offset_m * (1.0 - 0.5 * s)
        r_flat = torch.eye(3, dtype=torch.float32).reshape(-1)
        return torch.cat((torch.tensor([x_tgt, y_tgt, 0.0], dtype=torch.float32), r_flat))

    wrist_servos = (
        CompliantWristServo(
            body_id=0,
            kp_pos=kp_pos,
            kd_pos=8.0,
            f_max=10.0,
            kp_rot=kp_rot,
            kd_rot=0.25,
            tau_max=0.60,
            target_slice=0,
            tilt_limit_deg=12.0,
            tilt_local_axis=(0.0, 1.0, 0.0),
            tilt_world_axis=(0.0, 1.0, 0.0),
            tilt_margin_deg=3.0,
            k_tilt_limit=300.0,
        ),
    )

    snaps = (8, 16, 24, 34, 42)
    manifest = HOISceneManifest(
        scene_id="hoi_peg_in_hole_compliant",
        tier=2,
        group="hoi_compliant_insert",
        title="HOI L2-MVP #3: Compliant PD Wrist Narrow-Tolerance Peg-in-Hole Insertion",
        energy_contract="ipc_hoi_two_way",
        dat_enabled=True,
        families=("abd",),
        stress_axes=("articulated_compliance", "dat_stress", "two_way_rigid_deform"),
        seed=1003,
        dt=dt,
        num_frames=num_frames,
        snapshot_frames=tuple(f for f in snaps if f < num_frames),
        material_params={
            "friction": friction,
            "misalign_deg": misalign_deg,
            "lateral_offset_m": lateral_offset_m,
            "slot_clearance_m": slot_clearance_m,
            "d_hat": d_hat,
            "query_radius": 0.012,
            "dat_gamma": 0.85,
            "negative_control": False,
        },
        implemented=True,
    )

    return HOIBenchProblem(
        manifest=manifest,
        abd=abd,
        tet=None,
        body_samples_local=[c_loc],
        body_samples_weights=[w_a],
        body_pair_contacts=(),
        static_walls=static_walls,
        table_y=0.0,
        table_friction=friction,
        table_body_ids=(0,),
        wrist_servos=wrist_servos,
        servo_target_fn=servo_target_fn,
        initial_q_abd=q0,
        object_body_id=0,
        object_char_size_m=peg_w,
        d_hat=d_hat,
        contact_k=1.8e4,
        barrier_eps=0.05,
        friction_eps=0.0025,
        dat_gamma=0.85,
        extra_metadata={
            "negative_control": False,
            "target_insert_depth_mm": (y_start - y_end) * 1000.0,
        },
    )


# ---------------------------------------------------------------------------
# Unified Scene Factory
# ---------------------------------------------------------------------------


def build_hoi_scene(scene_id: str, device: torch.device | str = "cuda", **overrides: Any) -> HOIBenchProblem:
    if scene_id == "hoi_rigid_block_grasp_lift":
        return build_hoi_grasp_lift(device=device, scene_id=scene_id, negative_control=False, **overrides)
    if scene_id == "hoi_canary_low_fric_slip":
        params: dict[str, Any] = {"friction": 0.08, "jaw_f_max": 5.0, "negative_control": True}
        params.update(overrides)
        return build_hoi_grasp_lift(device=device, scene_id=scene_id, **params)
    if scene_id == "hoi_soft_pad_rigid_twist":
        return build_hoi_soft_pad_rigid_twist(device=device, **overrides)
    if scene_id == "hoi_peg_in_hole_compliant":
        return build_hoi_peg_in_hole_compliant(device=device, **overrides)
    raise KeyError(f"Unknown HOI L2-MVP scene_id: {scene_id!r}. Available: {L2_MVP_SCENE_IDS}")
