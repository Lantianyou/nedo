"""User-Story HOI Scenes built strictly on the unified 4-family ``CoupledSystem`` stack.

Implements the first two real-world user-story scenarios on ``CoupledHOIBenchProblem``:
  * **US-1 (`story_dex_hand_inhand_reorient`)**:
    3-finger 9-DOF articulated dexterous hand (1 palm + 3 x 3 phalanges = 10 hand ABD bodies,
    9 ``RevoluteJoint`` + 9 unilateral C^2 ``JointLimit`` + 9 Huber ``JointPDServo``) with
    3 bonded soft silicone Neo-Hookean Tet fingertip pads manipulating a free dynamic ABD
    octagonal prism on a table (close -> lift -> ~90 deg in-hand reorient -> hold).
    Supports ``negative_control=True`` (``mu=0.08``) where the prism must physically slip out.
  * **US-2 (`story_soft_fingers_cloth_fold`)**:
    2 articulated ABD fingers (4 ``RevoluteJoint`` + ``JointLimit`` + ``JointPDServo``) with
    bonded soft silicone Neo-Hookean Tet fingertip pads pinching the edge of a 2-layer thin
    ``Cloth`` sheet on a table, lifting & folding the top layer across onto the other half,
    and explicitly opening & retreating upward to test clean release without sticking.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ..config import Material, PhysicsConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.abd import (
    ABDSystem,
    JointLimit,
    JointPDServo,
    RevoluteJoint,
)
from ..physics.abd.surface_ipc import ABDSurfaceMesh, SurfaceIPCConfig
from ..physics.coupled import BodyVertexCoupling, CoupledSystem
from ..scenes import _cuboid_tets
from .coupled_hoi import CoupledHOIBenchProblem
from .physics_hoi import HOISceneManifest

USER_STORY_SCENE_IDS: tuple[str, ...] = (
    "story_dex_hand_inhand_reorient",
    "story_soft_fingers_cloth_fold",
)


def _smoothstep(s: float) -> float:
    c = min(1.0, max(0.0, float(s)))
    return c * c * (3.0 - 2.0 * c)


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


def _unit_box_mesh(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented unit box [-0.5, 0.5]^3 vertices and triangle faces."""
    sub = max(1, int(subdivisions))
    mesh = ABDSurfaceMesh.from_boxes(
        torch.ones((1, 3), dtype=torch.float64), subdivisions=sub, dtype=torch.float64
    )
    return mesh.local_coords.cpu().numpy(), mesh.faces.cpu().numpy()


def _octagonal_prism_mesh(radius: float, height: float, n_sides: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented regular n-gonal prism centered at origin (axis along Y)."""
    hy = 0.5 * float(height)
    n = int(n_sides)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + math.pi / n
    # Vertices: 0..n-1 bottom ring, n..2n-1 top ring, 2n bottom center, 2n+1 top center
    verts = np.zeros((2 * n + 2, 3), dtype=np.float64)
    for i, a in enumerate(angles):
        x = radius * math.cos(a)
        z = radius * math.sin(a)
        verts[i] = (x, -hy, z)
        verts[n + i] = (x, +hy, z)
    verts[2 * n] = (0.0, -hy, 0.0)
    verts[2 * n + 1] = (0.0, +hy, 0.0)

    faces: list[tuple[int, int, int]] = []
    c_bot = 2 * n
    c_top = 2 * n + 1
    for i in range(n):
        j = (i + 1) % n
        # Outward normals verified via right-hand rule:
        # Side quad (bot_i, top_i, top_j, bot_j): (top_i - bot_i) x (bot_j - bot_i)
        # points radially outward because angle increases from +x toward +z (CW from +Y)
        faces.append((i, n + i, n + j))
        faces.append((i, n + j, j))
        # Bottom cap (-Y outward): (c_bot, i, j)
        faces.append((c_bot, i, j))
        # Top cap (+Y outward): (c_top, n + j, n + i)
        faces.append((c_top, n + j, n + i))
    faces_arr = np.asarray(faces, dtype=np.int64)
    # Verify outward winding against centroid (0, 0, 0)
    v0, v1, v2 = verts[faces_arr[:, 0]], verts[faces_arr[:, 1]], verts[faces_arr[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    cen = (v0 + v1 + v2) / 3.0
    flip = (nrm * cen).sum(axis=-1) < 0.0
    if bool(flip.any()):
        faces_arr[flip] = faces_arr[flip][:, [0, 2, 1]]
    return verts, faces_arr


def _assemble_abd_surface_mesh(
    per_body_meshes: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> ABDSurfaceMesh:
    """Assemble heterogeneous per-body local meshes into one unified ``ABDSurfaceMesh``."""
    bid_parts: list[torch.Tensor] = []
    loc_parts: list[torch.Tensor] = []
    face_parts: list[torch.Tensor] = []
    v_off = 0
    for b, (verts_np, faces_np) in enumerate(per_body_meshes):
        nv = len(verts_np)
        bid_parts.append(torch.full((nv,), b, dtype=torch.int64, device=device))
        loc_parts.append(torch.as_tensor(verts_np, dtype=torch.float64, device=device))
        face_parts.append(torch.as_tensor(faces_np, dtype=torch.int64, device=device) + v_off)
        v_off += nv
    return ABDSurfaceMesh(
        body_ids=torch.cat(bid_parts, dim=0),
        local_coords=torch.cat(loc_parts, dim=0),
        faces=torch.cat(face_parts, dim=0),
    )


def _make_tet_pad_grid(
    nx: int,
    ny: int,
    nz: int,
    size_xyz: tuple[float, float, float],
    center_local: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a Kuhn-split cuboid tet mesh centered at ``center_local`` with given extents."""
    rest_unit, tets = _cuboid_tets(nx, ny, nz, 1.0)
    scale = np.array([size_xyz[0] / nx, size_xyz[1] / ny, size_xyz[2] / nz], dtype=np.float64)
    verts = rest_unit * scale[None, :]
    verts -= 0.5 * np.array(size_xyz, dtype=np.float64)[None, :]
    verts += np.asarray(center_local, dtype=np.float64)[None, :]
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int64).reshape(nx + 1, ny + 1, nz + 1)
    return verts, tets.astype(np.int64), ids


# ---------------------------------------------------------------------------
# US-1: 3-Finger 9-DOF Dexterous Hand In-Hand Reorientation (~408 nodes)
# ---------------------------------------------------------------------------


def build_story_dex_hand_inhand_reorient(
    device: torch.device | str = "cuda",
    *,
    num_frames: int = 72,
    dt: float = 1.0 / 60.0,
    negative_control: bool = False,
    friction: float | None = None,
    pad_cells: tuple[int, int, int] = (5, 4, 3),
    enable_rigid_dat: bool = True,
) -> CoupledHOIBenchProblem:
    """Build US-1: 3-finger 9-DOF articulated hand with soft Tet pads reorienting an ABD prism.

    Topology (default ``pad_cells=(5, 4, 3)``):
      * 12 ABD bodies = 48 ABD nodes:
        - Body 0: Table (pinned)
        - Body 1: Palm (pinned with smooth wrist lift trajectory)
        - Bodies 2..4, 5..7, 8..10: 3 fingers x (Proximal, Middle, Distal) = 9 dynamic bodies
        - Body 11: Free dynamic ABD octagonal prism (radius=0.028m, height=0.056m)
      * 9 ``RevoluteJoint`` + 9 unilateral C^2 ``JointLimit`` + 9 Huber ``JointPDServo``:
        - Per finger: MCP yaw (around +Y), PIP radial flexion, DIP radial flexion
      * 3 Neo-Hookean Tet silicone pads (``5x4x3`` cells = 120 verts each -> 360 Tet nodes)
        bonded to the 3 distal phalanges via ``BodyVertexCoupling``.
      * Total nodes = 48 + 360 = **408 nodes** (within 350-480 target).
    """
    dev = torch.device(device)
    mu = float(friction if friction is not None else (0.08 if negative_control else 0.75))
    d_hat = 0.0025
    ipc_k = 1.8e5

    # Geometric dimensions (metres, SI)
    # Link boxes are slightly shorter than joint-to-joint spans (knuckle clearance >= 4mm > d_hat)
    # so adjacent phalanges never rub or hit zero-distance singularities at the hinge pivots.
    table_ext = (0.32, 0.020, 0.32)
    palm_ext = (0.058, 0.014, 0.058)
    l_prox, h_prox, w_prox = 0.035, 0.010, 0.010
    l_mid, w_mid, t_mid = 0.042, 0.010, 0.010
    l_dist, w_dist, t_dist = 0.042, 0.010, 0.012
    box_prox_l = 0.027
    box_mid_l = 0.032
    box_dist_l = 0.034

    prism_r = 0.028
    prism_h = 0.056
    y_prism0 = 0.5 * prism_h + 0.0022  # 2.2mm above table top y=0 (zero penetration, inside d_hat=2.5mm)

    y_palm0 = 0.130
    r_mcp = 0.020
    y_prox = y_palm0 - 0.016  # 0.114 (palm bottom 0.123, prox top 0.119 -> 4mm clearance)
    r_pip0 = r_mcp + l_prox   # 0.055 (inner pad face at r = 0.0352 -> 7.2mm clear of prism r=0.028)
    y_pip0 = y_prox - 0.007   # 0.107
    y_mid0 = y_pip0 - 0.5 * l_mid   # 0.086
    y_dip0 = y_pip0 - l_mid         # 0.065
    y_dist0 = y_dip0 - 0.5 * l_dist  # 0.044 (distal box spans y in [0.027, 0.061])

    # Build 12 ABD bodies
    centers: list[tuple[float, float, float]] = [
        (0.0, -0.5 * table_ext[1], 0.0),  # Body 0: table
        (0.0, y_palm0, 0.0),              # Body 1: palm
    ]
    rotations: list[np.ndarray] = [
        np.eye(3, dtype=np.float64),
        np.eye(3, dtype=np.float64),
    ]
    extents_list: list[tuple[float, float, float]] = [
        table_ext,
        palm_ext,
    ]
    masses_list: list[float] = [5.0, 0.50]
    lengths_list: list[float] = [0.16, 0.05]
    body_roles: list[str] = ["table", "palm"]

    finger_phis = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    finger_frames: list[np.ndarray] = []

    for k, phi in enumerate(finger_phis):
        c_p, s_p = math.cos(phi), math.sin(phi)
        r_hat = np.array([c_p, 0.0, s_p], dtype=np.float64)
        y_hat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t_hat = np.array([-s_p, 0.0, c_p], dtype=np.float64)  # r_hat x y_hat = t_hat (det = +1)
        rot_k = np.column_stack((r_hat, y_hat, t_hat))
        finger_frames.append(rot_k)

        # Proximal (Body 2 + 3k)
        c_prox = (r_mcp + 0.5 * l_prox) * r_hat + np.array([0.0, y_prox, 0.0])
        centers.append((float(c_prox[0]), float(c_prox[1]), float(c_prox[2])))
        rotations.append(rot_k)
        extents_list.append((box_prox_l, h_prox, w_prox))
        masses_list.append(0.045)
        lengths_list.append(0.04)
        body_roles.append(f"finger{k}_prox")

        # Middle (Body 3 + 3k)
        c_mid = r_pip0 * r_hat + np.array([0.0, y_mid0, 0.0])
        centers.append((float(c_mid[0]), float(c_mid[1]), float(c_mid[2])))
        rotations.append(rot_k)
        extents_list.append((w_mid, box_mid_l, t_mid))
        masses_list.append(0.040)
        lengths_list.append(0.04)
        body_roles.append(f"finger{k}_mid")

        # Distal (Body 4 + 3k)
        c_dist = r_pip0 * r_hat + np.array([0.0, y_dist0, 0.0])
        centers.append((float(c_dist[0]), float(c_dist[1]), float(c_dist[2])))
        rotations.append(rot_k)
        extents_list.append((w_dist, box_dist_l, t_dist))
        masses_list.append(0.040)
        lengths_list.append(0.04)
        body_roles.append(f"finger{k}_dist")

    # Body 11: Free dynamic ABD octagonal prism (m=0.16kg -> mg=1.57N; calibrated so mu=0.08 slips!)
    obj_bid = 11
    centers.append((0.0, y_prism0, 0.0))
    rotations.append(np.eye(3, dtype=np.float64))
    extents_list.append((2.0 * prism_r, prism_h, 2.0 * prism_r))
    masses_list.append(0.16)
    lengths_list.append(0.05)
    body_roles.append("object")

    n_bodies = len(centers)
    assert n_bodies == 12
    q0_abd = _abd_nodes_from_poses(centers, rotations, lengths_list, dev)

    # Pin Body 0 (table) and Body 1 (palm)
    pinned_abd = torch.zeros(n_bodies * 4, dtype=torch.bool, device=dev)
    pinned_abd[0:8] = True

    # Build 9 RevoluteJoints + 9 JointLimits + 9 JointPDServos
    k_joint = 6.0e4
    k_axis = 4.0e4
    k_lim = 1.2e4
    joints: list[Any] = []

    for k in range(3):
        b_prox = 2 + 3 * k
        b_mid = 3 + 3 * k
        b_dist = 4 + 3 * k
        rot_k = finger_frames[k]

        # 1. MCP Yaw joint (Proximal <-> Palm, axis = +Y)
        anchor_palm = rot_k @ np.array([r_mcp, y_prox - y_palm0, 0.0], dtype=np.float64)
        ref_palm = rot_k[:, 0]  # radial outward vector in palm frame
        j_mcp = RevoluteJoint(
            body_a=[b_prox],
            local_a=[[-0.5 * l_prox, 0.0, 0.0]],
            axis_a=[[0.0, 1.0, 0.0]],
            stiffness=k_joint,
            stiffness_axis=k_axis,
            body_b=[1],
            local_b=[anchor_palm.tolist()],
            axis_b=[[0.0, 1.0, 0.0]],
            ref_a=[[1.0, 0.0, 0.0]],
            ref_b=[ref_palm.tolist()],
            dtype=torch.float32,
            device=dev,
        )
        lim_mcp = JointLimit.for_revolute(j_mcp, lower=-0.45, upper=1.95, stiffness=k_lim, barrier="cubic")
        srv_mcp = JointPDServo.for_revolute(
            j_mcp, target=0.0, kp=24.0, kd=0.7, prev_angle=0.0, dt=dt, tau_max=1.2,
        )

        # 2. PIP Flexion joint (Middle <-> Proximal, axis = -Z so +angle flexes radially INWARD)
        j_pip = RevoluteJoint(
            body_a=[b_mid],
            local_a=[[0.0, +0.5 * l_mid, 0.0]],
            axis_a=[[0.0, 0.0, -1.0]],
            stiffness=k_joint,
            stiffness_axis=k_axis,
            body_b=[b_prox],
            local_b=[[+0.5 * l_prox, y_pip0 - y_prox, 0.0]],
            axis_b=[[0.0, 0.0, -1.0]],
            ref_a=[[0.0, -1.0, 0.0]],
            ref_b=[[0.0, -1.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        lim_pip = JointLimit.for_revolute(j_pip, lower=-0.55, upper=1.25, stiffness=k_lim, barrier="cubic")
        # Calibrated Huber torque cap: F_n ~ tau_max / 0.055m ~ 3.6N per finger
        # -> 3 * 0.08 * 3.6 = 0.87N < mg=1.57N (MUST slip!), 3 * 0.75 * 3.6 = 8.1N >> mg (firm grasp!)
        srv_pip = JointPDServo.for_revolute(
            j_pip, target=0.0, kp=22.0, kd=0.55, prev_angle=0.0, dt=dt, tau_max=0.20,
        )

        # 3. DIP Flexion joint (Distal <-> Middle, axis = -Z so +angle flexes radially INWARD)
        j_dip = RevoluteJoint(
            body_a=[b_dist],
            local_a=[[0.0, +0.5 * l_dist, 0.0]],
            axis_a=[[0.0, 0.0, -1.0]],
            stiffness=k_joint,
            stiffness_axis=k_axis,
            body_b=[b_mid],
            local_b=[[0.0, -0.5 * l_mid, 0.0]],
            axis_b=[[0.0, 0.0, -1.0]],
            ref_a=[[0.0, -1.0, 0.0]],
            ref_b=[[0.0, -1.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        lim_dip = JointLimit.for_revolute(j_dip, lower=-0.85, upper=1.10, stiffness=k_lim, barrier="cubic")
        srv_dip = JointPDServo.for_revolute(
            j_dip, target=0.0, kp=18.0, kd=0.45, prev_angle=0.0, dt=dt, tau_max=0.16,
        )

        joints.extend([j_mcp, lim_mcp, srv_mcp, j_pip, lim_pip, srv_pip, j_dip, lim_dip, srv_dip])

    abd = ABDSystem(
        lengths=torch.tensor(lengths_list, dtype=torch.float32, device=dev),
        masses=torch.tensor(masses_list, dtype=torch.float32, device=dev),
        extents=torch.tensor(extents_list, dtype=torch.float32, device=dev),
        kappa=torch.full((n_bodies,), 4.0e6, dtype=torch.float32, device=dev),
        dt=dt,
        gravity=9.81,
        joints=joints,
        pinned=pinned_abd,
        dtype=torch.float32,
        device=dev,
    )

    # Embedded heterogeneous ABD surface meshes (subdivided table, box hand links, octagonal prism!)
    box_u1_v, box_u1_f = _unit_box_mesh(subdivisions=1)
    box_u2_v, box_u2_f = _unit_box_mesh(subdivisions=2)
    per_body_meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for b in range(n_bodies):
        if b == 0:
            per_body_meshes.append((box_u2_v * np.asarray(extents_list[b])[None, :], box_u2_f))
        elif b == obj_bid:
            per_body_meshes.append(_octagonal_prism_mesh(prism_r, prism_h, n_sides=8))
        else:
            per_body_meshes.append((box_u1_v * np.asarray(extents_list[b])[None, :], box_u1_f))
    abd_surface = _assemble_abd_surface_mesh(per_body_meshes, dev)

    # Build 3 soft silicone Neo-Hookean Tet fingertip pads bonded to the 3 distal phalanges
    px, py, pz = pad_cells
    pad_size = (0.012, 0.028, 0.022)  # radial thickness, height, tangential width
    pad_gap_from_dist = 0.0028        # >= d_hat=0.0025m -> zero initial penetration & zero spurious IPC
    pad_local_x = -(0.5 * w_dist + pad_gap_from_dist + 0.5 * pad_size[0])  # -(0.005 + 0.0028 + 0.006) = -0.0138
    pad_local_y = -0.005  # pad centered at world y = 0.038 (spans [0.024, 0.052], right on prism middle)

    tet_v_parts: list[np.ndarray] = []
    tet_t_parts: list[np.ndarray] = []
    bv_bodies: list[int] = []
    bv_locals: list[np.ndarray] = []
    bv_vids: list[int] = []
    pad_slices: list[tuple[int, int]] = []

    abd_n_nodes = n_bodies * 4
    tet_v_off = 0
    for k in range(3):
        b_dist = 4 + 3 * k
        rot_k = finger_frames[k]
        c_dist = np.asarray(centers[b_dist], dtype=np.float64)

        v_loc, t_loc, ids_grid = _make_tet_pad_grid(
            px, py, pz, pad_size, (pad_local_x, pad_local_y, 0.0)
        )
        v_world = c_dist[None, :] + v_loc @ rot_k.T
        tet_v_parts.append(v_world)
        tet_t_parts.append(t_loc + tet_v_off)
        pad_slices.append((tet_v_off, tet_v_off + len(v_loc)))

        # Bond outer +x face (ix == px) of each pad to its distal ABD link
        back_idx = ids_grid[px, :, :].reshape(-1)
        for loc_i in back_idx:
            bv_bodies.append(b_dist)
            bv_locals.append(v_loc[loc_i])
            bv_vids.append(abd_n_nodes + tet_v_off + int(loc_i))
        tet_v_off += len(v_loc)

    tet_rest = torch.as_tensor(np.concatenate(tet_v_parts, axis=0), dtype=torch.float32, device=dev)
    tet_tets = torch.as_tensor(np.concatenate(tet_t_parts, axis=0), dtype=torch.int64, device=dev)
    n_tets = int(tet_tets.shape[0])
    # Soft silicone rubber: E = 45 kPa, nu = 0.42, rho = 1100 kg/m^3
    e_sil = 4.5e4
    nu_sil = 0.42
    mu_sil = e_sil / (2.0 * (1.0 + nu_sil))
    lam_sil = e_sil * nu_sil / ((1.0 + nu_sil) * (1.0 - 2.0 * nu_sil))
    tet_sys = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tet_tets,
        tet_mu=torch.full((n_tets,), mu_sil, dtype=torch.float32, device=dev),
        tet_lam=torch.full((n_tets,), lam_sil, dtype=torch.float32, device=dev),
        tet_density=torch.full((n_tets,), 1100.0, dtype=torch.float32, device=dev),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=dev),
        dt=dt,
        gravity=9.81,
        has_ground=False,
        ground_y=0.0,
        ground_k=0.0,  # All table contact handled through unified SurfaceIPC + RigidConsistentDAT
    )

    bv_coupling = BodyVertexCoupling(
        body_idx=torch.tensor(bv_bodies, dtype=torch.int64, device=dev),
        local_a=torch.as_tensor(np.asarray(bv_locals, dtype=np.float64), dtype=torch.float32, device=dev),
        vertex_idx=torch.tensor(bv_vids, dtype=torch.int64, device=dev),
        stiffness=torch.full((len(bv_bodies),), 3.5e4, dtype=torch.float32, device=dev),
    )

    surf_ipc = SurfaceIPCConfig(
        d_hat=d_hat,
        stiffness=ipc_k,
        barrier_eps=1e-2,
        friction=mu,
        friction_eps=1.0e-3,
        area_weighted=True,
        use_ee_mollifier=True,
        self_contact=False,  # 3 distinct pads + 12 ABD bodies; inter-body/inter-domain contact active
    )
    dat_q_rad = max(0.010, 4.0 * d_hat)
    system = CoupledSystem(
        name="story_dex_hand_inhand_reorient" + ("_neg_low_mu" if negative_control else ""),
        dt=dt,
        device=dev,
        abd=abd,
        abd_x0=q0_abd,
        tet=tet_sys,
        body_vertex_couplings=[bv_coupling],
        surface_ipc=surf_ipc,
        abd_surface=abd_surface,
        enable_rigid_dat=enable_rigid_dat,
        dat_query_radius=dat_q_rad,
        dat_gamma=0.85,
        dat_max_reproject_passes=3,
        stiffness_span=4.0e6 / mu_sil,
        mass_ratio=0.50 / 0.040,
        combination="abd+tet+surface_ipc+joints+servos",
    )

    # 4-phase 60Hz trajectory:
    #   [0.00, 0.25] Close & pinch prism with 3 soft silicone pads
    #   [0.25, 0.48] Lift palm upward +42mm off table
    #   [0.48, 0.85] Coordinated 3-finger MCP yaw (~100 deg) with analytical PIP/DIP radial compensation
    #   [0.85, 1.00] Hold steady
    t_total = num_frames * dt
    t1 = 0.25 * t_total
    t2 = 0.48 * t_total
    t3 = 0.85 * t_total

    pin_rest = system.initial_positions[system.pinned].clone()
    lift_height = 0.042

    def pins_fn(t: float) -> torch.Tensor:
        out = pin_rest.clone()
        s_lift = _smoothstep((t - t1) / max(t2 - t1, 1e-6))
        # Indices 0..3 are table (fixed); indices 4..7 are palm (lifted smoothly along +Y)
        out[4:8, 1] = pin_rest[4:8, 1] + float(s_lift * lift_height)
        return out

    # Target angles for each finger's (MCP_yaw, PIP_flex, DIP_flex):
    # At rest, inner pad face is at r = 0.055 - 0.0198 = 0.0352m; prism radius is 0.028m (gap 7.2mm).
    # Pinch: PIP = +0.28 rad, DIP = -0.25 rad keeps the distal pad strictly vertical (zero geometric
    # wedging!) while translating inward ~ 0.042*sin(0.28) = 11.6mm (~4.4mm virtual squeeze -> Huber
    # servo saturates cleanly at tau_max=0.20 N*m!).
    # During MCP yaw 0 -> 1.75 rad (~100 deg), r_pip(theta_1) shrinks, so PIP relaxes analytically
    # while DIP counter-rotates to keep the distal pad parallel to the prism wall!
    pip_pinch = 0.28
    dip_pinch = -0.25
    mcp_rot_goal = 1.75  # ~100 deg MCP swing -> ~85-95 deg in-hand prism yaw!

    def servo_target_fn(t: float) -> list[tuple[float, float]]:
        s_close = _smoothstep(t / max(t1, 1e-6))
        s_rot = _smoothstep((t - t2) / max(t3 - t2, 1e-6))

        theta_mcp = s_rot * mcp_rot_goal
        r_pip_now = math.sqrt(r_mcp * r_mcp + l_prox * l_prox + 2.0 * r_mcp * l_prox * math.cos(theta_mcp))
        dr_shrink = r_pip0 - r_pip_now  # >= 0
        pip_comp = min(0.50, dr_shrink / max(l_mid, 1e-4))
        theta_pip = s_close * pip_pinch - pip_comp
        theta_dip = s_close * dip_pinch + 0.90 * pip_comp

        targets: list[tuple[float, float]] = []
        for _k in range(3):
            targets.append((theta_mcp, 0.0))
            targets.append((theta_pip, 0.0))
            targets.append((theta_dip, 0.0))
        return targets

    scene_id = "story_dex_hand_inhand_reorient_neg" if negative_control else "story_dex_hand_inhand_reorient"
    manifest = HOISceneManifest(
        scene_id=scene_id,
        tier=2,
        group="hoi_canary_neg" if negative_control else "hoi_user_story",
        title=(
            "US-1 Negative Control: 3-Finger Hand Low-Friction Slip (mu=0.08)"
            if negative_control
            else "US-1: 3-Finger 9-DOF Dexterous Hand In-Hand Prism Reorientation"
        ),
        stress_axes=(
            ("friction_viscosity", "grasp_force_closure", "articulated_compliance", "two_way_rigid_deform")
            if negative_control
            else ("two_way_rigid_deform", "articulated_compliance", "grasp_force_closure", "dat_stress")
        ),
        families=("abd", "tet"),
        seed=101 if not negative_control else 102,
        dt=dt,
        num_frames=num_frames,
        energy_contract="ipc_surface_coupled",
        dat_enabled=enable_rigid_dat,
        material_params={
            "d_hat": d_hat,
            "ipc_stiffness": ipc_k,
            "friction": mu,
            "tet_youngs_pa": e_sil,
            "tet_poisson": nu_sil,
            "query_radius": dat_q_rad,
            "dat_gamma": 0.85,
            "negative_control": bool(negative_control),
            "num_nodes": system.num_nodes,
        },
        snapshot_frames=(0, 18, 34, 54, num_frames - 1),
    )

    return CoupledHOIBenchProblem(
        manifest=manifest,
        system=system,
        servo_target_fn=servo_target_fn,
        pins_fn=pins_fn,
        object_body_id=obj_bid,
        finger_pad_tet_slices=tuple(pad_slices),
        body_roles=tuple(body_roles),
        validate_init_penetration=True,
    )


# ---------------------------------------------------------------------------
# US-2: 2 Soft-Tipped Fingers Pinch-Fold 2-Layer Cloth & Release (~490 nodes)
# ---------------------------------------------------------------------------


def _build_two_layer_cloth_with_upturned_tab(
    nx: int,
    nz: int,
    *,
    length_x: float,
    width_z: float,
    y_bot: float,
    y_top: float,
    tab_cols: int = 3,
    tab_arc_angle: float = 0.48 * math.pi,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int], tuple[int, ...]]:
    """Build two flat rest cloth sheets + initial positions where the top sheet's +x edge curls up.

    The upturned arc preserves exact edge arc-length ``ds = dx`` so initial membrane strain is zero.
    """
    xs = np.linspace(-0.5 * length_x, +0.5 * length_x, nx, dtype=np.float64)
    zs = np.linspace(-0.5 * width_z, +0.5 * width_z, nz, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")  # (nx, nz)
    n_one = nx * nz

    # Build two cloth sheets: Layer 0 flat on table; Layer 1 smoothly curls upward on its rightmost
    # `tab_cols` with exact arc-length mapping. Setting Layer 1 rest=x0 on the gentle edge tab
    # avoids violent elastic snap-back at t=0 so gravity alone acts during the 4-frame pinch closure.
    rest_l0 = np.stack((gx, np.full_like(gx, y_bot), gz), axis=-1).reshape(-1, 3)
    x0_l1_grid = np.stack((gx, np.full_like(gx, y_top), gz), axis=-1).copy()
    i_bend = max(1, nx - 1 - int(tab_cols))
    x_hinge = float(xs[i_bend])
    arc_total = float(xs[-1] - x_hinge)
    r_bend = arc_total / max(float(tab_arc_angle), 1e-6)
    for i in range(i_bend + 1, nx):
        s = float(xs[i] - x_hinge)
        theta = s / r_bend
        x0_l1_grid[i, :, 0] = x_hinge + r_bend * math.sin(theta)
        x0_l1_grid[i, :, 1] = y_top + r_bend * (1.0 - math.cos(theta))
    x0_all = np.concatenate((rest_l0.copy(), x0_l1_grid.reshape(-1, 3)), axis=0)
    # Use flat rest for the main sheet and stress-free initial shape for the upturned corner tab
    rest_all = x0_all.copy()

    # Triangle connectivity for one sheet, duplicated for Layer 1
    a = np.arange(n_one, dtype=np.int64).reshape(nx, nz)[:-1, :-1].ravel()
    b = a + nz
    tri_one = np.stack((np.stack((a, b + 1, b), axis=1), np.stack((a, a + 1, b + 1), axis=1)), axis=1).reshape(-1, 3)
    faces_all = np.concatenate((tri_one, tri_one + n_one), axis=0)

    # Track the pinched center-right edge vertices of the top layer (last column, central z rows)
    mid_z = nz // 2
    tracked = tuple(
        int(n_one + (nx - 1) * nz + j)
        for j in range(max(0, mid_z - 1), min(nz, mid_z + 2))
    )
    return rest_all, x0_all, faces_all, (n_one, n_one), tracked


def build_story_soft_fingers_cloth_fold(
    device: torch.device | str = "cuda",
    *,
    num_frames: int = 72,
    dt: float = 1.0 / 60.0,
    cloth_res: tuple[int, int] = (13, 13),
    pad_cells: tuple[int, int, int] = (3, 3, 3),
    friction: float = 0.85,
    enable_rigid_dat: bool = True,
) -> CoupledHOIBenchProblem:
    """Build US-2: 2 soft-tipped articulated ABD fingers pinch-folding a 2-layer cloth + release.

    Topology (default ``cloth_res=(13, 13)``, ``pad_cells=(3, 3, 3)``):
      * 6 ABD bodies = 24 ABD nodes:
        - Body 0: Table (pinned)
        - Body 1: Wrist carrier (pinned with smooth pinch -> lift-fold -> release -> retreat path)
        - Bodies 2, 3: Left finger (Proximal, Distal)
        - Bodies 4, 5: Right finger (Proximal, Distal)
      * 4 ``RevoluteJoint`` + 4 unilateral C^2 ``JointLimit`` + 4 Huber ``JointPDServo``
      * 2 Neo-Hookean Tet silicone fingerpads (``3x3x3`` cells = 64 verts each -> 128 Tet nodes)
        bonded to the 2 distal phalanges via ``BodyVertexCoupling``.
      * 2-layer thin ``Cloth`` (2 x ``13x13`` = 338 Cloth nodes) with self_contact=True.
      * Total nodes = 24 + 128 + 338 = **490 nodes** (within 450-550 target).
    """
    dev = torch.device(device)
    d_hat = 0.0020
    ipc_k = 1.4e5

    nx_c, nz_c = cloth_res
    cloth_lx, cloth_wz = 0.16, 0.14
    y_layer0 = 0.0024  # 2.4mm above table top y=0 (> d_hat=2.0mm)
    y_layer1 = 0.0052  # 2.8mm above Layer 0 (> d_hat=2.0mm)

    rest_cloth_np, x0_cloth_np, faces_cloth_np, layer_sizes, tracked_ids = (
        _build_two_layer_cloth_with_upturned_tab(
            nx_c,
            nz_c,
            length_x=cloth_lx,
            width_z=cloth_wz,
            y_bot=y_layer0,
            y_top=y_layer1,
            tab_cols=3,
            tab_arc_angle=0.48 * math.pi,
        )
    )

    # Locate the upturned cloth tab's upper segment (col -2 to col -1) so open pads straddle it with >= 3mm gap
    n_one = layer_sizes[0]
    top_edge_pts = x0_cloth_np[n_one + (nx_c - 1) * nz_c : n_one + nx_c * nz_c]
    prev_edge_pts = x0_cloth_np[n_one + (nx_c - 2) * nz_c : n_one + (nx_c - 1) * nz_c]
    x_tab_hi = float(top_edge_pts[:, 0].mean())
    x_tab_lo = float(prev_edge_pts[:, 0].mean())
    x_tab = 0.5 * (x_tab_lo + x_tab_hi)
    y_tab_tip = float(top_edge_pts[:, 1].max())
    y_tab_mid = float(prev_edge_pts[:, 1].mean())

    # ABD geometry (with >= 4mm knuckle clearance > d_hat between consecutive links)
    table_ext = (0.36, 0.020, 0.36)
    wrist_ext = (0.068, 0.014, 0.034)
    l_prox, w_prox, t_prox = 0.036, 0.010, 0.016
    l_dist, w_dist, t_dist = 0.036, 0.010, 0.018
    box_prox_l = 0.028
    box_dist_l = 0.028

    # Pad height 18mm centered at y_pad = 0.0265m -> spans [17.5mm, 35.5mm], cleanly straddling
    # the upturned tab's upper segment without intersecting the curved lower knee!
    y_pad_center = max(y_tab_mid + 0.009, y_tab_tip - 0.0035)
    y_dist_center = y_pad_center + 0.004
    y_dip0 = y_dist_center + 0.5 * l_dist
    y_mid_prox = y_dip0 + 0.5 * l_prox
    y_mcp0 = y_dip0 + l_prox
    y_wrist0 = y_mcp0 + 0.013  # wrist bottom clears proximal top by >= 6mm

    # Inner pad face clearance >= 2.6mm (> d_hat=2.0mm) on each side of the upper tab segment
    half_tab_span = 0.5 * abs(x_tab_hi - x_tab_lo)
    finger_hx = 0.0164 + half_tab_span + 0.0026

    centers: list[tuple[float, float, float]] = [
        (0.0, -0.5 * table_ext[1], 0.0),          # Body 0: table
        (x_tab, y_wrist0, 0.0),                   # Body 1: wrist carrier
        (x_tab - finger_hx, y_mid_prox, 0.0),     # Body 2: Left proximal
        (x_tab - finger_hx, y_dist_center, 0.0),  # Body 3: Left distal
        (x_tab + finger_hx, y_mid_prox, 0.0),     # Body 4: Right proximal
        (x_tab + finger_hx, y_dist_center, 0.0),  # Body 5: Right distal
    ]
    eye3 = np.eye(3, dtype=np.float64)
    rotations = [eye3 for _ in range(6)]
    extents_list = [
        table_ext,
        wrist_ext,
        (w_prox, box_prox_l, t_prox),
        (w_dist, box_dist_l, t_dist),
        (w_prox, box_prox_l, t_prox),
        (w_dist, box_dist_l, t_dist),
    ]
    masses_list = [5.0, 0.40, 0.035, 0.035, 0.035, 0.035]
    lengths_list = [0.18, 0.05, 0.036, 0.036, 0.036, 0.036]
    body_roles = ("table", "wrist", "fingerL_prox", "fingerL_dist", "fingerR_prox", "fingerR_dist")

    q0_abd = _abd_nodes_from_poses(centers, rotations, lengths_list, dev)
    pinned_abd = torch.zeros(6 * 4, dtype=torch.bool, device=dev)
    pinned_abd[0:8] = True  # Pin table & wrist (wrist moves smoothly via pins_fn)

    # 4 RevoluteJoints + 4 JointLimits + 4 JointPDServos
    # Sign convention:
    #   Left finger (x < x_tab): axis = +Z, ref = (0, -1, 0) -> axis x ref = (+1, 0, 0) = INWARD (+x)!
    #   Right finger (x > x_tab): axis = -Z, ref = (0, -1, 0) -> axis x ref = (-1, 0, 0) = INWARD (-x)!
    # So +theta ALWAYS closes both fingers symmetrically inward onto the cloth, and -theta opens!
    k_joint = 5.0e4
    k_axis = 3.5e4
    k_lim = 1.0e4
    joints: list[Any] = []

    for side_idx, (b_p, b_d, x_off, z_sign) in enumerate(((2, 3, -finger_hx, +1.0), (4, 5, +finger_hx, -1.0))):
        del side_idx
        ax = [[0.0, 0.0, z_sign]]
        j_mcp = RevoluteJoint(
            body_a=[b_p],
            local_a=[[0.0, +0.5 * l_prox, 0.0]],
            axis_a=ax,
            stiffness=k_joint,
            stiffness_axis=k_axis,
            body_b=[1],
            local_b=[[x_off, y_mcp0 - y_wrist0, 0.0]],
            axis_b=ax,
            ref_a=[[0.0, -1.0, 0.0]],
            ref_b=[[0.0, -1.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        lim_mcp = JointLimit.for_revolute(j_mcp, lower=-0.55, upper=0.65, stiffness=k_lim, barrier="cubic")
        srv_mcp = JointPDServo.for_revolute(
            j_mcp, target=0.0, kp=58.0, kd=1.2, prev_angle=0.0, dt=dt, tau_max=2.8,
        )

        j_dip = RevoluteJoint(
            body_a=[b_d],
            local_a=[[0.0, +0.5 * l_dist, 0.0]],
            axis_a=ax,
            stiffness=k_joint,
            stiffness_axis=k_axis,
            body_b=[b_p],
            local_b=[[0.0, -0.5 * l_prox, 0.0]],
            axis_b=ax,
            ref_a=[[0.0, -1.0, 0.0]],
            ref_b=[[0.0, -1.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        lim_dip = JointLimit.for_revolute(j_dip, lower=-0.55, upper=0.55, stiffness=k_lim, barrier="cubic")
        srv_dip = JointPDServo.for_revolute(
            j_dip, target=0.0, kp=44.0, kd=1.0, prev_angle=0.0, dt=dt, tau_max=2.2,
        )
        joints.extend([j_mcp, lim_mcp, srv_mcp, j_dip, lim_dip, srv_dip])

    abd = ABDSystem(
        lengths=torch.tensor(lengths_list, dtype=torch.float32, device=dev),
        masses=torch.tensor(masses_list, dtype=torch.float32, device=dev),
        extents=torch.tensor(extents_list, dtype=torch.float32, device=dev),
        kappa=torch.full((6,), 3.5e6, dtype=torch.float32, device=dev),
        dt=dt,
        gravity=9.81,
        joints=joints,
        pinned=pinned_abd,
        dtype=torch.float32,
        device=dev,
    )

    box_u1_v, box_u1_f = _unit_box_mesh(subdivisions=1)
    box_u2_v, box_u2_f = _unit_box_mesh(subdivisions=2)
    per_body_meshes = [
        (box_u2_v * np.asarray(extents_list[0])[None, :], box_u2_f)
        if b == 0
        else (box_u1_v * np.asarray(extents_list[b])[None, :], box_u1_f)
        for b in range(6)
    ]
    abd_surface = _assemble_abd_surface_mesh(per_body_meshes, dev)

    # 2 soft silicone Neo-Hookean Tet pads bonded to Left Distal (Body 3) and Right Distal (Body 5)
    px, py, pz = pad_cells
    pad_size = (0.009, 0.018, 0.032)  # thin pinch depth, 18mm height, wide Z grip across cloth edge
    pad_gap = 0.0024  # > d_hat=0.0020m clearance from ABD distal box
    pad_x_off = 0.5 * w_dist + pad_gap + 0.5 * pad_size[0]  # 0.005 + 0.0024 + 0.0045 = 0.0119
    # Inner face of Left pad sits at x_tab - 0.027 + 0.0119 + 0.0045 = x_tab - 0.0106
    # Inner face of Right pad sits at x_tab + 0.0106 -> 21.2mm open jaw around upturned cloth tab!

    tet_v_parts: list[np.ndarray] = []
    tet_t_parts: list[np.ndarray] = []
    bv_bodies: list[int] = []
    bv_locals: list[np.ndarray] = []
    bv_vids: list[int] = []
    pad_slices: list[tuple[int, int]] = []
    abd_n_nodes = 6 * 4
    tet_v_off = 0

    for b_d, sign_inward, back_ix in ((3, +1.0, 0), (5, -1.0, px)):
        c_d = np.asarray(centers[b_d], dtype=np.float64)
        v_loc, t_loc, ids_grid = _make_tet_pad_grid(
            px, py, pz, pad_size, (sign_inward * pad_x_off, -0.004, 0.0)
        )
        v_world = c_d[None, :] + v_loc
        tet_v_parts.append(v_world)
        tet_t_parts.append(t_loc + tet_v_off)
        pad_slices.append((tet_v_off, tet_v_off + len(v_loc)))

        back_idx = ids_grid[back_ix, :, :].reshape(-1)
        for loc_i in back_idx:
            bv_bodies.append(b_d)
            bv_locals.append(v_loc[loc_i])
            bv_vids.append(abd_n_nodes + tet_v_off + int(loc_i))
        tet_v_off += len(v_loc)

    tet_rest = torch.as_tensor(np.concatenate(tet_v_parts, axis=0), dtype=torch.float32, device=dev)
    tet_tets = torch.as_tensor(np.concatenate(tet_t_parts, axis=0), dtype=torch.int64, device=dev)
    n_tets = int(tet_tets.shape[0])
    e_sil = 3.5e4
    nu_sil = 0.42
    mu_sil = e_sil / (2.0 * (1.0 + nu_sil))
    lam_sil = e_sil * nu_sil / ((1.0 + nu_sil) * (1.0 - 2.0 * nu_sil))
    tet_sys = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tet_tets,
        tet_mu=torch.full((n_tets,), mu_sil, dtype=torch.float32, device=dev),
        tet_lam=torch.full((n_tets,), lam_sil, dtype=torch.float32, device=dev),
        tet_density=torch.full((n_tets,), 1100.0, dtype=torch.float32, device=dev),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=dev),
        dt=dt,
        gravity=9.81,
        has_ground=False,
        ground_y=0.0,
        ground_k=0.0,
    )

    bv_coupling = BodyVertexCoupling(
        body_idx=torch.tensor(bv_bodies, dtype=torch.int64, device=dev),
        local_a=torch.as_tensor(np.asarray(bv_locals, dtype=np.float64), dtype=torch.float32, device=dev),
        vertex_idx=torch.tensor(bv_vids, dtype=torch.int64, device=dev),
        stiffness=torch.full((len(bv_bodies),), 3.0e4, dtype=torch.float32, device=dev),
    )

    # 2-Layer Cloth Model (supple bending, moderate membrane stiffness to avoid locking)
    cloth_rest = torch.as_tensor(rest_cloth_np, dtype=torch.float32, device=dev)
    cloth_x0 = torch.as_tensor(x0_cloth_np, dtype=torch.float32, device=dev)
    cloth_faces = torch.as_tensor(faces_cloth_np, dtype=torch.long, device=dev)
    cloth_pinned = torch.zeros(len(cloth_rest), dtype=torch.bool, device=dev)

    cloth_phys = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    cloth_mat = Material(
        density=0.28,
        tri_ke=85.0,
        tri_ka=85.0,
        edge_ke=1.8e-4,
        friction=0.0,  # Friction handled uniformly in UnifiedSurfaceIPC
    )
    cloth_model = ModelBuilder(cloth_rest, cloth_faces, pinned=cloth_pinned).build(cloth_mat, cloth_phys)

    surf_ipc = SurfaceIPCConfig(
        d_hat=d_hat,
        stiffness=ipc_k,
        barrier_eps=1e-2,
        friction=float(friction),
        friction_eps=1.0e-3,
        area_weighted=True,
        use_ee_mollifier=True,
        self_contact=True,  # Critical for 2-layer cloth inter-layer & self-fold contact!
    )
    dat_q_rad = max(0.008, 4.0 * d_hat)
    system = CoupledSystem(
        name="story_soft_fingers_cloth_fold",
        dt=dt,
        device=dev,
        abd=abd,
        abd_x0=q0_abd,
        tet=tet_sys,
        cloth_model=cloth_model,
        cloth_x0=cloth_x0,
        cloth_v0=torch.zeros_like(cloth_x0),
        cloth_ground_y=None,
        cloth_ground_k=0.0,
        body_vertex_couplings=[bv_coupling],
        surface_ipc=surf_ipc,
        abd_surface=abd_surface,
        enable_rigid_dat=enable_rigid_dat,
        dat_query_radius=dat_q_rad,
        dat_gamma=0.85,
        dat_max_reproject_passes=3,
        stiffness_span=3.5e6 / 1.8e-4,
        mass_ratio=0.40 / float(cloth_model.vertex_mass.mean().item()),
        combination="abd+tet+cloth+surface_ipc+joints+servos",
    )

    # 4-phase 60Hz trajectory:
    #   [0.00, 0.08] Fast pinch (frames 0..5): fingers clamp upturned top-layer edge cleanly
    #   [0.08, 0.65] Lift & fold across: wrist arcs +52mm high and sweeps x_tab -> -0.052m
    #   [0.65, 0.78] Explicit release: fingers open wide (-0.42 rad) while wrist pauses
    #   [0.78, 1.00] Upward retreat & settle: wrist lifts +58mm while fingers remain wide open
    t_total = num_frames * dt
    t1 = 0.08 * t_total
    t2 = 0.65 * t_total
    t3 = 0.78 * t_total

    pin_rest = system.initial_positions[system.pinned].clone()
    dx_fold = -0.052 - x_tab
    dy_arc_peak = 0.052
    dy_fold_end = 0.010
    dy_retreat = 0.058

    def pins_fn(t: float) -> torch.Tensor:
        out = pin_rest.clone()
        s_fold = _smoothstep((t - t1) / max(t2 - t1, 1e-6))
        s_ret = _smoothstep((t - t3) / max(t_total - t3, 1e-6))

        dx = s_fold * dx_fold
        dy = (
            math.sin(math.pi * s_fold) * dy_arc_peak
            + s_fold * dy_fold_end
            + s_ret * dy_retreat
        )
        # Indices 0..3 = table (fixed), 4..7 = wrist carrier
        out[4:8, 0] = pin_rest[4:8, 0] + float(dx)
        out[4:8, 1] = pin_rest[4:8, 1] + float(dy)
        return out

    def servo_target_fn(t: float) -> list[tuple[float, float]]:
        s_pinch = _smoothstep(t / max(t1, 1e-6))
        s_open = _smoothstep((t - t2) / max(t3 - t2, 1e-6))
        # Close firmly (+0.22 rad MCP, -0.18 rad DIP keeps pads parallel on cloth tab),
        # then explicitly open wide (-0.42 rad MCP, -0.10 rad DIP) so cloth releases cleanly!
        theta_mcp = s_pinch * 0.22 * (1.0 - s_open) + s_open * (-0.42)
        theta_dip = s_pinch * (-0.18) * (1.0 - s_open) + s_open * (-0.10)
        return [
            (theta_mcp, 0.0),
            (theta_dip, 0.0),
            (theta_mcp, 0.0),
            (theta_dip, 0.0),
        ]

    manifest = HOISceneManifest(
        scene_id="story_soft_fingers_cloth_fold",
        tier=2,
        group="hoi_user_story",
        title="US-2: Soft-Tipped Articulated Fingers Pinch-Folding 2-Layer Cloth & Release",
        stress_axes=("two_way_rigid_deform", "articulated_compliance", "contact_codim", "friction_viscosity"),
        families=("abd", "tet", "cloth"),
        seed=201,
        dt=dt,
        num_frames=num_frames,
        energy_contract="ipc_surface_coupled",
        dat_enabled=enable_rigid_dat,
        material_params={
            "d_hat": d_hat,
            "ipc_stiffness": ipc_k,
            "friction": float(friction),
            "tet_youngs_pa": e_sil,
            "tet_poisson": nu_sil,
            "cloth_tri_ke": 85.0,
            "cloth_edge_ke": 1.8e-4,
            "cloth_res": list(cloth_res),
            "query_radius": dat_q_rad,
            "dat_gamma": 0.85,
            "num_nodes": system.num_nodes,
        },
        snapshot_frames=(0, 14, 32, 48, 58, num_frames - 1),
    )

    return CoupledHOIBenchProblem(
        manifest=manifest,
        system=system,
        servo_target_fn=servo_target_fn,
        pins_fn=pins_fn,
        object_body_id=None,
        cloth_layer_sizes=layer_sizes,
        cloth_tracked_vertex_ids=tracked_ids,
        finger_pad_tet_slices=tuple(pad_slices),
        body_roles=body_roles,
        validate_init_penetration=True,
    )


def build_user_story_scene(
    scene_id: str,
    device: torch.device | str = "cuda",
    **kwargs: Any,
) -> CoupledHOIBenchProblem:
    """Factory for NeDO-HOI User-Story scenes built on ``CoupledSystem``."""
    if scene_id == "story_dex_hand_inhand_reorient":
        return build_story_dex_hand_inhand_reorient(device=device, **kwargs)
    if scene_id == "story_dex_hand_inhand_reorient_neg":
        kwargs.setdefault("negative_control", True)
        return build_story_dex_hand_inhand_reorient(device=device, **kwargs)
    if scene_id == "story_soft_fingers_cloth_fold":
        return build_story_soft_fingers_cloth_fold(device=device, **kwargs)
    raise ValueError(
        f"Unknown user-story scene {scene_id!r}; available: {USER_STORY_SCENE_IDS}"
    )


__all__ = [
    "USER_STORY_SCENE_IDS",
    "build_story_dex_hand_inhand_reorient",
    "build_story_soft_fingers_cloth_fold",
    "build_user_story_scene",
]
