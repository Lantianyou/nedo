"""Float64 Anti-Bifurcation Reference Certifier & SHA256 Dataset Cache for `src/nedo/bench_hoi/`.

Implements the 4-Check Anti-Bifurcation Certification Protocol (`docs/NEDO_HOI_SPEC.md` §4.5):
  1. Unlagged fixed-point residual ||g(x*; x*)||_inf, energy monotonicity, 0 penetrations/tunneling/inversions.
  2. Static Grasp Creep Audit: vertical gravity creep velocity (mm/s) during hold phase.
  3. Selective Perturbation Probe (3 deterministic initial perturbations delta_x0 ~ 1e-5 m)
     + Half-Step Convergence Probe (dt / 2).
  4. Bifurcation Classification Certificate (`UNIQUE_TRAJECTORY` vs `MULTI_BRANCH_INVARIANT`)
     bound to deterministic SHA256 hashes.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..bench_v2.reference import solve_frame_f64_newton_ccd
from . import BENCH_HOI_VERSION
from .physics_hoi import HOIBenchProblem
from .scenes_hoi import build_hoi_scene

HOI_REF_SOLVER_VERSION = "f64_newton_ccd_hoi_v1"
CREEP_LIMIT_MM_S = 2.0  # static grasp hover creep limit (mm/s); spec target ~1-2 mm/s


@dataclass(frozen=True)
class HOIRefCertificate:
    scene_id: str
    group: str
    energy_contract: str
    dt: float
    num_frames: int
    n_nodes: int
    init_penetrations: int
    total_penetrations: int
    total_tunneling: int
    inverted_tets: int
    max_grad_inf: float
    p95_grad_inf: float
    max_precond_grad: float
    energy_monotone_rate: float
    abd_ortho_err_max: float
    abd_det_min: float
    dalembert_force_res_p95: float
    dalembert_torque_res_p95: float
    friction_cone_ratio_max: float
    static_creep_mm_s: float | None
    perturbation_delta_m: float
    half_dt_delta_m: float
    object_char_size_m: float
    bifurcation_class: str  # "UNIQUE_TRAJECTORY" | "MULTI_BRANCH_INVARIANT"
    obj_lift_mm: float
    obj_net_rot_deg: float
    ref_contact_jitter_d2: float
    status: str  # "CERTIFIED" | "INVALID_EXAM"
    spec_sha256: str
    ref_sha256: str
    wall_s: float
    bench_hoi_version: str = BENCH_HOI_VERSION
    solver_version: str = HOI_REF_SOLVER_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tensor_sha256(tensors: list[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        arr = np.ascontiguousarray(t.detach().cpu().numpy())
        h.update(arr.tobytes())
    return h.hexdigest()


def _spec_sha256(problem: HOIBenchProblem) -> str:
    payload = {
        "scene_id": problem.manifest.scene_id,
        "dt": problem.dt,
        "num_frames": problem.manifest.num_frames,
        "material_params": problem.manifest.material_params,
        "n_nodes": problem.num_nodes,
        "bench_hoi_version": BENCH_HOI_VERSION,
        "solver_version": HOI_REF_SOLVER_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _run_f64_rollout(
    problem: HOIBenchProblem,
    *,
    x0_override: torch.Tensor | None = None,
    num_frames: int | None = None,
    grad_inf_tol: float = 1e-7,
    max_newton_iters: int = 35,
    collect_telemetry: bool = True,
) -> dict[str, Any]:
    T = int(problem.manifest.num_frames if num_frames is None else num_frames)
    x = (problem.initial_positions if x0_override is None else x0_override).to(device=problem.device, dtype=torch.float64).clone()
    v = problem.initial_velocity.to(device=problem.device, dtype=torch.float64).clone()

    init_rep = problem.audit_penetrations(x, x, None, None)
    x_traj = [x.clone()]
    v_traj = [v.clone()]
    e_init_list: list[float] = []
    e_star_list: list[float] = []
    grad_infs: list[float] = []
    pre_grads: list[float] = []
    monotones: list[float] = []
    contact_forces: list[np.ndarray] = []

    total_pen = 0
    total_tun = 0
    total_inv = 0
    ortho_max = 0.0
    det_min = 1.0
    dal_f: list[float] = []
    dal_t: list[float] = []
    cone_max = 0.0

    for frame in range(T):
        ctrl = problem.control_at(frame)
        inertial = problem.predict(x.float(), v.float(), ctrl).double()
        ctx = problem.prepare_step(x.float(), None, ctrl)

        x_next, _, info = solve_frame_f64_newton_ccd(
            problem,
            inertial,
            inertial,
            x,
            None,
            ctrl,
            ctx,
            max_newton_iters=max_newton_iters,
            cg_max_iters=60,
            grad_inf_tol=grad_inf_tol,
        )
        rep = problem.audit_penetrations(x, x_next, None, None)
        total_pen += rep.body_penetrations + rep.self_intersections
        total_tun += rep.tunneling_events

        e_init_list.append(float(info["e_init"]))
        e_star_list.append(float(info["e_star"]))
        grad_infs.append(float(info["grad_inf"]))
        pre_grads.append(float(info["precond_grad"]))
        monotones.append(float(info["monotone"]))

        if collect_telemetry:
            tel = problem.compute_hoi_telemetry(x_next, x, v, ctx)
            total_inv += tel.inverted_tets
            ortho_max = max(ortho_max, tel.abd_ortho_err_max)
            det_min = min(det_min, tel.abd_det_min)
            dal_f.append(tel.dalembert_force_res)
            dal_t.append(tel.dalembert_torque_res)
            cone_max = max(cone_max, tel.max_friction_cone_ratio)
            contact_forces.append(tel.net_contact_force_obj)

        v = (x_next - x) / problem.dt
        x = x_next
        x_traj.append(x.clone())
        v_traj.append(v.clone())

    jitter_d2 = 0.0
    if len(contact_forces) >= 3:
        arr = np.stack(contact_forces, axis=0).astype(np.float64)
        d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        denom = float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1)))) + 1e-8
        jitter_d2 = float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1)))) / denom

    return {
        "x_traj_f64": torch.stack(x_traj, dim=0).cpu(),
        "v_traj_f64": torch.stack(v_traj, dim=0).cpu(),
        "e_init_f64": torch.tensor(e_init_list, dtype=torch.float64),
        "e_star_f64": torch.tensor(e_star_list, dtype=torch.float64),
        "grad_inf": grad_infs,
        "precond_grad": pre_grads,
        "monotone": monotones,
        "init_penetrations": init_rep.total_violations,
        "total_penetrations": total_pen,
        "total_tunneling": total_tun,
        "inverted_tets": total_inv,
        "abd_ortho_err_max": ortho_max,
        "abd_det_min": det_min,
        "dalembert_force_res_p95": float(np.percentile(dal_f, 95)) if dal_f else 0.0,
        "dalembert_torque_res_p95": float(np.percentile(dal_t, 95)) if dal_t else 0.0,
        "friction_cone_ratio_max": cone_max,
        "ref_contact_jitter_d2": jitter_d2,
    }


def _max_object_com_diff_m(
    problem: HOIBenchProblem, x_traj_a: torch.Tensor, x_traj_b: torch.Tensor, stride_b: int = 1
) -> float:
    ob = problem.object_body_id
    T = min(len(x_traj_a), (len(x_traj_b) - 1) // stride_b + 1)
    max_d = 0.0
    for t in range(T):
        ca = x_traj_a[t, 4 * ob]
        cb = x_traj_b[t * stride_b, 4 * ob]
        max_d = max(max_d, float((ca - cb).norm().item()))
    return max_d


def certify_hoi_scene(
    scene_id: str,
    cache_dir: str | Path,
    *,
    device: torch.device | str = "cuda",
    num_frames: int | None = None,
    run_bifurcation_probes: bool = True,
    force: bool = False,
) -> tuple[dict[str, Any], HOIRefCertificate]:
    """Generate, anti-bifurcation certify, and cache a Float64 reference bundle for an HOI scene."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{scene_id}.pt"
    cert_path = out_dir / f"{scene_id}.cert.json"

    overrides: dict[str, Any] = {}
    if num_frames is not None:
        overrides["num_frames"] = int(num_frames)
    problem = build_hoi_scene(scene_id, device=device, **overrides)
    spec_sha = _spec_sha256(problem)

    if (not force) and pt_path.exists() and cert_path.exists():
        cert_raw = json.loads(cert_path.read_text(encoding="utf-8"))
        if cert_raw.get("spec_sha256") == spec_sha and cert_raw.get("status") == "CERTIFIED":
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            ref_sha = _tensor_sha256([payload["x_traj_f64"], payload["v_traj_f64"], payload["e_star_f64"]])
            if ref_sha == cert_raw.get("ref_sha256"):
                return payload, HOIRefCertificate(**cert_raw)

    t0 = time.perf_counter()
    base = _run_f64_rollout(problem, collect_telemetry=True)
    x_ref = base["x_traj_f64"]

    # Check 2: Static Grasp Creep Audit during hold phase (for non-negative-control grasp scenes)
    hold_start = problem.extra_metadata.get("hold_start_frame")
    neg_ctrl = bool(problem.extra_metadata.get("negative_control", False))
    static_creep_mm_s: float | None = None
    if hold_start is not None and not neg_ctrl and int(hold_start) < len(x_ref) - 2:
        hs = int(hold_start)
        ob = problem.object_body_id
        dy = float(x_ref[hs, 4 * ob, 1].item()) - float(x_ref[-1, 4 * ob, 1].item())
        hold_dt = (len(x_ref) - 1 - hs) * problem.dt
        static_creep_mm_s = max(0.0, dy) * 1000.0 / max(hold_dt, 1e-6)

    # Check 3: Selective 3-Perturbation Probe (delta_x0 = 1e-5 m on object COM) + Half-Step Probe (dt/2)
    pert_delta_m = 0.0
    half_dt_delta_m = 0.0
    if run_bifurcation_probes:
        ob = problem.object_body_id
        eps_p = 1e-5
        pert_dirs = (
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
            torch.tensor([0.7071, 0.0, -0.7071], dtype=torch.float64),
        )
        for pdir in pert_dirs:
            x0_p = problem.initial_positions.double().clone()
            # Rigidly shift all 4 ABD nodes of the object body by eps_p * pdir
            x0_p[4 * ob : 4 * ob + 4] += (eps_p * pdir).to(x0_p.device).unsqueeze(0)
            p_run = _run_f64_rollout(problem, x0_override=x0_p, collect_telemetry=False, grad_inf_tol=1e-6, max_newton_iters=25)
            pert_delta_m = max(pert_delta_m, _max_object_com_diff_m(problem, x_ref, p_run["x_traj_f64"], stride_b=1))

        # Half-step dt/2 rollout (2x frames)
        half_overrides = dict(overrides)
        half_overrides["dt"] = 0.5 * problem.dt
        half_overrides["num_frames"] = 2 * problem.manifest.num_frames
        prob_half = build_hoi_scene(scene_id, device=device, **half_overrides)
        h_run = _run_f64_rollout(prob_half, collect_telemetry=False, grad_inf_tol=1e-6, max_newton_iters=25)
        half_dt_delta_m = _max_object_com_diff_m(problem, x_ref, h_run["x_traj_f64"], stride_b=2)

    # Check 4: Bifurcation Classification (docs/NEDO_HOI_SPEC.md §4.5)
    d_obj = problem.object_char_size_m
    if (pert_delta_m < 0.01 * d_obj) and (half_dt_delta_m < 0.05 * d_obj):
        bif_class = "UNIQUE_TRAJECTORY"
    else:
        bif_class = "MULTI_BRANCH_INVARIANT"

    macro = problem.macroscopic_metrics(x_ref.to(problem.device))
    max_g = float(max(base["grad_inf"])) if base["grad_inf"] else 0.0
    p95_g = float(np.percentile(base["grad_inf"], 95)) if base["grad_inf"] else 0.0
    max_pg = float(max(base["precond_grad"])) if base["precond_grad"] else 0.0
    mono_rate = float(np.mean(base["monotone"])) if base["monotone"] else 1.0

    # Certification verdict
    ok_geom = base["init_penetrations"] == 0 and base["total_penetrations"] == 0 and base["total_tunneling"] == 0 and base["inverted_tets"] == 0
    ok_conv = (max_g <= 1e-4 or max_pg <= 1e-6) and mono_rate >= 0.95
    ok_neg = (not neg_ctrl) or (macro["obj_lift_mm"] <= 12.0)
    ok_pos = neg_ctrl or (scene_id != "hoi_rigid_block_grasp_lift") or (macro["obj_lift_mm"] >= 15.0)
    status = "CERTIFIED" if (ok_geom and ok_conv and ok_neg and ok_pos) else "INVALID_EXAM"

    ref_sha = _tensor_sha256([base["x_traj_f64"], base["v_traj_f64"], base["e_star_f64"]])
    wall_s = time.perf_counter() - t0

    cert = HOIRefCertificate(
        scene_id=scene_id,
        group=problem.manifest.group,
        energy_contract=problem.energy_contract,
        dt=problem.dt,
        num_frames=problem.manifest.num_frames,
        n_nodes=problem.num_nodes,
        init_penetrations=int(base["init_penetrations"]),
        total_penetrations=int(base["total_penetrations"]),
        total_tunneling=int(base["total_tunneling"]),
        inverted_tets=int(base["inverted_tets"]),
        max_grad_inf=max_g,
        p95_grad_inf=p95_g,
        max_precond_grad=max_pg,
        energy_monotone_rate=mono_rate,
        abd_ortho_err_max=float(base["abd_ortho_err_max"]),
        abd_det_min=float(base["abd_det_min"]),
        dalembert_force_res_p95=float(base["dalembert_force_res_p95"]),
        dalembert_torque_res_p95=float(base["dalembert_torque_res_p95"]),
        friction_cone_ratio_max=float(base["friction_cone_ratio_max"]),
        static_creep_mm_s=static_creep_mm_s,
        perturbation_delta_m=pert_delta_m,
        half_dt_delta_m=half_dt_delta_m,
        object_char_size_m=d_obj,
        bifurcation_class=bif_class,
        obj_lift_mm=float(macro["obj_lift_mm"]),
        obj_net_rot_deg=float(macro["obj_net_rot_deg"]),
        ref_contact_jitter_d2=float(base["ref_contact_jitter_d2"]),
        status=status,
        spec_sha256=spec_sha,
        ref_sha256=ref_sha,
        wall_s=wall_s,
    )

    payload: dict[str, Any] = {
        "scene_id": scene_id,
        "snapshot_frames": list(problem.manifest.snapshot_frames),
        "x_traj_f64": base["x_traj_f64"],
        "v_traj_f64": base["v_traj_f64"],
        "body_traj_f64": None,
        "e_init_f64": base["e_init_f64"],
        "e_star_f64": base["e_star_f64"],
        "certificate": cert.to_dict(),
    }
    torch.save(payload, pt_path)
    cert_path.write_text(json.dumps(cert.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload, cert
