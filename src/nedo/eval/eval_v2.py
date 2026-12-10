"""eval-v2: Hardened Multi-Dimensional Quantitative Gate for NeDO Foundation V3 Seal & V4+.

Replaces single-scalar `relE` with 6 full-trajectory quantitative dimensions strictly bound
to each checkpoint's declared `deploy_K`:
  1. Optimization residual : `relE_safe` (denominator-floored), `grad_res_norm` (GM + Max/P95)
  2. Dynamic activity      : `disp_ratio`, `disp_ratio_key`, `rot_ratio`, `pos_nrmse` (per-scene floor!)
  3. Conservation laws     : `lin_mom_drift`, `lin_mom_free_axis_drift`, `ang_mom_drift`, `rot_err_max_deg`, `com_err_max_mm`
  4. Geometric legality    : `inv_tet_frac` (peak & end), `inv_tet_frames`, `min_det_F`, `abd_ortho`, `stretch_p99/max`
  5. Contact & truncation  : `max_penetration_mm`, `pen_node_frac_peak`, `dat_truncation_rate`, `contact_refresh_count`,
                             plus observation-only `delta_j_contact`
  6. End-to-end latency    : unloaded single-GPU P50/P95 + `nn_ms + phys_grad_hess_ms + collision_dat_ms + overhead_ms`

Single Assembly Path: never imports low-level cloth/contact Hessian kernels directly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from ..checkpoint import load_optimizer
from ..energy.tet_hessian import tet_deformation_det
from ..nn import build_graph as build_foundation_graph
from ..nn import fused_backend
from ..physics.abd import abd_metrics
from ..physics.coupled import CoupledSystem, solve_coupled_reference
from ..physics.rod import rod_metrics
from .coupled_benchmarks import CoupledCrucibleSpec, build_coupled_crucibles
from .holdout_coupled import build_holdout_coupled_crucibles
from .phase0_gate import benchmark_e2e_10k, evaluate_rollout_300f
from .ref_cache import (
    build_or_load_coupled_ref,
    compute_coupled_contact_diagnostics,
    compute_coupled_momenta,
)

EVAL_VERSION = "v2.2"
EPS_E_SAFE = 1e-4
GRAD_RES_ULP_MULT = 2.0  # first-principles f32 coordinate quantization floor: max(g0, 2.0 * rms(|H_diag| * 0.5 * eps_f32 * |x|))


def _set_deterministic_eval(enabled: bool = True, seed: int = 0) -> bool:
    """Toggle deterministic CUDA reductions + fixed seed for reproducible accuracy evals."""
    prev = torch.are_deterministic_algorithms_enabled()
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)
    return prev

# Locked hard gate thresholds (both GM/Median AND Worst-case across all 6 dimensions)
V2_GATE_THRESHOLDS: dict[str, float] = {
    # 1. Optimization residual
    "coupled_relE_safe_gm_max": 0.80,
    "coupled_relE_safe_worst_max": 3.50,
    "coupled_grad_res_norm_worst_max": 0.90,
    # 2. Dynamic activity (catches 4way slow-motion freeze & parachute cable stiffening)
    "coupled_disp_ratio_min": 0.55,
    "coupled_disp_ratio_max": 1.55,
    "coupled_disp_ratio_key_min": 0.50,
    "coupled_pos_nrmse_worst_max": 0.45,
    # 3. Conservation & rigid trajectory (catches R4C zero-g 25 deg tilt & -19 mm drop)
    "coupled_lin_mom_free_drift_max": 0.03,      # m/s equivalent momentum drift on unforced axes
    "coupled_ang_mom_drift_max": 0.05,           # normalized angular momentum drift on free scenes
    "coupled_rot_err_max_deg": 10.0,             # max ABD orientation error vs ref (degrees)
    "coupled_com_err_max_mm": 15.0,              # max CoM error vs ref (mm)
    # 4. Geometric legality (catches squishy_ball / tet permanent inversion & whisker stretching)
    "coupled_inv_tet_frac_peak_max": 0.01,
    "coupled_inv_tet_frac_end_max": 0.001,
    "coupled_inv_tet_frames_max": 1.0,
    "coupled_abd_ortho_peak_max": 0.05,
    "coupled_stretch_p99_peak_max": 12.5,
    # 5. Contact & penetration
    "coupled_max_penetration_mm": 12.0,
    # 6. Rollout survival
    "rollout_physical_survival_min": 1.0,
}

LOCKED_HARNESS_PATHS = (
    "src/nedo/eval/eval_v2.py",
    "src/nedo/eval/ref_cache.py",
    "src/nedo/eval/holdout_coupled.py",
    "src/nedo/eval/canaries.py",
    "src/nedo/eval/fd_checks.py",
    "src/nedo/eval/phase0_gate.py",
    "src/nedo/eval/coupled_benchmarks.py",
    "src/nedo/eval/suite.py",
    "src/nedo/eval/cloth_suite.py",
)


class CoupledStepperProtocol(Protocol):
    """Protocol implemented by both real learned networks and Canary fake solvers."""

    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None: ...

    def step_frame(
        self,
        frame: int,
        sys_c: CoupledSystem,
        positions: torch.Tensor,
        velocity: torch.Tensor,
        inertial: torch.Tensor,
        pin_targets: torch.Tensor | None,
        K: int,
    ) -> tuple[torch.Tensor, bool]: ...


class LearnedCoupledStepper:
    """Adapter executing a real NeDO OptimizerNetwork on a CoupledSystem at exact deploy_K."""

    def __init__(self, network: Any, device: torch.device, *, use_fused: bool = True) -> None:
        self.network = network
        self.device = device
        self.use_fused = use_fused
        self.use_hess = getattr(network, "hessian_features", "none") != "none"
        self.runner: Any = network
        self.graph: Any = None
        self.history: Any = None

    @torch.no_grad()
    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None:
        del ref_payload
        _, _, h_rest = sys_c.eval_all(
            sys_c.initial_positions, sys_c.initial_positions, sys_c.initial_positions,
            need_energy=False, need_grad=False, need_hess=True,
        )
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        self.graph = build_foundation_graph(
            sys_c.adjacency,
            sys_c.num_nodes,
            multigrid=getattr(self.network, "multigrid", False),
            coarse_levels=getattr(self.network, "coarse_levels", 2),
            coarsen_mode=getattr(self.network, "coarsen_mode", "fixed"),
            target_coarsen_ratio=getattr(self.network, "target_coarsen_ratio", 10.0),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(self.network, "amg_ratio_threshold", 10.0),
        )
        self.runner = self.network
        if self.use_fused and self.device.type == "cuda":
            cls = fused_backend(self.network, self.graph)
            if cls is not None:
                self.runner = cls(self.network, self.graph, sys_c.num_nodes)
        self.history = self.network.initial_history(sys_c.initial_positions[None])

    @torch.no_grad()
    def step_frame(
        self,
        frame: int,
        sys_c: CoupledSystem,
        positions: torch.Tensor,
        velocity: torch.Tensor,
        inertial: torch.Tensor,
        pin_targets: torch.Tensor | None,
        K: int,
    ) -> tuple[torch.Tensor, bool]:
        del frame, velocity
        candidate = inertial.clone()
        _, grad, h6 = sys_c.eval_all(candidate, inertial, positions, need_energy=False, need_grad=True, need_hess=self.use_hess)
        assert grad is not None
        for _ in range(K):
            kwargs: dict[str, Any] = {
                "gradient": grad[None],
                "history": self.history,
                "pinned": sys_c.pinned,
                "graph": self.graph,
            }
            if self.use_hess:
                kwargs["hessian6"] = h6
                kwargs["inertia_diag"] = sys_c.inertia_diag
            upd, self.history = self.runner(**kwargs)
            candidate = candidate + upd[0].masked_fill(sys_c.pinned[:, None], 0.0)
            if pin_targets is not None:
                candidate[sys_c.pinned] = pin_targets
            if (not bool(torch.isfinite(candidate).all())) or float(candidate.abs().max().item()) > 1e3:
                return candidate, True
            _, grad, h6 = sys_c.eval_all(candidate, inertial, positions, need_energy=False, need_grad=True, need_hess=self.use_hess)
            assert grad is not None
        return candidate, False


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_eval_harness_sha(repo_root: Path | None = None) -> str:
    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    h = hashlib.sha256()
    h.update(f"eval_version={EVAL_VERSION}\n".encode())
    for rel in LOCKED_HARNESS_PATHS:
        p = root / rel
        if p.exists():
            h.update(rel.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def get_git_sha(repo_root: Path | None = None) -> str:
    env_sha = os.environ.get("NEDO_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    try:
        out = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def capture_gpu_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
    }
    if not torch.cuda.is_available():
        return snap
    snap["device_name"] = torch.cuda.get_device_name(0)
    try:
        q = "name,driver_version,clocks.gr,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,memory.total"
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            keys = ("gpu_name", "driver_version", "clock_gr_mhz", "clock_sm_mhz", "clock_mem_mhz", "power_draw_w", "temp_c", "util_gpu_pct", "mem_used_mib", "mem_total_mib")
            for k, v in zip(keys, parts):
                snap[k] = v
    except Exception:
        pass
    return snap


def _abd_rotations(q_abd: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Extract proper rotation matrices R in SO(3) (B, 3, 3) from ABD 4-node affine state."""
    b = len(lengths)
    q = q_abd.reshape(b, 4, 3).double()
    l_col = lengths.to(device=q.device, dtype=torch.float64).view(b, 1, 1).clamp_min(1e-8)
    # Columns of affine matrix A are (q_k - q_0) / length
    a_mat = ((q[:, 1:4, :] - q[:, 0:1, :]) / l_col).transpose(1, 2)  # (B, 3, 3)
    u, _, vh = torch.linalg.svd(a_mat)
    r = u @ vh
    det = torch.linalg.det(r)
    fix = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    u_fix = u.clone()
    u_fix[:, :, 2] *= fix.unsqueeze(-1)
    return u_fix @ vh


def _rotation_angle_deg(r_a: torch.Tensor, r_b: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation angle in degrees between batches of SO(3) matrices (B, 3, 3)."""
    rel = r_a.transpose(1, 2) @ r_b
    tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta))


def _geom_mean(values: list[float], floor: float = 1e-6) -> float:
    clean = [max(abs(float(v)), floor) for v in values if math.isfinite(float(v))]
    if not clean:
        return 0.0
    return float(math.exp(sum(math.log(v) for v in clean) / len(clean)))


@dataclass
class SceneEvalResult:
    row: dict[str, Any]
    x_traj: torch.Tensor | None = None


@torch.no_grad()
def evaluate_coupled_scene_v2(
    model_name: str,
    stepper: CoupledStepperProtocol,
    spec: CoupledCrucibleSpec,
    ref_payload: dict[str, Any],
    device: torch.device,
    *,
    deploy_K: int,
    frames_override: int | None = None,
    step_ref_max_iter: int = 150,
    record_traj: bool = False,
) -> SceneEvalResult:
    """Full-trajectory frame-by-frame evaluation of one coupled scene against certified `ref`."""
    cert = ref_payload["certificate"]
    if cert.get("status") != "CERTIFIED":
        raise RuntimeError(f"Refusing to evaluate against uncertified ref exam {spec.name}: {cert}")

    sys_c = spec.system
    n_frames = int(frames_override) if frames_override is not None else int(cert["n_frames"])
    x_ref_all = ref_payload["x_traj"][: n_frames + 1].to(device=device, dtype=torch.float32)  # (T+1, N, 3)
    x_ref_all_f64 = (
        ref_payload["x_traj_f64"][: n_frames + 1].to(device=device, dtype=torch.float64)
        if "x_traj_f64" in ref_payload
        else x_ref_all.double()
    )
    lin_ref_all = ref_payload["lin_mom_traj"][: n_frames + 1].to(device=device, dtype=torch.float64)
    ang_ref_all = ref_payload["ang_mom_traj"][: n_frames + 1].to(device=device, dtype=torch.float64)
    imp_ref_all = ref_payload["contact_impulse_traj"][:n_frames].to(device=device, dtype=torch.float64)
    m_tot = float(ref_payload["total_mass"])

    stepper.reset_scene(sys_c, ref_payload)
    positions = sys_c.initial_positions.clone()
    velocity = sys_c.initial_velocity.clone()
    positions_f64 = sys_c.initial_positions.double().clone()
    velocity_f64 = sys_c.initial_velocity.double().clone()
    x0 = sys_c.initial_positions.clone()
    free = ~sys_c.pinned
    pin_targets = sys_c.initial_positions[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None
    pin_targets_f64 = pin_targets.double() if pin_targets is not None else None
    eps_f32 = float(torch.finfo(torch.float32).eps)

    # Determine unforced/free momentum axes directly from certified ref conservation (|P_ref(t) - P_ref(0)| < 5e-3*M)
    p_ref_span = (lin_ref_all - lin_ref_all[0:1]).abs().max(dim=0).values
    free_lin_axes = p_ref_span < max(5e-3 * m_tot, 1e-4)
    l_ref_span = (ang_ref_all - ang_ref_all[0:1]).abs().max(dim=0).values
    is_ang_conserved = bool((l_ref_span.norm() < max(5e-3 * m_tot, 1e-4)).item())
    # Characteristic length for normalizing angular momentum
    span_xyz = (x0.max(dim=0).values - x0.min(dim=0).values).norm().item()
    l_char = max(float(span_xyz), 0.1)

    # Key-body index mask for dynamic activity (ABD bodies if present, else all free nodes)
    if sys_c.abd is not None:
        key_slice = sys_c.slices["abd"].sl
        r0_abd = _abd_rotations(x0[key_slice], sys_c.abd.lengths)
    else:
        key_slice = slice(0, sys_c.num_nodes)
        r0_abd = None

    rel_e_safe_list: list[float] = []
    grad_res_norm_list: list[float] = []
    grad_res_f64_raw_list: list[float] = []
    grad_ulp_floor_list: list[float] = []
    g_end_rms_list: list[float] = []
    disp_ratios: list[float] = []
    disp_ratios_key: list[float] = []
    rot_ratios: list[float] = []
    rot_errs_deg: list[float] = []
    com_errs_mm: list[float] = []
    pos_sq_errs: list[float] = []
    ref_sq_disps: list[float] = []

    lin_mom_drift_max = 0.0
    lin_mom_free_drift_max = 0.0
    ang_mom_drift_max = 0.0

    inv_tet_frac_peak = 0.0
    inv_tet_frac_end = 0.0
    inv_tet_frames = 0
    min_det_f_peak: float | None = None
    min_det_f_end: float | None = None
    abd_ortho_peak = 0.0
    abd_ortho_end = 0.0
    stretch_p99_peak = 1.0
    stretch_max_peak = 1.0
    stretch_p99_end = 1.0
    stretch_max_end = 1.0
    max_pen_mm = 0.0
    ref_max_pen_mm = 0.0
    max_excess_pen_mm = 0.0
    pen_node_frac_peak = 0.0
    imp_model_total = torch.zeros(3, dtype=torch.float64, device=device)
    imp_ref_total = imp_ref_all.sum(dim=0) if len(imp_ref_all) else torch.zeros(3, dtype=torch.float64, device=device)

    exploded = False
    survived_frames = 0
    traj_out: list[torch.Tensor] = [positions.detach().cpu()] if record_traj else []

    for frame in range(n_frames):
        inertial = positions + sys_c.dt * velocity
        if pin_targets is not None:
            inertial[sys_c.pinned] = pin_targets

        candidate, step_exploded = stepper.step_frame(frame, sys_c, positions, velocity, inertial, pin_targets, deploy_K)
        if step_exploded or (not bool(torch.isfinite(candidate).all())) or float(candidate.abs().max().item()) > 1e3:
            exploded = True
            break

        # Evaluate energies & gradients in float64 (matching ref_cache.py). Preserve exact float64
        # trajectory if stepper emits float64 (ExactFloat64RefOracle); otherwise cast float32 -> float64.
        if candidate.dtype == torch.float64:
            pos_eval_64 = positions_f64
            inert_eval_64 = positions_f64 + float(sys_c.dt) * velocity_f64
            if pin_targets_f64 is not None:
                inert_eval_64[sys_c.pinned] = pin_targets_f64
            cand_eval_64 = candidate
        else:
            pos_eval_64 = positions.double()
            inert_eval_64 = inertial.double()
            cand_eval_64 = candidate.double()

        e_init_t, g0_t, _ = sys_c.eval_f64(inert_eval_64, inert_eval_64, pos_eval_64)
        assert g0_t is not None
        e_init = float(e_init_t.item())
        g0_rms = float(g0_t[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0

        # Exact per-frame step reference optimum E* (full trajectory, NO sparse probes!)
        if float((positions - x_ref_all[frame]).abs().max().item()) < 1e-5:
            e_star = float(ref_payload["e_star"][frame])
        elif step_ref_max_iter > 0 and math.isfinite(e_init) and g0_rms > 1e-8:
            _, step_ref = solve_coupled_reference(
                sys_c, inertial, inertial, positions, pin_targets=pin_targets, max_iter=step_ref_max_iter,
            )
            e_star = float(step_ref["e_star"]) if math.isfinite(step_ref["e_star"]) else e_init
        else:
            e_star = e_init

        e_end_t, g_end_t, _ = sys_c.eval_f64(cand_eval_64, inert_eval_64, pos_eval_64)
        assert g_end_t is not None
        e_end = float(e_end_t.item())
        if not math.isfinite(e_end):
            exploded = True
            break

        g_end_rms = float(g_end_t[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
        g_end_rms_list.append(g_end_rms)
        # First-principles float32 coordinate quantization floor at the reference configuration:
        # g_ulp = rms(|H_diag(x_ref)| * 0.5 * eps_f32 * max(|x_ref|, 1e-6)) over free DOFs.
        x_ref_f64 = x_ref_all_f64[frame + 1]
        _, _, h_ref_32 = sys_c.eval_all(
            x_ref_f64.float(), inertial, positions, need_energy=False, need_grad=False, need_hess=True,
        )
        assert h_ref_32 is not None
        ulp_half = 0.5 * eps_f32 * x_ref_f64.abs().clamp_min(1e-6)
        g_ulp_rms = (
            float((h_ref_32[:, :3].double().abs() * ulp_half)[free].square().mean().sqrt().item())
            if bool(free.any())
            else 0.0
        )
        grad_ulp_floor_list.append(g_ulp_rms)
        grad_res_f64_raw_list.append(g_end_rms / max(g0_rms, 1e-12))
        grad_res_norm_list.append(g_end_rms / max(g0_rms, GRAD_RES_ULP_MULT * g_ulp_rms, 1e-12))

        # Denominator-floored relE_safe = (E - E*) / max(E_init - E*, eps_E)
        denom = max(e_init - e_star, EPS_E_SAFE)
        rel_e_safe = (e_end - e_star) / denom
        rel_e_safe_list.append(rel_e_safe)

        if candidate.dtype == torch.float64:
            velocity_f64 = (cand_eval_64 - positions_f64) / float(sys_c.dt)
            positions_f64 = cand_eval_64.detach().clone()
            positions = positions_f64.float()
            velocity = velocity_f64.float()
        else:
            velocity = (candidate - positions) / sys_c.dt
            positions = candidate.detach().clone()
            positions_f64 = positions.double()
            velocity_f64 = velocity.double()
        survived_frames = frame + 1
        if record_traj:
            traj_out.append(positions.cpu())

        # --- Dynamic activity & trajectory error vs certified ref ---
        x_ref_f = x_ref_all[frame + 1]
        pos_sq_errs.append(float((positions[free] - x_ref_f[free]).square().mean().item()) if bool(free.any()) else 0.0)
        ref_disp_vec = x_ref_f[free] - x0[free]
        mod_disp_vec = positions[free] - x0[free]
        ref_disp_rms = float(ref_disp_vec.square().mean().sqrt().item()) if bool(free.any()) else 0.0
        mod_disp_rms = float(mod_disp_vec.square().mean().sqrt().item()) if bool(free.any()) else 0.0
        ref_sq_disps.append(ref_disp_rms * ref_disp_rms)
        if ref_disp_rms > 1e-3:
            disp_ratios.append(mod_disp_rms / ref_disp_rms)

        ref_key_disp = float((x_ref_f[key_slice] - x0[key_slice]).square().mean().sqrt().item())
        mod_key_disp = float((positions[key_slice] - x0[key_slice]).square().mean().sqrt().item())
        if ref_key_disp > 1e-3:
            disp_ratios_key.append(mod_key_disp / ref_key_disp)

        # CoM error (mm)
        com_err = float((positions.mean(dim=0) - x_ref_f.mean(dim=0)).norm().item()) * 1000.0
        com_errs_mm.append(com_err)

        # --- Conservation laws ---
        p_mod, l_mod, _ = compute_coupled_momenta(sys_c, positions, velocity)
        p_ref = lin_ref_all[frame + 1]
        l_ref = ang_ref_all[frame + 1]
        p_diff = (p_mod - p_ref).abs()
        lin_mom_drift_max = max(lin_mom_drift_max, float(p_diff.norm().item()) / max(m_tot, 1e-6))
        if bool(free_lin_axes.any()):
            lin_mom_free_drift_max = max(lin_mom_free_drift_max, float(p_diff[free_lin_axes].norm().item()) / max(m_tot, 1e-6))
        if is_ang_conserved:
            ang_mom_drift_max = max(ang_mom_drift_max, float((l_mod - l_ref).norm().item()) / max(m_tot * l_char, 1e-6))

        # --- Geometric legality ---
        if sys_c.abd is not None:
            sl = sys_c.slices["abd"].sl
            am = abd_metrics(positions[sl], sys_c.abd.lengths, sys_c.abd.joints)
            o_val = float(am["ortho_err_rms"])
            abd_ortho_peak = max(abd_ortho_peak, o_val)
            abd_ortho_end = o_val
            r_mod = _abd_rotations(positions[sl], sys_c.abd.lengths)
            r_ref = _abd_rotations(x_ref_f[sl], sys_c.abd.lengths)
            rot_err_f = float(_rotation_angle_deg(r_mod, r_ref).max().item())
            rot_errs_deg.append(rot_err_f)
            assert r0_abd is not None
            ang_ref = float(_rotation_angle_deg(r0_abd, r_ref).max().item())
            ang_mod = float(_rotation_angle_deg(r0_abd, r_mod).max().item())
            if ang_ref > 2.0:
                rot_ratios.append(ang_mod / ang_ref)

        if sys_c.tet is not None:
            sl = sys_c.slices["tet"].sl
            j = tet_deformation_det(positions[sl], sys_c.tet.tets, sys_c.tet.dm_inv)
            inv_frac = float((j <= 0.0).float().mean().item())
            j_min = float(j.min().item())
            inv_tet_frac_peak = max(inv_tet_frac_peak, inv_frac)
            inv_tet_frac_end = inv_frac
            if inv_frac > 0.0:
                inv_tet_frames += 1
            min_det_f_peak = j_min if min_det_f_peak is None else min(min_det_f_peak, j_min)
            min_det_f_end = j_min

        frame_stretch_p99 = 1.0
        frame_stretch_max = 1.0
        if sys_c.cloth_model is not None:
            ratios = sys_c.cloth_model.edge_ratios(positions[sys_c.slices["cloth"].sl])
            frame_stretch_p99 = max(frame_stretch_p99, float(torch.quantile(ratios, 0.99).item()))
            frame_stretch_max = max(frame_stretch_max, float(ratios.max().item()))
        if sys_c.rod is not None:
            xr = positions[sys_c.slices["rod"].sl]
            rm = rod_metrics(xr, sys_c.rod.edges, sys_c.rod.rest_lengths)
            frame_stretch_p99 = max(frame_stretch_p99, 1.0 + float(rm["stretch_p99"]))
            e = sys_c.rod.edges
            rl = (xr[e[:, 1]] - xr[e[:, 0]]).norm(dim=-1) / sys_c.rod.rest_lengths.clamp_min(1e-12)
            frame_stretch_max = max(frame_stretch_max, float(rl.max().item()))
        stretch_p99_peak = max(stretch_p99_peak, frame_stretch_p99)
        stretch_max_peak = max(stretch_max_peak, frame_stretch_max)
        stretch_p99_end = frame_stretch_p99
        stretch_max_end = frame_stretch_max

        # --- Contact & observation-only net impulse ---
        cdiag = compute_coupled_contact_diagnostics(sys_c, positions)
        cdiag_ref = compute_coupled_contact_diagnostics(sys_c, x_ref_f)
        pen_f = float(cdiag["max_penetration_mm"])
        pen_ref_f = float(cdiag_ref["max_penetration_mm"])
        max_pen_mm = max(max_pen_mm, pen_f)
        ref_max_pen_mm = max(ref_max_pen_mm, pen_ref_f)
        max_excess_pen_mm = max(max_excess_pen_mm, max(0.0, pen_f - pen_ref_f))
        pen_node_frac_peak = max(pen_node_frac_peak, float(cdiag["pen_node_frac"]))
        imp_model_total = imp_model_total + cdiag["net_contact_force"] * sys_c.dt

    # Aggregate full-trajectory statistics
    if exploded:
        rel_e_mean = 1e6
        rel_e_p95 = 1e6
        rel_e_max = 1e6
        grad_norm_mean = 1e6
        grad_norm_max = 1e6
        grad_raw_max = 1e6
        grad_ulp_max = 0.0
        pos_nrmse = 1e6
        disp_ratio_mean = 0.0
        disp_ratio_key_mean = 0.0
    else:
        rel_arr = np.asarray(rel_e_safe_list, dtype=np.float64)
        rel_e_mean = float(np.mean(rel_arr)) if len(rel_arr) else 0.0
        rel_e_p95 = float(np.percentile(np.abs(rel_arr), 95)) if len(rel_arr) else 0.0
        rel_e_max = float(np.max(np.abs(rel_arr))) if len(rel_arr) else 0.0
        grad_norm_mean = float(np.mean(grad_res_norm_list)) if grad_res_norm_list else 0.0
        grad_norm_max = float(np.max(grad_res_norm_list)) if grad_res_norm_list else 0.0
        grad_raw_max = float(np.max(grad_res_f64_raw_list)) if grad_res_f64_raw_list else 0.0
        grad_ulp_max = float(np.max(grad_ulp_floor_list)) if grad_ulp_floor_list else 0.0
        rmse_pos = math.sqrt(float(np.mean(pos_sq_errs))) if pos_sq_errs else 0.0
        rms_ref_disp = math.sqrt(float(np.mean(ref_sq_disps))) if ref_sq_disps else 0.0
        pos_nrmse = rmse_pos / max(rms_ref_disp, 1e-3)
        disp_ratio_mean = float(np.mean(disp_ratios)) if disp_ratios else 1.0
        disp_ratio_key_mean = float(np.mean(disp_ratios_key)) if disp_ratios_key else disp_ratio_mean

    delta_j_contact = float((imp_model_total - imp_ref_total).norm().item())

    row = {
        "eval_version": EVAL_VERSION,
        "model": model_name,
        "combination": spec.combination,
        "scene": spec.name,
        "deploy_K": int(deploy_K),
        "frames": int(n_frames),
        "survived_frames": int(survived_frames),
        "exploded": bool(exploded),
        # 1. Optimization residual
        "relE_safe_mean": float(rel_e_mean),
        "relE_safe_p95": float(rel_e_p95),
        "relE_safe_max": float(rel_e_max),
        "grad_res_norm_mean": float(grad_norm_mean),
        "grad_res_norm_max": float(grad_norm_max),
        "grad_res_f64_raw_max": float(grad_raw_max),
        "grad_ulp_floor_rms_max": float(grad_ulp_max),
        "g_end_rms_mean": float(np.mean(g_end_rms_list)) if g_end_rms_list else (1e6 if exploded else 0.0),
        # 2. Dynamic activity
        "disp_ratio": float(disp_ratio_mean),
        "disp_ratio_key": float(disp_ratio_key_mean),
        "rot_ratio": float(np.mean(rot_ratios)) if rot_ratios else 1.0,
        "pos_nrmse": float(pos_nrmse),
        # 3. Conservation & trajectory
        "lin_mom_drift_max": float(lin_mom_drift_max),
        "lin_mom_free_axis_drift_max": float(lin_mom_free_drift_max),
        "ang_mom_drift_max": float(ang_mom_drift_max),
        "is_ang_conserved": bool(is_ang_conserved),
        "rot_err_max_deg": float(max(rot_errs_deg)) if rot_errs_deg else 0.0,
        "com_err_max_mm": float(max(com_errs_mm)) if com_errs_mm else 0.0,
        # 4. Geometric legality
        "inv_tet_frac_peak": float(inv_tet_frac_peak),
        "inv_tet_frac_end": float(inv_tet_frac_end),
        "inv_tet_frames": int(inv_tet_frames),
        "min_det_F_peak": None if min_det_f_peak is None else float(min_det_f_peak),
        "min_det_F_end": None if min_det_f_end is None else float(min_det_f_end),
        "abd_ortho_peak": float(abd_ortho_peak),
        "abd_ortho_end": float(abd_ortho_end),
        "stretch_p99_peak": float(stretch_p99_peak),
        "stretch_max_peak": float(stretch_max_peak),
        "stretch_p99_end": float(stretch_p99_end),
        "stretch_max_end": float(stretch_max_end),
        # 5. Contact & observation-only net contact impulse
        "max_excess_penetration_mm": float(max_excess_pen_mm),
        "max_penetration_mm": float(max_pen_mm),
        "ref_max_penetration_mm": float(ref_max_pen_mm),
        "pen_node_frac_peak": float(pen_node_frac_peak),
        "obs_delta_j_contact": float(delta_j_contact),
    }
    return SceneEvalResult(row=row, x_traj=torch.stack(traj_out, dim=0) if record_traj else None)


def aggregate_coupled_v2(
    model_name: str,
    rows: list[dict[str, Any]],
    *,
    prefix: str = "coupled",
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate coupled v2 rows with BOTH GM/median AND Worst-case (Max/P95) + hard gate verdict."""
    th = V2_GATE_THRESHOLDS if thresholds is None else thresholds
    n = max(1, len(rows))
    rel_means = [float(r["relE_safe_mean"]) for r in rows]
    grad_maxes = [float(r["grad_res_norm_max"]) for r in rows]
    disp_vals = [float(r["disp_ratio"]) for r in rows]
    disp_key_vals = [float(r["disp_ratio_key"]) for r in rows]
    nrmse_vals = [float(r["pos_nrmse"]) for r in rows]
    lin_free_vals = [float(r["lin_mom_free_axis_drift_max"]) for r in rows]
    ang_vals = [float(r["ang_mom_drift_max"]) for r in rows if r.get("is_ang_conserved")]
    rot_err_vals = [float(r["rot_err_max_deg"]) for r in rows]
    com_err_vals = [float(r["com_err_max_mm"]) for r in rows]
    inv_peak_vals = [float(r["inv_tet_frac_peak"]) for r in rows]
    inv_end_vals = [float(r["inv_tet_frac_end"]) for r in rows]
    inv_frames_vals = [int(r["inv_tet_frames"]) for r in rows]
    ortho_peak_vals = [float(r["abd_ortho_peak"]) for r in rows]
    stretch_p99_vals = [float(r["stretch_p99_peak"]) for r in rows]
    pen_vals = [float(r["max_penetration_mm"]) for r in rows]
    ref_pen_vals = [float(r.get("ref_max_penetration_mm", 0.0)) for r in rows]
    excess_pen_vals = [float(r.get("max_excess_penetration_mm", r["max_penetration_mm"])) for r in rows]
    grad_raw_maxes = [float(r.get("grad_res_f64_raw_max", r["grad_res_norm_max"])) for r in rows]
    obs_dj_vals = [float(r["obs_delta_j_contact"]) for r in rows]

    exploded_cnt = sum(1 for r in rows if r["exploded"])
    rel_gm = _geom_mean(rel_means)
    rel_worst = max(abs(v) for v in rel_means) if rel_means else 0.0
    rel_p95 = float(np.percentile([abs(v) for v in rel_means], 95)) if rel_means else 0.0
    worst_scene_rel = max(rows, key=lambda r: abs(float(r["relE_safe_mean"])))["scene"] if rows else ""
    worst_scene_disp = min(rows, key=lambda r: float(r["disp_ratio_key"]))["scene"] if rows else ""
    worst_scene_nrmse = max(rows, key=lambda r: float(r["pos_nrmse"]))["scene"] if rows else ""

    # Per-combination BOTH GM AND Worst-case (prevents ground_drop from masking 4way!)
    by_combo_gm: dict[str, float] = {}
    by_combo_worst: dict[str, float] = {}
    by_combo_disp_min: dict[str, float] = {}
    by_combo_nrmse_max: dict[str, float] = {}
    for combo in sorted({r["combination"] for r in rows}):
        sub = [r for r in rows if r["combination"] == combo]
        by_combo_gm[combo] = _geom_mean([float(r["relE_safe_mean"]) for r in sub])
        by_combo_worst[combo] = max(abs(float(r["relE_safe_mean"])) for r in sub)
        by_combo_disp_min[combo] = min(float(r["disp_ratio_key"]) for r in sub)
        by_combo_nrmse_max[combo] = max(float(r["pos_nrmse"]) for r in sub)

    # Hard multi-dimensional gate evaluation
    failures: list[str] = []
    if exploded_cnt > 0:
        failures.append(f"exploded={exploded_cnt}/{len(rows)}")
    if rel_gm > th["coupled_relE_safe_gm_max"]:
        failures.append(f"relE_safe_gm={rel_gm:.4f} > {th['coupled_relE_safe_gm_max']}")
    if rel_worst > th["coupled_relE_safe_worst_max"]:
        failures.append(f"relE_safe_worst={rel_worst:.4f} ({worst_scene_rel}) > {th['coupled_relE_safe_worst_max']}")
    if (max(grad_maxes) if grad_maxes else 0.0) > th["coupled_grad_res_norm_worst_max"]:
        failures.append(f"grad_res_norm_worst={max(grad_maxes):.4f} > {th['coupled_grad_res_norm_worst_max']}")
    min_disp = min(disp_vals) if disp_vals else 1.0
    max_disp = max(disp_vals) if disp_vals else 1.0
    min_disp_key = min(disp_key_vals) if disp_key_vals else 1.0
    if min_disp < th["coupled_disp_ratio_min"]:
        failures.append(f"dynamic_activity:disp_ratio_min={min_disp:.3f} < {th['coupled_disp_ratio_min']}")
    if max_disp > th["coupled_disp_ratio_max"]:
        failures.append(f"dynamic_activity:disp_ratio_max={max_disp:.3f} > {th['coupled_disp_ratio_max']}")
    if min_disp_key < th["coupled_disp_ratio_key_min"]:
        failures.append(f"dynamic_activity:disp_ratio_key_min={min_disp_key:.3f} ({worst_scene_disp}) < {th['coupled_disp_ratio_key_min']}")
    max_nrmse = max(nrmse_vals) if nrmse_vals else 0.0
    if max_nrmse > th["coupled_pos_nrmse_worst_max"]:
        failures.append(f"dynamic_activity:pos_nrmse_worst={max_nrmse:.3f} ({worst_scene_nrmse}) > {th['coupled_pos_nrmse_worst_max']}")
    max_lin_free = max(lin_free_vals) if lin_free_vals else 0.0
    if max_lin_free > th["coupled_lin_mom_free_drift_max"]:
        failures.append(f"conservation:lin_mom_free_drift={max_lin_free:.4f} > {th['coupled_lin_mom_free_drift_max']}")
    max_ang = max(ang_vals) if ang_vals else 0.0
    if max_ang > th["coupled_ang_mom_drift_max"]:
        failures.append(f"conservation:ang_mom_drift={max_ang:.4f} > {th['coupled_ang_mom_drift_max']}")
    max_rot_err = max(rot_err_vals) if rot_err_vals else 0.0
    if max_rot_err > th["coupled_rot_err_max_deg"]:
        failures.append(f"conservation:rot_err_max_deg={max_rot_err:.2f} > {th['coupled_rot_err_max_deg']}")
    max_com_err = max(com_err_vals) if com_err_vals else 0.0
    if max_com_err > th["coupled_com_err_max_mm"]:
        failures.append(f"conservation:com_err_max_mm={max_com_err:.2f} > {th['coupled_com_err_max_mm']}")
    max_inv_peak = max(inv_peak_vals) if inv_peak_vals else 0.0
    max_inv_end = max(inv_end_vals) if inv_end_vals else 0.0
    max_inv_frames = max(inv_frames_vals) if inv_frames_vals else 0
    if max_inv_peak > th["coupled_inv_tet_frac_peak_max"]:
        failures.append(f"geometric_legality:inv_tet_frac_peak={max_inv_peak:.4f} > {th['coupled_inv_tet_frac_peak_max']}")
    if max_inv_end > th["coupled_inv_tet_frac_end_max"]:
        failures.append(f"geometric_legality:inv_tet_frac_end={max_inv_end:.4f} > {th['coupled_inv_tet_frac_end_max']}")
    if max_inv_frames > th["coupled_inv_tet_frames_max"]:
        failures.append(f"geometric_legality:inv_tet_frames={max_inv_frames} > {int(th['coupled_inv_tet_frames_max'])}")
    max_ortho = max(ortho_peak_vals) if ortho_peak_vals else 0.0
    if max_ortho > th["coupled_abd_ortho_peak_max"]:
        failures.append(f"geometric_legality:abd_ortho_peak={max_ortho:.4f} > {th['coupled_abd_ortho_peak_max']}")
    max_stretch = max(stretch_p99_vals) if stretch_p99_vals else 1.0
    if max_stretch > th["coupled_stretch_p99_peak_max"]:
        failures.append(f"geometric_legality:stretch_p99_peak={max_stretch:.3f} > {th['coupled_stretch_p99_peak_max']}")
    max_pen = max(pen_vals) if pen_vals else 0.0
    max_ref_pen = max(ref_pen_vals) if ref_pen_vals else 0.0
    max_excess_pen = max(excess_pen_vals) if excess_pen_vals else 0.0
    if max_excess_pen > th["coupled_max_penetration_mm"]:
        failures.append(
            f"contact:excess_penetration_mm={max_excess_pen:.2f} > {th['coupled_max_penetration_mm']}"
            f" (raw={max_pen:.2f}, ref={max_ref_pen:.2f})",
        )

    return {
        "model": model_name,
        f"{prefix}_total": len(rows),
        f"{prefix}_exploded": exploded_cnt,
        f"{prefix}_relE_safe_gm": rel_gm,
        f"{prefix}_relE_safe_p95": rel_p95,
        f"{prefix}_relE_safe_worst": rel_worst,
        f"{prefix}_relE_safe_worst_scene": worst_scene_rel,
        f"{prefix}_grad_res_norm_median": float(np.median(grad_maxes)) if grad_maxes else 0.0,
        f"{prefix}_grad_res_norm_worst": max(grad_maxes) if grad_maxes else 0.0,
        f"{prefix}_grad_res_f64_raw_worst": max(grad_raw_maxes) if grad_raw_maxes else 0.0,
        f"{prefix}_disp_ratio_min": min_disp,
        f"{prefix}_disp_ratio_max": max_disp,
        f"{prefix}_disp_ratio_key_min": min_disp_key,
        f"{prefix}_disp_ratio_worst_scene": worst_scene_disp,
        f"{prefix}_pos_nrmse_median": float(np.median(nrmse_vals)) if nrmse_vals else 0.0,
        f"{prefix}_pos_nrmse_worst": max_nrmse,
        f"{prefix}_pos_nrmse_worst_scene": worst_scene_nrmse,
        f"{prefix}_lin_mom_free_drift_max": max_lin_free,
        f"{prefix}_ang_mom_drift_max": max_ang,
        f"{prefix}_rot_err_max_deg": max_rot_err,
        f"{prefix}_com_err_max_mm": max_com_err,
        f"{prefix}_inv_tet_frac_peak": max_inv_peak,
        f"{prefix}_inv_tet_frac_end": max_inv_end,
        f"{prefix}_inv_tet_frames_max": max_inv_frames,
        f"{prefix}_abd_ortho_peak": max_ortho,
        f"{prefix}_stretch_p99_peak": max_stretch,
        f"{prefix}_max_excess_penetration_mm": max_excess_pen,
        f"{prefix}_max_penetration_mm": max_pen,
        f"{prefix}_ref_max_penetration_mm": max_ref_pen,
        f"{prefix}_obs_delta_j_contact_max": max(obs_dj_vals) if obs_dj_vals else 0.0,
        f"{prefix}_by_combo_gm": by_combo_gm,
        f"{prefix}_by_combo_worst": by_combo_worst,
        f"{prefix}_by_combo_disp_min": by_combo_disp_min,
        f"{prefix}_by_combo_nrmse_max": by_combo_nrmse_max,
        f"{prefix}_gate_pass": len(failures) == 0,
        f"{prefix}_gate_failures": failures,
        "scenes_evaluated": n,
    }


def evaluate_coupled_suite_v2(
    model_name: str,
    stepper: CoupledStepperProtocol,
    specs: list[CoupledCrucibleSpec],
    ref_cache_dir: Path,
    device: torch.device,
    *,
    deploy_K: int,
    prefix: str = "coupled",
    frames_override: int | None = None,
    step_ref_max_iter: int = 150,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        n_f = int(frames_override) if frames_override is not None else spec.frames
        ref_payload = build_or_load_coupled_ref(spec.system, n_f, ref_cache_dir)
        res = evaluate_coupled_scene_v2(
            model_name, stepper, spec, ref_payload, device,
            deploy_K=deploy_K, frames_override=n_f, step_ref_max_iter=step_ref_max_iter,
        )
        rows.append(res.row)
    summary = aggregate_coupled_v2(model_name, rows, prefix=prefix)
    return rows, summary


def evaluate_single_family_guard_v2(
    model_name: str,
    ckpt_path: str,
    deploy_K: int,
    out_dir: Path,
    *,
    examples_dir: Path,
    configs_dir: Path,
    tet_truth_path: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run the 30-scene 4-family single-family guard at STRICT `deploy_K` (GM + Worst-case)."""
    import sys

    from .suite import main as suite_main

    sf_dir = out_dir / f"single_family_{model_name}_K{deploy_K}"
    sf_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        "nedo-eval-suite",
        "--ckpt", str(ckpt_path),
        "--name", model_name,
        "--out-dir", str(sf_dir),
        "--k", str(deploy_K),
        "--examples", str(examples_dir),
        "--configs", str(configs_dir),
        "--device", device,
        "--fused",
    ]
    if tet_truth_path is not None:
        argv += ["--tet-truth", str(tet_truth_path)]

    prev_argv = sys.argv
    try:
        sys.argv = argv
        suite_main()
    finally:
        sys.argv = prev_argv

    jsonl = sf_dir / f"foundation_eval_{model_name}.jsonl"
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    out: dict[str, Any] = {
        "single_family_total": len(rows),
        "single_family_exploded": sum(1 for r in rows if r["exploded"]),
        "single_family_deploy_K": int(deploy_K),
    }
    for fam in ("cloth", "tet", "abd", "rod"):
        sub = [r for r in rows if r["family"] == fam]
        vals = [float(r["rel_energy_gap"]) for r in sub]
        out[f"sf_{fam}_gm"] = _geom_mean(vals)
        out[f"sf_{fam}_worst"] = max(abs(v) for v in vals) if vals else 0.0
        out[f"sf_{fam}_worst_scene"] = max(sub, key=lambda r: abs(float(r["rel_energy_gap"])))["scene"] if sub else ""
        out[f"sf_{fam}_exploded"] = sum(1 for r in sub if r["exploded"])
    # Specifically extract two_layers_dt60_ipc for historical guard tracking
    tl = next((r for r in rows if r["scene"] == "two_layers_dt60_ipc"), None)
    if tl is not None:
        out["sf_two_layers_ipc"] = float(tl["rel_energy_gap"])
    return out


def calibrate_noise_floor(
    ckpt_path: str,
    model_name: str,
    out_path: Path,
    device: torch.device,
    *,
    deploy_K: int = 15,
    repeats: int = 3,
) -> dict[str, Any]:
    """Run identical checkpoint `repeats` consecutive times on unloaded GPU to calibrate latency jitter band."""
    network = load_optimizer(ckpt_path, device)
    runs: list[dict[str, float]] = []
    for _ in range(repeats):
        runs.append(benchmark_e2e_10k(network, device, K=deploy_K, warmup_frames=5, timed_frames=30))

    e2e_vals = [r["e2e_frame_ms_10k"] for r in runs]
    p50_vals = [r["e2e_frame_p50_ms_10k"] for r in runs]
    nn_vals = [r["nn_fused_ms"] for r in runs]
    mean_e2e = float(np.mean(e2e_vals))
    std_e2e = float(np.std(e2e_vals, ddof=1)) if len(e2e_vals) > 1 else 0.0
    span_pct = (max(e2e_vals) - min(e2e_vals)) / max(mean_e2e, 1e-6) * 100.0
    # TIE half-bandwidth = max(2 * std_pct, span_pct, 2.0%)
    tie_band_pct = max(2.0 * (std_e2e / max(mean_e2e, 1e-6) * 100.0), span_pct, 2.0)

    payload = {
        "eval_version": EVAL_VERSION,
        "model": model_name,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": file_sha256(Path(ckpt_path)),
        "deploy_K": int(deploy_K),
        "repeats": int(repeats),
        "gpu_env": capture_gpu_snapshot(),
        "e2e_frame_ms_runs": e2e_vals,
        "e2e_p50_ms_runs": p50_vals,
        "nn_fused_ms_runs": nn_vals,
        "e2e_mean_ms": mean_e2e,
        "e2e_std_ms": std_e2e,
        "e2e_span_pct": span_pct,
        "tie_band_pct": tie_band_pct,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_eval_v2(
    ckpt_path: str,
    model_name: str,
    out_dir: Path,
    ref_cache_dir: Path,
    device: torch.device,
    *,
    deploy_K: int = 15,
    parent_name: str = "",
    rollout_frames: int = 300,
    include_holdout: bool = False,
    skip_e2e: bool = False,
    skip_coupled: bool = False,
    skip_single_family: bool = False,
    skip_rollout: bool = False,
    examples_dir: Path | None = None,
    configs_dir: Path | None = None,
    tet_truth_path: Path | None = None,
    require_official_assets: bool = False,
    step_ref_max_iter: int = 150,
) -> dict[str, Any]:
    """Execute full eval-v2 gate strictly bound to `deploy_K` and append to `eval_v2_results.jsonl`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    network = load_optimizer(ckpt_path, device)
    n_params = sum(p.numel() for p in network.parameters())

    record: dict[str, Any] = {
        "eval_version": EVAL_VERSION,
        "model": model_name,
        "parent": parent_name,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": file_sha256(Path(ckpt_path)),
        "git_sha": get_git_sha(),
        "eval_harness_sha": compute_eval_harness_sha(),
        "deploy_K": int(deploy_K),
        "params": int(n_params),
        "gpu_env": capture_gpu_snapshot(),
    }

    # 1. E2E 10k latency (P50 / P95 + component breakdown + DAT diagnostics)
    if not skip_e2e:
        e2e = benchmark_e2e_10k(network, device, K=deploy_K, warmup_frames=5, timed_frames=30)
        (out_dir / f"e2e_10k_{model_name}_K{deploy_K}.json").write_text(json.dumps(e2e, indent=2) + "\n")
        record.update({
            "e2e_frame_ms_10k": float(e2e["e2e_frame_ms_10k"]),
            "e2e_p50_ms_10k": float(e2e["e2e_frame_p50_ms_10k"]),
            "e2e_p95_ms_10k": float(e2e["e2e_frame_p95_ms_10k"]),
            "nn_fused_ms_10k": float(e2e["nn_fused_ms"]),
            "phys_grad_hess_ms_10k": float(e2e["phys_grad_hess_ms"]),
            "collision_dat_ms_10k": float(e2e["dat_contact_ms"]),
            "overhead_ms_10k": float(e2e["overhead_ms"]),
            "e2e_dat_truncation_rate": float(e2e["dat_truncation_rate"]),
            "e2e_contact_refresh_per_frame": float(e2e["contact_refresh_per_frame"]),
        })

    # 2. Coupled Dev (20 scenes, full-trajectory frame-by-frame) + Optional Sealed Holdout (8 scenes)
    # Deterministic reductions + fixed seed for all accuracy suites (E2E above kept at native inference mode).
    prev_det = _set_deterministic_eval(True, seed=0)
    try:
        if not skip_coupled:
            stepper = LearnedCoupledStepper(network, device)
            dev_specs = build_coupled_crucibles(device)
            dev_rows, dev_sum = evaluate_coupled_suite_v2(
                model_name, stepper, dev_specs, ref_cache_dir, device,
                deploy_K=deploy_K, prefix="coupled_dev", step_ref_max_iter=step_ref_max_iter,
            )
            _save_rows(out_dir / f"coupled_dev_v2_{model_name}_K{deploy_K}", dev_rows)
            record.update(dev_sum)

            if include_holdout:
                ho_specs = build_holdout_coupled_crucibles(device)
                ho_rows, ho_sum = evaluate_coupled_suite_v2(
                    model_name, stepper, ho_specs, ref_cache_dir, device,
                    deploy_K=deploy_K, prefix="coupled_holdout", step_ref_max_iter=step_ref_max_iter,
                )
                _save_rows(out_dir / f"coupled_holdout_v2_{model_name}_K{deploy_K}", ho_rows)
                record.update(ho_sum)

        # 3. Single-family 30-scene guard at STRICT `deploy_K`
        if not skip_single_family:
            assert examples_dir is not None and configs_dir is not None, "examples_dir & configs_dir required for single_family"
            sf = evaluate_single_family_guard_v2(
                model_name, ckpt_path, deploy_K, out_dir,
                examples_dir=examples_dir, configs_dir=configs_dir,
                tet_truth_path=tet_truth_path, device=str(device),
            )
            record.update(sf)

        # 4. 300-frame closed-loop rollout (separating stress_no_explode vs physical)
        if not skip_rollout:
            r_rows, r_sum = evaluate_rollout_300f(
                model_name, network, device, frames=rollout_frames, K=deploy_K,
                examples_dir=examples_dir, configs_dir=configs_dir,
                require_official_assets=require_official_assets,
            )
            _save_rows(out_dir / f"rollout_v2_{rollout_frames}f_{model_name}_K{deploy_K}", r_rows)
            phys_rows = [r for r in r_rows if r.get("category", "physical") != "stress_no_explode"]
            stress_rows = [r for r in r_rows if r.get("category") == "stress_no_explode"]
            phys_surv = sum(1 for r in phys_rows if not r["exploded"] and r["survived_frames"] == rollout_frames)
            stress_surv = sum(1 for r in stress_rows if not r["exploded"] and r["survived_frames"] == rollout_frames)
            record.update({
                "rollout_300f_survival": float(r_sum["rollout_300f_survival"]),
                "rollout_300f_survived": int(r_sum["rollout_300f_survived_scenes"]),
                "rollout_300f_total": int(r_sum["rollout_300f_total_scenes"]),
                "rollout_phys_survived": int(phys_surv),
                "rollout_phys_total": int(len(phys_rows)),
                "rollout_stress_survived": int(stress_surv),
                "rollout_stress_total": int(len(stress_rows)),
                "squishy_ball_dt60_stress_survived": float(r_sum.get("squishy_ball_dt60_stress_survived", -1.0)),
                "squishy_ball_dt300_dat_phys_survived": float(r_sum.get("squishy_ball_dt300_dat_phys_survived", -1.0)),
            })
    finally:
        torch.use_deterministic_algorithms(prev_det)

    # Overall gate pass check
    all_failures: list[str] = []
    if not skip_coupled:
        all_failures.extend(record.get("coupled_dev_gate_failures", []))
        if include_holdout:
            all_failures.extend([f"holdout:{f}" for f in record.get("coupled_holdout_gate_failures", [])])
    if not skip_single_family and record.get("single_family_exploded", 0) > 0:
        all_failures.append(f"single_family_exploded={record['single_family_exploded']}")
    if not skip_rollout and record.get("rollout_phys_survived", 0) < record.get("rollout_phys_total", 0):
        all_failures.append(f"rollout_phys={record['rollout_phys_survived']}/{record['rollout_phys_total']}")

    record["eval_v2_gate_pass"] = len(all_failures) == 0
    record["eval_v2_gate_failures"] = all_failures
    record["eval_wall_seconds"] = round(time.perf_counter() - t_start, 2)

    jsonl_path = out_dir / "eval_v2_results.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def _save_rows(stem: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, allow_nan=False) + "\n")
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Run eval-v2 Multi-Dimensional Quantitative Gate.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--parent", type=str, default="")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--ref-cache", type=str, required=True)
    p.add_argument("--deploy-k", type=int, required=True, help="Declared deploy_K bound across ALL metrics.")
    p.add_argument("--rollout-frames", type=int, default=300)
    p.add_argument("--include-holdout", action="store_true", help="Unlock 8-scene sealed holdout (freeze only).")
    p.add_argument("--skip-e2e", action="store_true")
    p.add_argument("--skip-coupled", action="store_true")
    p.add_argument("--skip-single-family", action="store_true")
    p.add_argument("--skip-rollout", action="store_true")
    p.add_argument("--examples-dir", type=str, default=None)
    p.add_argument("--configs-dir", type=str, default=None)
    p.add_argument("--tet-truth", type=str, default=None)
    p.add_argument("--require-official-assets", action="store_true")
    p.add_argument("--step-ref-max-iter", type=int, default=150)
    p.add_argument("--calibrate-noise-floor", type=int, default=0, help="If >0, run N repeats of E2E timing and exit.")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.calibrate_noise_floor > 0:
        nf = calibrate_noise_floor(
            args.ckpt, args.name, Path(args.out) / "noise_floor.json", device,
            deploy_K=args.deploy_k, repeats=args.calibrate_noise_floor,
        )
        print(json.dumps(nf, indent=2), flush=True)
        return

    rec = run_eval_v2(
        args.ckpt,
        args.name,
        Path(args.out),
        Path(args.ref_cache),
        device,
        deploy_K=args.deploy_k,
        parent_name=args.parent,
        rollout_frames=args.rollout_frames,
        include_holdout=args.include_holdout,
        skip_e2e=args.skip_e2e,
        skip_coupled=args.skip_coupled,
        skip_single_family=args.skip_single_family,
        skip_rollout=args.skip_rollout,
        examples_dir=Path(args.examples_dir) if args.examples_dir else None,
        configs_dir=Path(args.configs_dir) if args.configs_dir else None,
        tet_truth_path=Path(args.tet_truth) if args.tet_truth else None,
        require_official_assets=args.require_official_assets,
        step_ref_max_iter=args.step_ref_max_iter,
    )
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
