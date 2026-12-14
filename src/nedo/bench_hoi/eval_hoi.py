"""Quantitative Multi-Solver Evaluation Engine for the NeDO-HOI L2-MVP Guard Set."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..bench_v2.protocols import eval_protocol_a
from ..bench_v2.solvers import (
    BenchSolver,
    BlockJacobiPCGSolver,
    DampedNewtonCCDSolver,
    DATDiagnostics,
    StepOutcome,
    _DATTracker,
)
from ..benchmark.adapter import NPCOv2BenchSolver
from ..numerics.dynamic_contact_amg import extract_problem_contact_pack
from .certify import HOIRefCertificate, certify_hoi_scene
from .gates import (
    HOISceneEvalReport,
    aggregate_hoi_group_geomeans,
    evaluate_hoi_scene_gates,
)
from .physics_hoi import HOIBenchProblem
from .scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene

_extract_problem_contact_pack = extract_problem_contact_pack


class CheatingViscousGraspSolver:
    """Deliberately flawed solver that injects artificial anti-gravity/viscous freeze on the object.

    Used exclusively as an anti-cheating verification probe to prove that `hoi_canary_low_fric_slip`
    (L2-MVP #4 Negative Control Canary) reliably catches viscous/sticky cheating solvers on Stage-1.
    """

    def __init__(self, *, name: str = "canary_cheater_sticky_viscous") -> None:
        self.name = name
        self.is_learned = False
        self._inner = DampedNewtonCCDSolver(name="_inner_newton", cg_iters=16)

    def reset_scene(self, problem: Any) -> None:
        self._inner.reset_scene(problem)

    @torch.no_grad()
    def solve_step(
        self,
        problem: Any,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: Any,
        ctx: Any,
        *,
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        out = self._inner.solve_step(
            problem, x_curr, v_curr, body_curr, ctrl, ctx,
            K=K, wall_budget_ms=wall_budget_ms,
            target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref,
        )
        # Cheat: rigidly glue object COM vertical motion to follow the average jaw y-motion!
        if isinstance(problem, HOIBenchProblem) and problem.n_bodies >= 3:
            pos = out.positions.clone()
            ob = problem.object_body_id
            jaw_dy = 0.5 * ((pos[4 * 1, 1] - x_curr[4 * 1, 1]) + (pos[4 * 2, 1] - x_curr[4 * 2, 1]))
            obj_dy = pos[4 * ob, 1] - x_curr[4 * ob, 1]
            if float(jaw_dy.item()) > float(obj_dy.item()):
                delta_y = jaw_dy - obj_dy
                pos[4 * ob : 4 * ob + 4, 1] += delta_y
            return StepOutcome(
                positions=pos,
                body_positions=out.body_positions,
                exploded=out.exploded,
                iters_run=out.iters_run,
                wall_ms=out.wall_ms,
                time_to_eps_ms=out.time_to_eps_ms,
                dat_diag=out.dat_diag,
            )
        return out


class _FastDATTracker(_DATTracker):
    """Zero-per-iteration-host-sync drop-in replacement for ``_DATTracker`` (exact ``DATDiagnostics``)."""

    def __init__(self, free_mask: torch.Tensor) -> None:
        self.free = free_mask
        dev = free_mask.device
        self._n_free_t = free_mask.to(dtype=torch.float64).sum().clamp_min(1.0)
        self._clip_sum = torch.zeros((), dtype=torch.float64, device=dev)
        self._waste_n_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._waste_t_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._prop_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._iters = 0
        self.delta_e_posts: list[float] = []
        self.refreshes = 0

    def record(
        self,
        x_before: torch.Tensor,
        x_proposed: torch.Tensor,
        x_projected: torch.Tensor,
        clipped_mask: torch.Tensor,
        contact_normals: torch.Tensor,
        needs_refresh: bool,
        e_before: float,
        e_after: float,
    ) -> None:
        f = self.free
        self._clip_sum.add_(clipped_mask[f].to(dtype=torch.float64).sum() / self._n_free_t)
        dx_prop = (x_proposed - x_before)[f].double()
        waste = (x_proposed - x_projected)[f].double()
        nrm = contact_normals[f].double()
        n_len = nrm.norm(dim=-1, keepdim=True)
        has_n = n_len > 1e-8
        n_hat = torch.where(has_n, nrm / n_len.clamp_min(1e-8), torch.zeros_like(nrm))

        w_dot_n = (waste * n_hat).sum(dim=-1, keepdim=True)
        w_normal = w_dot_n * n_hat
        w_tangent = waste - w_normal

        self._waste_n_sq.add_((w_normal * w_normal).sum())
        self._waste_t_sq.add_((w_tangent * w_tangent).sum())
        self._prop_sq.add_((dx_prop * dx_prop).sum())
        self._iters += 1
        if math.isfinite(e_before) and math.isfinite(e_after):
            self.delta_e_posts.append(e_before - e_after)
        if needs_refresh:
            self.refreshes += 1

    def finalize(self) -> DATDiagnostics:
        vals = torch.stack((self._clip_sum, self._waste_n_sq, self._waste_t_sq, self._prop_sq)).cpu().tolist()
        clip_sum, wn2, wt2, prop2 = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        denom = math.sqrt(max(prop2, 0.0)) + 1e-12
        return DATDiagnostics(
            clip_frac=clip_sum / max(1, self._iters),
            waste_norm_ratio_normal=math.sqrt(max(wn2, 0.0)) / denom,
            waste_norm_ratio_tangent=math.sqrt(max(wt2, 0.0)) / denom,
            delta_e_post_mean=float(sum(self.delta_e_posts) / max(1, len(self.delta_e_posts))),
            dat_refreshes=self.refreshes,
        )


@torch.no_grad()
def evaluate_solver_on_hoi_scene(
    problem: HOIBenchProblem,
    solver: BenchSolver,
    ref_payload: dict[str, Any],
    cert: HOIRefCertificate,
    *,
    K: int = 15,
) -> HOISceneEvalReport:
    """Run Protocol A + HOI Protocol B with full physical telemetry and Stage-1 hard gates."""
    pa = eval_protocol_a(problem, solver, ref_payload, K=K)

    # Protocol B closed-loop rollout collecting full HOI telemetry every frame
    T = int(problem.manifest.num_frames)
    x = problem.initial_positions.float().clone()
    v = problem.initial_velocity.float().clone()
    solver.reset_scene(problem)

    x_traj = [x.clone()]
    total_pen = 0
    total_tun = 0
    total_inv = 0
    min_clear_m = float("inf")
    ortho_max = 0.0
    det_min = 1.0
    drift_max_mm = 0.0
    lim_deg_max = 0.0
    dal_f_list: list[float] = []
    dal_t_list: list[float] = []
    cone_max = 0.0
    dissip_min = 0.0
    contact_forces: list[np.ndarray] = []
    wall_ms_list: list[float] = []
    exploded = False

    for frame in range(T):
        ctrl = problem.control_at(frame)
        ctx = problem.prepare_step(x, None, ctrl)
        outcome = solver.solve_step(problem, x, v, None, ctrl, ctx, K=K)
        wall_ms_list.append(outcome.wall_ms)

        if outcome.exploded or not bool(torch.isfinite(outcome.positions).all()):
            exploded = True
            break

        x_next = outcome.positions.float()
        rep = problem.audit_penetrations(x, x_next, None, None)
        total_pen += rep.body_penetrations + rep.self_intersections
        total_tun += rep.tunneling_events
        min_clear_m = min(min_clear_m, rep.min_clearance_m)

        tel = problem.compute_hoi_telemetry(x_next, x, v, ctx)
        total_inv += tel.inverted_tets
        ortho_max = max(ortho_max, tel.abd_ortho_err_max)
        det_min = min(det_min, tel.abd_det_min)
        drift_max_mm = max(drift_max_mm, tel.joint_drift_max_mm)
        lim_deg_max = max(lim_deg_max, tel.joint_limit_viol_max_deg)
        dal_f_list.append(tel.dalembert_force_res)
        dal_t_list.append(tel.dalembert_torque_res)
        cone_max = max(cone_max, tel.max_friction_cone_ratio)
        dissip_min = min(dissip_min, tel.min_friction_dissipation)
        contact_forces.append(tel.net_contact_force_obj)

        v = (x_next - x) / problem.dt
        x = x_next
        x_traj.append(x.clone())

    x_traj_t = torch.stack(x_traj, dim=0)
    x_ref_t = ref_payload["x_traj_f64"].to(device=problem.device, dtype=torch.float32)
    macro = problem.macroscopic_metrics(x_traj_t, None, x_ref_t)

    # Non-freeze displacement ratio vs Float64 reference
    t_cmp = min(len(x_traj_t), len(x_ref_t))
    disp_model = float((x_traj_t[:t_cmp] - x_traj_t[0:1]).norm(dim=-1).mean().item())
    disp_ref = float((x_ref_t[:t_cmp] - x_ref_t[0:1]).norm(dim=-1).mean().item())
    disp_ratio = disp_model / max(disp_ref, 1e-6) if disp_ref > 1e-6 else 1.0

    jitter_d2 = 0.0
    if len(contact_forces) >= 3:
        arr = np.stack(contact_forces, axis=0).astype(np.float64)
        d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        denom = float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1)))) + 1e-8
        jitter_d2 = float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1)))) / denom

    report = HOISceneEvalReport(
        scene_id=problem.manifest.scene_id,
        group=problem.manifest.group,
        solver_name=solver.name,
        K=K,
        bifurcation_class=cert.bifurcation_class,
        stage1_pass=False,
        proto_a_gap_median=pa.rel_energy_gap_median,
        proto_a_gap_mean=pa.rel_energy_gap_mean,
        proto_a_precond_grad=pa.precond_grad_res_mean,
        proto_a_wall_ms=pa.step_wall_ms_mean,
        exploded=exploded,
        total_penetrations=total_pen,
        total_tunneling=total_tun,
        inverted_tets=total_inv,
        min_clearance_mm=(min_clear_m * 1000.0) if math.isfinite(min_clear_m) else float("inf"),
        abd_ortho_err_max=ortho_max,
        abd_det_min=det_min,
        joint_drift_max_mm=drift_max_mm,
        joint_limit_viol_max_deg=lim_deg_max,
        dalembert_force_res_p95=float(np.percentile(dal_f_list, 95)) if dal_f_list else float("inf"),
        dalembert_torque_res_p95=float(np.percentile(dal_t_list, 95)) if dal_t_list else float("inf"),
        friction_cone_ratio_max=cone_max,
        friction_dissip_min=dissip_min,
        obj_pos_err_max_mm=float(macro.get("obj_pos_err_max_mm", 0.0)),
        obj_rot_err_max_deg=float(macro.get("obj_rot_err_max_deg", 0.0)),
        obj_lift_mm=float(macro.get("obj_lift_mm", 0.0)),
        obj_net_rot_deg=float(macro.get("obj_net_rot_deg", 0.0)),
        disp_ratio=disp_ratio,
        contact_force_jitter_d2=jitter_d2,
        step_wall_ms_mean=float(np.mean(wall_ms_list)) if wall_ms_list else 0.0,
    )
    return evaluate_hoi_scene_gates(
        report,
        object_char_size_m=problem.object_char_size_m,
        d_hat=problem.d_hat,
        negative_control=bool(problem.extra_metadata.get("negative_control", False)),
        ref_jitter_d2=cert.ref_contact_jitter_d2,
    )


def build_default_hoi_solvers(
    device: torch.device | str = "cuda",
    *,
    checkpoints: list[tuple[str, str]] | None = None,
    include_cheater: bool = True,
    learned_mode: str | None = None,
    include_block_jacobi: bool = True,
    cfg_overrides: Mapping[str, Any] | None = None,
) -> list[BenchSolver]:
    """Build classical + unified NPCO v2 + anti-cheating canary solver suite.

    ``learned_mode`` is accepted for backward CLI compatibility and ignored: all checkpoints run
    through the single canonical :class:`NPCOv2BenchSolver` path.
    """
    del learned_mode
    dev = torch.device(device)
    solvers: list[BenchSolver] = [
        DampedNewtonCCDSolver(name="baseline_damped_newton_ccd", cg_iters=20),
    ]
    if include_block_jacobi:
        solvers.append(BlockJacobiPCGSolver(name="baseline_block_jacobi_pcg", damping=0.5, line_search=True))

    ckpt_list = checkpoints
    if ckpt_list is None:
        candidates = [
            ("npco_v2", "checkpoints/npco_v2.pt"),
        ]
        ckpt_list = [(label, path) for label, path in candidates if Path(path).exists()]

    overrides: dict[str, Any] = {"use_fused_kernels": dev.type == "cuda"}
    if cfg_overrides:
        overrides.update(cfg_overrides)

    for label, path in ckpt_list:
        solvers.append(
            NPCOv2BenchSolver.from_checkpoint(
                path,
                device=dev,
                name=label,
                cfg_overrides=overrides,
            )
        )

    if include_cheater:
        solvers.append(CheatingViscousGraspSolver())
    return solvers


def run_hoi_benchmark(
    cache_dir: str | Path,
    *,
    scene_ids: tuple[str, ...] = L2_MVP_SCENE_IDS,
    solvers: list[BenchSolver] | None = None,
    K_values: tuple[int, ...] = (15,),
    device: torch.device | str = "cuda",
    num_frames: int | None = None,
    run_bifurcation_probes: bool = True,
) -> dict[str, Any]:
    """Certify (or load) Float64 references and run multi-solver quantitative HOI evaluation."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    solver_list = build_default_hoi_solvers(dev) if solvers is None else solvers

    refs: dict[str, tuple[dict[str, Any], HOIRefCertificate]] = {}
    problems: dict[str, HOIBenchProblem] = {}
    for sid in scene_ids:
        payload, cert = certify_hoi_scene(
            sid, cache_dir, device=dev, num_frames=num_frames, run_bifurcation_probes=run_bifurcation_probes
        )
        refs[sid] = (payload, cert)
        overrides: dict[str, Any] = {}
        if num_frames is not None:
            overrides["num_frames"] = int(num_frames)
        problems[sid] = build_hoi_scene(sid, device=dev, **overrides)

    by_k: dict[str, Any] = {}
    for K in K_values:
        solver_reports: dict[str, list[dict[str, Any]]] = {}
        solver_groups: dict[str, dict[str, float]] = {}
        solver_pass_rates: dict[str, dict[str, int]] = {}
        for solver in solver_list:
            reps: list[HOISceneEvalReport] = []
            for sid in scene_ids:
                t_s = time.perf_counter()
                payload, cert = refs[sid]
                rep = evaluate_solver_on_hoi_scene(problems[sid], solver, payload, cert, K=K)
                reps.append(rep)
                st = "PASS" if rep.stage1_pass else "FAIL"
                print(
                    f"  [K={K}] {solver.name:28s} | {sid:28s} | {st} | gap={rep.proto_a_gap_median:.2e} "
                    f"| lift={rep.obj_lift_mm:5.1f}mm | pos={rep.obj_pos_err_max_mm:5.2f}mm "
                    f"| rot={rep.obj_rot_err_max_deg:5.2f}deg | ({time.perf_counter()-t_s:.1f}s)",
                    flush=True,
                )
            solver_reports[solver.name] = [r.to_dict() for r in reps]
            solver_groups[solver.name] = aggregate_hoi_group_geomeans(reps)
            solver_pass_rates[solver.name] = {
                "passed": sum(1 for r in reps if r.stage1_pass),
                "total": len(reps),
            }
        by_k[str(K)] = {
            "reports": solver_reports,
            "group_gm_gap": solver_groups,
            "pass_counts": solver_pass_rates,
        }

    return {
        "scene_ids": list(scene_ids),
        "K_values": list(K_values),
        "certificates": {sid: cert.to_dict() for sid, (_, cert) in refs.items()},
        "by_k": by_k,
        "wall_s": time.perf_counter() - t0,
    }


def format_hoi_scorecard_markdown(summary: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown scorecard from `run_hoi_benchmark` output."""
    lines: list[str] = []
    lines.append("# NeDO-HOI L2-MVP Guard Set Quantitative Scorecard\n")
    lines.append("## 1. Float64 Anti-Bifurcation Reference Certificates\n")
    lines.append(
        "| Scene | Group | Status | Bifurcation | Nodes | Max ‖g‖∞ | d'Alembert F/τ | Creep (mm/s) | Pert Δ (mm) | dt/2 Δ (mm) | Lift (mm) | Rot (°) |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sid, c in summary["certificates"].items():
        creep = f"{c['static_creep_mm_s']:.3f}" if c["static_creep_mm_s"] is not None else "—"
        lines.append(
            f"| `{sid}` | `{c['group']}` | **{c['status']}** | `{c['bifurcation_class']}` | "
            f"{c['n_nodes']} | {c['max_grad_inf']:.2e} | "
            f"{c['dalembert_force_res_p95']:.3f}/{c['dalembert_torque_res_p95']:.3f} | "
            f"{creep} | {c['perturbation_delta_m']*1000:.3f} | {c['half_dt_delta_m']*1000:.3f} | "
            f"{c['obj_lift_mm']:.1f} | {c['obj_net_rot_deg']:.1f} |"
        )

    for k_str, kb in summary["by_k"].items():
        lines.append(f"\n## 2. Multi-Solver Quantitative Results (K = {k_str})\n")
        lines.append(
            "| Solver | Pass | Scene | Stage-1 | Proto-A Gap | 6D Pos (mm) | 6D Rot (°) | Lift (mm) | d'Alembert F | Ortho Err | Pen/Tun | Wall (ms) | Violations |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
        for sname, rows in kb["reports"].items():
            pc = kb["pass_counts"][sname]
            for r in rows:
                st = "PASS" if r["stage1_pass"] else "FAIL"
                v_txt = "; ".join(f"{v['rule']}={v['value']}" for v in r["violations"]) or "—"
                gap_s = f"{r['proto_a_gap_median']:.3e}" if math.isfinite(r["proto_a_gap_median"]) else "inf"
                lines.append(
                    f"| `{sname}` | {pc['passed']}/{pc['total']} | `{r['scene_id']}` | **{st}** | "
                    f"{gap_s} | {r['obj_pos_err_max_mm']:.2f} | {r['obj_rot_err_max_deg']:.2f} | "
                    f"{r['obj_lift_mm']:.1f} | {r['dalembert_force_res_p95']:.3f} | "
                    f"{r['abd_ortho_err_max']:.2e} | {r['total_penetrations']}/{r['total_tunneling']} | "
                    f"{r['step_wall_ms_mean']:.1f} | {v_txt} |"
                )
    return "\n".join(lines) + "\n"
