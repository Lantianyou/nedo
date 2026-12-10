"""Read-only verification of eval-v2.1 gate feasibility using an exact float64 reference Oracle.

Feeds the certified float64 reference trajectory ``x_traj`` directly into locked
``evaluate_coupled_scene_v2`` (zero solver error vs reference) and compares
float32 vs float64 terminal gradient residuals and physical ground penetration.
Never modifies any locked eval file and never touches Sealed Holdout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.eval.eval_v2 import aggregate_coupled_v2, evaluate_coupled_scene_v2
from nedo.eval.ref_cache import build_or_load_coupled_ref, compute_coupled_contact_diagnostics


class ExactFloat64RefOracle:
    """Oracle stepper returning the certified float64 reference frame x_traj[frame + 1]."""

    def __init__(self) -> None:
        self.traj: torch.Tensor | None = None

    def reset_scene(self, sys_c, ref_payload: dict) -> None:
        self.traj = ref_payload["x_traj"].to(device=sys_c.initial_positions.device, dtype=torch.float32)

    def step_frame(self, frame: int, sys_c, positions, velocity, inertial, pin_targets, K: int):
        del sys_c, positions, velocity, inertial, pin_targets, K
        assert self.traj is not None
        return self.traj[frame + 1].clone(), False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref-cache", default="/data/shared/runs/v4_auto/eval_v2_1_ref_cache")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    ref_dir = Path(args.ref_cache)
    specs = build_coupled_crucibles(device)
    oracle = ExactFloat64RefOracle()
    rows = []

    print("=== 1. Exact Certified Float64 Ref Oracle on eval-v2.1 Dev 20 ===")
    for spec in specs:
        sys_c = spec.system
        ref = build_or_load_coupled_ref(sys_c, spec.frames, ref_dir)
        res = evaluate_coupled_scene_v2(
            "ORACLE_EXACT_F64_REF", oracle, spec, ref, device, deploy_K=30, frames_override=spec.frames,
        )
        r = res.row
        rows.append(r)

        if r["grad_res_norm_max"] > 0.9 or r["max_penetration_mm"] > 12.0:
            x_f64 = ref["x_traj_f64"].to(device=device, dtype=torch.float64)
            free = ~sys_c.pinned
            pin_targets_64 = sys_c.initial_positions[sys_c.pinned].double() if bool(sys_c.pinned.any()) else None
            worst_info = (0.0, -1, 0.0, 0.0, 0.0, 0.0)
            for fr in range(spec.frames):
                x_prev_64 = x_f64[fr]
                v_prev_64 = (
                    sys_c.initial_velocity.double()
                    if fr == 0
                    else (x_f64[fr] - x_f64[fr - 1]) / float(sys_c.dt)
                )
                x_tilde_64 = x_prev_64 + float(sys_c.dt) * v_prev_64
                if pin_targets_64 is not None:
                    x_tilde_64[sys_c.pinned] = pin_targets_64
                x_star_64 = x_f64[fr + 1]

                _, g0_64, _ = sys_c.eval_f64(x_tilde_64, x_tilde_64, x_prev_64)
                _, ge_64, _ = sys_c.eval_f64(x_star_64, x_tilde_64, x_prev_64)
                g0_rms_64 = float(g0_64[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
                ge_rms_64 = float(ge_64[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0

                _, g0_32, _ = sys_c.eval_all(
                    x_tilde_64.float(), x_tilde_64.float(), x_prev_64.float(),
                    need_energy=False, need_grad=True, need_hess=False,
                )
                _, ge_32, _ = sys_c.eval_all(
                    x_star_64.float(), x_tilde_64.float(), x_prev_64.float(),
                    need_energy=False, need_grad=True, need_hess=False,
                )
                assert g0_32 is not None and ge_32 is not None
                g0_rms_32 = float(g0_32[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
                ge_rms_32 = float(ge_32[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
                gr_32 = ge_rms_32 / max(g0_rms_32, 1e-6)
                if gr_32 > worst_info[0]:
                    worst_info = (gr_32, fr, g0_rms_32, ge_rms_32, g0_rms_64, ge_rms_64)

            gk_info = []
            if sys_c.abd is not None and sys_c.abd.ground_k > 0:
                gk_info.append(f"abd_gk={sys_c.abd.ground_k:.0e}")
            if sys_c.tet is not None and sys_c.tet.has_ground:
                gk_info.append(f"tet_gk={sys_c.tet.ground_k:.0e}")
            if sys_c.cloth_ground_k > 0:
                gk_info.append(f"cloth_gk={sys_c.cloth_ground_k:.0e}")
            if sys_c.rod is not None and sys_c.rod.has_ground:
                gk_info.append(f"rod_gk={sys_c.rod.ground_k:.0e}")
            pen_f64 = max(
                float(compute_coupled_contact_diagnostics(sys_c, x_f64[fr + 1].float())["max_penetration_mm"])
                for fr in range(spec.frames)
            )
            gr32, wfr, g0_32v, ge_32v, g0_64v, ge_64v = worst_info
            print(
                f"  FAIL-ON-ORACLE {r['scene']:35s} | "
                f"gRes_eval={r['grad_res_norm_max']:.4f} (fr={wfr}: f32 ge/g0={ge_32v:.3e}/{g0_32v:.3e}={gr32:.3f} vs "
                f"f64 ge/g0={ge_64v:.2e}/{g0_64v:.3e}={ge_64v / max(g0_64v, 1e-12):.2e}) | "
                f"pen={r['max_penetration_mm']:.2f}mm (f64={pen_f64:.2f}mm {' '.join(gk_info)})"
            )

    summary = aggregate_coupled_v2("ORACLE_EXACT_F64_REF", rows, prefix="coupled_dev")
    fails = summary.get("coupled_dev_gate_failures", [])
    print("\n=== 2. Aggregate eval-v2.1 Gate Audit for Exact Float64 Ref Oracle ===")
    print(f"  Total gate failures on EXACT certified reference: {len(fails)}")
    for f in fails:
        print(f"    - {f}")
    print(
        f"  All other Oracle metrics (PASS): relE_gm={summary.get('coupled_dev_relE_safe_gm', 0.0):.6f}, "
        f"relE_worst={summary.get('coupled_dev_relE_safe_worst', 0.0):.6f}, "
        f"disp_min={summary.get('coupled_dev_disp_ratio_min', 0.0):.4f}, "
        f"pos_nrmse={summary.get('coupled_dev_pos_nrmse_worst', 0.0):.6f}, "
        f"rot_err={summary.get('coupled_dev_rot_err_max_deg', 0.0):.4f}deg, "
        f"com_err={summary.get('coupled_dev_com_err_max_mm', 0.0):.4f}mm, "
        f"dP={summary.get('coupled_dev_lin_mom_free_axis_drift_max', 0.0):.6f}, "
        f"dL={summary.get('coupled_dev_ang_mom_drift_max', 0.0):.6f}, "
        f"inv_tet={summary.get('coupled_dev_inv_tet_frames', 0)}, "
        f"abd_ortho={summary.get('coupled_dev_abd_ortho_peak', 0.0):.6f}"
    )


if __name__ == "__main__":
    main()
