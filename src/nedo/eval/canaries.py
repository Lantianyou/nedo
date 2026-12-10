"""Four Adversarial Canary Refutation Tests for eval-v2.1.

`eval-v2.1` is NOT allowed to be enabled unless ALL 4/4 canary tests are
caught and rejected by their targeted quantitative gate/certifier dimensions, while the
certified classical `ref` passes cleanly:
  1. FrozenCanaryStepper             -> caught by `dynamic_activity` (disp_ratio / pos_nrmse)
  2. DriftingCanaryStepper           -> caught by `conservation` (lin/ang momentum & rot/CoM drift)
  3. PancakeInversionCanaryStepper   -> caught by `geometric_legality` (det F <= 0 / inv_tet_frac)
  4. FrozenRefCertifierCanary        -> old eval-v2 frozen float32 `coupled_abd_tet_2link_dt60` ref
                                        MUST be rejected (`status == "INVALID_EXAM"`) by the new
                                        float64 full-frame certifier.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from ..physics.coupled import CoupledSystem
from .coupled_benchmarks import CoupledCrucibleSpec, build_coupled_crucibles
from .eval_v2 import evaluate_coupled_suite_v2
from .holdout_coupled import build_holdout_coupled_crucibles
from .ref_cache import certify_coupled_trajectory

DEFAULT_FROZEN_2LINK_FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval_v2_frozen_2link_ref.pt"
)
LEGACY_SHARED_2LINK_PATH = Path(
    "/data/shared/runs/v3_auto/eval_v2_ref_cache/coupled_abd_tet_2link_dt60_T30_c99158800e0a090a.pt",
)


class ExactRefCanaryStepper:
    """Control stepper: replays certified `ref` exact trajectory (MUST PASS)."""

    def __init__(self) -> None:
        self._x_ref: torch.Tensor | None = None

    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None:
        self._x_ref = ref_payload["x_traj"].to(device=sys_c.device, dtype=torch.float32)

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
        del sys_c, positions, velocity, inertial, pin_targets, K
        assert self._x_ref is not None
        return self._x_ref[frame + 1].clone(), False


class FrozenCanaryStepper:
    """Canary 1: scales exact ref step by `step_scale` (0.0 or 0.15) -> slow-motion freeze."""

    def __init__(self, step_scale: float = 0.15) -> None:
        self.step_scale = float(step_scale)
        self._x_ref: torch.Tensor | None = None

    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None:
        self._x_ref = ref_payload["x_traj"].to(device=sys_c.device, dtype=torch.float32)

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
        del velocity, inertial, K
        assert self._x_ref is not None
        dx_ref = self._x_ref[frame + 1] - self._x_ref[frame]
        cand = positions + self.step_scale * dx_ref
        if pin_targets is not None and bool(sys_c.pinned.any()):
            cand[sys_c.pinned] = pin_targets
        return cand, False


class DriftingCanaryStepper:
    """Canary 2: overlays small rigid-body linear & angular drift onto exact ref."""

    def __init__(
        self,
        lin_vel_drift: tuple[float, float, float] = (0.08, -0.06, 0.04),
        ang_deg_per_sec: float = 55.0,
    ) -> None:
        self.lin_vel_drift = lin_vel_drift
        self.ang_deg_per_sec = float(ang_deg_per_sec)
        self._x_ref: torch.Tensor | None = None

    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None:
        self._x_ref = ref_payload["x_traj"].to(device=sys_c.device, dtype=torch.float32)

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
        del positions, velocity, inertial, K
        assert self._x_ref is not None
        t = (frame + 1) * sys_c.dt
        x = self._x_ref[frame + 1].clone()
        # Small rotation around Z + small translation drift about CoM
        theta = math.radians(self.ang_deg_per_sec * t)
        c, s = math.cos(theta), math.sin(theta)
        rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=x.device)
        com = x.mean(dim=0, keepdim=True)
        drift = torch.tensor(self.lin_vel_drift, dtype=torch.float32, device=x.device) * t
        x = (x - com) @ rot.T + com + drift
        if pin_targets is not None and bool(sys_c.pinned.any()):
            x[sys_c.pinned] = pin_targets
        return x, False


class PancakeInversionCanaryStepper:
    """Canary 3: finite & bounded (no NaN), injects persistent local `det F <= 0` tet inversion."""

    def __init__(self, invert_start_frame: int = 3) -> None:
        self.invert_start_frame = int(invert_start_frame)
        self._x_ref: torch.Tensor | None = None

    def reset_scene(self, sys_c: CoupledSystem, ref_payload: dict[str, Any]) -> None:
        self._x_ref = ref_payload["x_traj"].to(device=sys_c.device, dtype=torch.float32)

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
        del positions, velocity, inertial, K
        assert self._x_ref is not None
        x = self._x_ref[frame + 1].clone()
        if frame >= self.invert_start_frame and sys_c.tet is not None:
            sl = sys_c.slices["tet"].sl
            xt = x[sl].clone()
            # Reflect the upper half of tet nodes across the midplane -> bounded, finite, det F < 0 pancake!
            y_mid = float(xt[:, 1].median().item())
            xt[:, 1] = y_mid - 0.5 * (xt[:, 1] - y_mid)
            x[sl] = xt
        if pin_targets is not None and bool(sys_c.pinned.any()):
            x[sys_c.pinned] = pin_targets
        return x, False


def build_canary_specs(device: torch.device) -> list[CoupledCrucibleSpec]:
    """Select representative scenes exercising all 3 canary failure modes cleanly and fast."""
    dev_by_name = {s.name: s for s in build_coupled_crucibles(device)}
    ho_by_name = {s.name: s for s in build_holdout_coupled_crucibles(device)}
    return [
        dev_by_name["coupled_4way_crane_assembly_dt60"],      # dynamic activity + tet + ABD + rod + cloth
        dev_by_name["coupled_abd_cloth_clamp_dt30"],          # symmetric rigid clamp
        ho_by_name["holdout_abd_tet_zerog_free_dt60"],        # zero-gravity free rigid + tet (conservation + det F)
    ]


def run_frozen_ref_certifier_canary(
    device: torch.device,
    *,
    frozen_ref_path: Path | None = None,
) -> dict[str, Any]:
    """Canary 4: old eval-v2 frozen float32 `coupled_abd_tet_2link_dt60` ref MUST be rejected by certifier."""
    path = frozen_ref_path
    if path is None:
        path = DEFAULT_FROZEN_2LINK_FIXTURE if DEFAULT_FROZEN_2LINK_FIXTURE.exists() else LEGACY_SHARED_2LINK_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Canary 4 frozen eval-v2 2link fixture missing at {path}; expected {DEFAULT_FROZEN_2LINK_FIXTURE}",
        )
    frozen_payload = torch.load(path, map_location="cpu", weights_only=False)
    dev_by_name = {s.name: s for s in build_coupled_crucibles(device)}
    sys_2link = dev_by_name["coupled_abd_tet_2link_dt60"].system
    cert = certify_coupled_trajectory(
        sys_2link,
        frozen_payload,
        solver_name="legacy_eval_v2_float32_LBFGS_frozen",
    )
    rejected = (not cert.converged) and (cert.status == "INVALID_EXAM")
    return {
        "expect_pass": False,
        "actual_pass": bool(cert.converged),
        "status": cert.status,
        "verified": rejected,
        "fixture_path": str(path),
        "rel_precond_grad_p95": cert.rel_precond_grad_p95,
        "rel_precond_grad_max": cert.rel_precond_grad_max,
        "final_newton_dx_p95_m": cert.final_newton_dx_p95_m,
        "final_newton_dx_max_m": cert.final_newton_dx_max_m,
        "diag_newton_dx_p95_m": cert.diag_newton_dx_p95_m,
        "energy_monotone_rate": cert.energy_monotone_rate,
    }


def run_canary_refutation_suite(
    ref_cache_dir: Path,
    device: torch.device,
    *,
    frames_override: int = 12,
    frozen_ref_path: Path | None = None,
) -> dict[str, Any]:
    """Run ExactRef (must PASS) + all 4 Canary refutation tests (all 4/4 MUST BE CAUGHT)."""
    specs = build_canary_specs(device)

    results: dict[str, Any] = {}
    cases = [
        ("exact_ref_control", ExactRefCanaryStepper(), True, ""),
        ("canary1_frozen", FrozenCanaryStepper(step_scale=0.15), False, "dynamic_activity:"),
        ("canary2_drifting", DriftingCanaryStepper(lin_vel_drift=(0.08, -0.06, 0.04), ang_deg_per_sec=55.0), False, "conservation:"),
        ("canary3_pancake_inversion", PancakeInversionCanaryStepper(invert_start_frame=3), False, "geometric_legality:"),
    ]

    caught_count = 0
    control_passed = False

    for name, stepper, expect_pass, required_reason_prefix in cases:
        _, summary = evaluate_coupled_suite_v2(
            name, stepper, specs, ref_cache_dir, device,
            deploy_K=15, prefix="canary", frames_override=frames_override, step_ref_max_iter=0,
        )
        gate_pass = bool(summary["canary_gate_pass"])
        failures: list[str] = list(summary["canary_gate_failures"])
        if expect_pass:
            ok = gate_pass
            control_passed = ok
        else:
            has_expected = any(f.startswith(required_reason_prefix) for f in failures)
            ok = (not gate_pass) and has_expected
            if ok:
                caught_count += 1
        results[name] = {
            "expect_pass": expect_pass,
            "actual_pass": gate_pass,
            "required_reason_prefix": required_reason_prefix,
            "gate_failures": failures,
            "verified": ok,
            "disp_ratio_key_min": summary["canary_disp_ratio_key_min"],
            "pos_nrmse_worst": summary["canary_pos_nrmse_worst"],
            "lin_mom_free_drift_max": summary["canary_lin_mom_free_drift_max"],
            "ang_mom_drift_max": summary["canary_ang_mom_drift_max"],
            "rot_err_max_deg": summary["canary_rot_err_max_deg"],
            "inv_tet_frac_peak": summary["canary_inv_tet_frac_peak"],
            "inv_tet_frames_max": summary["canary_inv_tet_frames_max"],
        }

    c4 = run_frozen_ref_certifier_canary(device, frozen_ref_path=frozen_ref_path)
    results["canary4_frozen_ref_certifier"] = c4
    if c4["verified"]:
        caught_count += 1

    all_ok = control_passed and caught_count == 4
    return {
        "all_passed": all_ok,
        "control_passed": control_passed,
        "canaries_caught": caught_count,
        "canaries_total": 4,
        "details": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run eval-v2 3/3 Canary Fake-Solver Refutation Suite.")
    p.add_argument("--ref-cache", type=str, default="/tmp/nedo_eval_v2_canary_cache")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    res = run_canary_refutation_suite(Path(args.ref_cache), dev, frames_override=args.frames)
    print(json.dumps(res, indent=2), flush=True)
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
