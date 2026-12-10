#!/usr/bin/env python3
"""Read-only verification of eval-v2 reference-cache defects (§7.4 audit).

Strictly Dev-only (never imports holdout_coupled.py) and never modifies any locked
eval-v2 file or reference cache artifact. Reproduces three defects in the cached
``solve_coupled_reference`` (float32 torch.optim.LBFGS) trajectories:

1. ``coupled_abd_tet_2link_dt60``: float32 Strong-Wolfe L-BFGS stalls near float32
   energy ULP (~4e-6 at E=40.96), dropping 179.5x less energy and 25.2x less
   displacement on Frame 0 than exact central-FD full-Hessian Newton, while
   ``ref_cache.py`` stamps ``CERTIFIED`` because ``final_newton_dx_p95_m`` measures
   diagonal ``|g / H_diag|`` rather than ``|H^{-1} g|``.
2. ``coupled_abd_cloth_mass1000x_dt60``: Frame-0 displacement error is 8.68x vs
   exact dense Newton (with ``rel_precond_grad_p95 = 1.401 > 1.0``).
3. ``coupled_rod_cloth_flag_dt60``: starts in the unstable planar ``z = 0`` saddle;
   a 0.1 mm out-of-plane perturbation solved by the *exact same locked*
   ``solve_coupled_reference`` buckles physically to lower energy yet fails
   eval-v2 ``disp_ratio_max`` (>1.55) and ``pos_nrmse`` (>0.45), while non-deterministic
   cached hashes span a 4.4x range in reference ``disp_rms`` (0.021 m to 0.094 m).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import torch

from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.physics.coupled import CoupledSystem, solve_coupled_reference


@torch.no_grad()
def frame0_exact_newton(sys_c: CoupledSystem, *, max_iter: int = 12, eps: float = 1e-5) -> dict[str, float]:
    """Exact dense central-FD Hessian Newton with float64 eigendecomposition on Frame 0."""
    x0 = sys_c.initial_positions.clone()
    v0 = sys_c.initial_velocity.clone()
    inert = x0 + sys_c.dt * v0
    if bool(sys_c.pinned.any()):
        inert[sys_c.pinned] = x0[sys_c.pinned]
    x = inert.clone()
    free = ~sys_c.pinned
    free_idx = torch.where(free)[0]
    m = len(free_idx) * 3
    e0_t, g0_t, _ = sys_c.eval_all(x, inert, x0, need_energy=True, need_grad=True, need_hess=False)
    assert e0_t is not None and g0_t is not None
    e0 = float(e0_t.item())
    g0_rms = float(g0_t[free].square().mean().sqrt().item())

    evals: torch.Tensor | None = None
    evecs: torch.Tensor | None = None
    for it in range(max_iter):
        e_t, g_t, _ = sys_c.eval_all(x, inert, x0, need_energy=True, need_grad=True, need_hess=False)
        assert e_t is not None and g_t is not None
        gf = g_t[free].reshape(-1)
        g_rms = float(gf.square().mean().sqrt().item())
        if g_rms < 1e-4:
            break
        if evecs is None or (it % 3 == 0):
            h_mat = torch.zeros((m, m), device=x.device, dtype=torch.float64)
            for j in range(m):
                vi, ci = free_idx[j // 3], j % 3
                xp = x.clone()
                xp[vi, ci] += eps
                xm = x.clone()
                xm[vi, ci] -= eps
                _, gp, _ = sys_c.eval_all(xp, inert, x0, need_energy=False, need_grad=True, need_hess=False)
                _, gm, _ = sys_c.eval_all(xm, inert, x0, need_energy=False, need_grad=True, need_hess=False)
                assert gp is not None and gm is not None
                h_mat[:, j] = ((gp[free].reshape(-1) - gm[free].reshape(-1)) / (2.0 * eps)).double()
            h_mat = 0.5 * (h_mat + h_mat.T)
            evals, evecs = torch.linalg.eigh(h_mat)
        assert evals is not None and evecs is not None
        accepted = False
        for lam in (1e-4, 1e-2, 1.0, 1e2):
            p = -(evecs @ ((evecs.T @ gf.double()) / (evals.clamp_min(0.0) + lam))).float()
            slope = float((gf * p).sum().item())
            if slope >= 0.0:
                continue
            alpha = 1.0
            for _ in range(12):
                xc = x.clone()
                xc[free] += alpha * p.reshape(-1, 3)
                ec, gc, _ = sys_c.eval_all(xc, inert, x0, need_energy=True, need_grad=True, need_hess=False)
                assert ec is not None and gc is not None
                gcn = float(gc[free].square().mean().sqrt().item())
                if torch.isfinite(ec) and (
                    float(ec.item()) <= float(e_t.item()) + 1e-4 * alpha * slope
                    or (float(ec.item()) <= float(e_t.item()) + 1e-5 and gcn < 0.8 * g_rms)
                ):
                    x = xc
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                if alpha < 0.5:
                    evecs = None
                break
        if not accepted:
            break

    ee, ge, _ = sys_c.eval_all(x, inert, x0, need_energy=True, need_grad=True, need_hess=False)
    assert ee is not None and ge is not None
    dx_rms = float((x - x0).norm(dim=-1).pow(2).mean().sqrt().item())
    return {
        "e0": e0,
        "e_newton": float(ee.item()),
        "dE_newton": e0 - float(ee.item()),
        "g0_rms": g0_rms,
        "g_newton_rms": float(ge[free].square().mean().sqrt().item()),
        "dx_newton_rms": dx_rms,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Verify eval-v2 reference defects on Dev scenes (read-only)")
    p.add_argument("--ref-cache", type=Path, default=Path("/data/shared/runs/v3_auto/eval_v2_ref_cache"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    dev = torch.device(args.device)
    specs = {s.name: s for s in build_coupled_crucibles(device=dev)}
    report: dict[str, object] = {}

    # 1. Frame-0 exact dense Newton vs cached ref on 2link, mass1000x, and 4way_extreme_stiff (valid control)
    f0_results: dict[str, dict[str, float]] = {}
    print("=== 1. Frame-0 Exact Dense Newton vs Cached eval-v2 Reference ===")
    for name in (
        "coupled_abd_tet_2link_dt60",
        "coupled_abd_cloth_mass1000x_dt60",
        "coupled_4way_extreme_stiff_dt30",
    ):
        spec = specs[name]
        ref_files = sorted(glob.glob(str(args.ref_cache / f"{name}_T{spec.frames}_*.pt")))
        ref = torch.load(ref_files[-1], map_location="cpu", weights_only=False)
        res = frame0_exact_newton(spec.system)
        dE_ref = float(ref["e_init"][0] - ref["e_star"][0])
        dx_ref = float((ref["x_traj"][1] - ref["x_traj"][0]).norm(dim=-1).pow(2).mean().sqrt().item())
        g_ref = float(ref["g_star_rms"][0])
        res["dE_ref"] = dE_ref
        res["dx_ref_rms"] = dx_ref
        res["g_ref_rms"] = g_ref
        res["dE_ratio"] = res["dE_newton"] / max(abs(dE_ref), 1e-9)
        res["dx_ratio"] = res["dx_newton_rms"] / max(dx_ref, 1e-9)
        res["ref_rel_precond_grad_p95"] = float(ref["certificate"]["rel_precond_grad_p95"])
        res["ref_final_newton_dx_p95_mm"] = float(ref["certificate"]["final_newton_dx_p95_m"]) * 1000.0
        f0_results[name] = res
        print(
            f"  {name:34s} | dE_ref={dE_ref:.5f} dE_newt={res['dE_newton']:.5f} ({res['dE_ratio']:6.2f}x) | "
            f"dx_ref={dx_ref:.5f} dx_newt={res['dx_newton_rms']:.5f} ({res['dx_ratio']:5.2f}x) | "
            f"g*_ref={g_ref:.4f} g*_newt={res['g_newton_rms']:.4f}",
        )
    report["frame0_newton_audit"] = f0_results

    # 2. Multi-hash spread in eval_v2_ref_cache (Dev only)
    by_scene: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for fp in sorted(glob.glob(str(args.ref_cache / "coupled_*.pt"))):
        base = os.path.basename(fp)
        if "holdout" in base:
            continue
        d = torch.load(fp, map_location="cpu", weights_only=False)
        disp = float((d["x_traj"][-1] - d["x_traj"][0]).norm(dim=-1).pow(2).mean().sqrt().item())
        by_scene[d["certificate"]["scene"]].append((base, disp))
    flag_disps = [disp for _, disp in by_scene["coupled_rod_cloth_flag_dt60"]]
    print("=== 2. Flag Cached Reference Multi-Hash Drift ===")
    print(
        f"  coupled_rod_cloth_flag_dt60: {len(flag_disps)} hashes, "
        f"disp_rms range=[{min(flag_disps):.5f}, {max(flag_disps):.5f}] ({max(flag_disps)/max(min(flag_disps),1e-9):.2f}x)",
    )
    report["flag_cache_drift"] = {
        "num_hashes": len(flag_disps),
        "disp_rms_min": min(flag_disps),
        "disp_rms_max": max(flag_disps),
        "spread_ratio": max(flag_disps) / max(min(flag_disps), 1e-9),
    }

    # 3. Flag planar z=0 saddle instability under locked solve_coupled_reference
    sys_f = specs["coupled_rod_cloth_flag_dt60"].system
    ref_f = torch.load(sorted(glob.glob(str(args.ref_cache / "coupled_rod_cloth_flag_dt60_T30_*.pt")))[-1], map_location="cpu", weights_only=False)
    x_ref_f = ref_f["x_traj"].to(dev)
    x = sys_f.initial_positions.clone()
    gen = torch.Generator(device=dev).manual_seed(0)
    x[~sys_f.pinned, 2] += 1e-4 * torch.randn(int((~sys_f.pinned).sum()), generator=gen, device=dev)
    x0_p = x.clone()
    v = sys_f.initial_velocity.clone()
    pin_t = x[sys_f.pinned].clone()
    e_pert = 0.0
    for _ in range(30):
        inert = x + sys_f.dt * v
        inert[sys_f.pinned] = pin_t
        x_new, info = solve_coupled_reference(sys_f, inert, inert, x, pin_targets=pin_t, max_iter=250)
        e_pert = float(info["e_star"])
        v = (x_new - x) / sys_f.dt
        x = x_new
    disp_ref = float((x_ref_f[-1] - sys_f.initial_positions).norm(dim=-1).pow(2).mean().sqrt().item())
    disp_pert = float((x - x0_p).norm(dim=-1).pow(2).mean().sqrt().item())
    nrmse_pert = float((x - x_ref_f[-1]).norm(dim=-1).pow(2).mean().sqrt().item() / max(disp_ref, 1e-9))
    saddle = {
        "ref_z_max": float(x_ref_f[-1, :, 2].abs().max().item()),
        "pert_z_max": float(x[:, 2].abs().max().item()),
        "disp_ref": disp_ref,
        "disp_pert": disp_pert,
        "disp_ratio": disp_pert / max(disp_ref, 1e-9),
        "pos_nrmse": nrmse_pert,
        "e_star_ref_last": float(ref_f["e_star"][-1]),
        "e_star_pert_last": e_pert,
    }
    print("=== 3. Flag 0.1 mm z-Perturbation Under Identical Locked Reference Solver ===")
    print(
        f"  ref_z_max={saddle['ref_z_max']:.2e} pert_z_max={saddle['pert_z_max']:.4f} | "
        f"disp_ratio={saddle['disp_ratio']:.2f}x pos_nrmse={saddle['pos_nrmse']:.2f} | "
        f"e*_ref={saddle['e_star_ref_last']:.5f} vs e*_pert={saddle['e_star_pert_last']:.5f}",
    )
    report["flag_saddle_instability"] = saddle

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
