#!/usr/bin/env python3
"""Benchmark Stage 3 (P5): Multi-Environment GPU Batched CoupledSystem on RTX 4090.

Measures wall ms/batch-step, amortized ms/env-step, env-steps/sec, VRAM, and exact
0-penetration / ABD orthogonality / joint drift across B = 1, 4, 8, 16, 32, 64, 128
parallel environments on US-1 (dexterous 3-finger hand) and US-2 (soft fingers + cloth).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from nedo.bench_hoi.scenes_stories import build_user_story_scene
from nedo.nn.hybrid_abd_gnn import ContactEdgeEquivariantGNN
from nedo.physics.abd import abd_metrics
from nedo.physics.batched_coupled import BatchedCoupledHOIEngine


def _load_stage2_model(ckpt_path: str | None, device: torch.device) -> ContactEdgeEquivariantGNN | None:
    if not ckpt_path or not Path(ckpt_path).exists():
        return None
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = ContactEdgeEquivariantGNN(
        hidden_dim=int(cfg.get("hidden_dim", 48)),
        n_layers=int(cfg.get("n_layers", 2)),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def bench_scene(
    tag: str,
    scene_name: str,
    batch_sizes: list[int],
    *,
    device: torch.device,
    model: ContactEdgeEquivariantGNN | None = None,
    K: int = 8,
    scale_frames: int = 24,
    full_quality_B: int = 32,
    full_frames: int = 72,
) -> dict[str, Any]:
    out: dict[str, Any] = {"scaling": {}, "full_72f": {}}
    prob = build_user_story_scene(scene_name, device=device)
    abd_sl = prob.system.slices["abd"].sl

    for B in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        eng = BatchedCoupledHOIEngine(prob, batch_size=B, model=model, n_soft_sweeps=2)
        xb, vb = eng.initial_state()
        ms_list: list[float] = []
        pen_tot = 0
        max_ortho = 0.0
        max_jdrift = 0.0
        exploded = False
        n_f = full_frames if B == full_quality_B else scale_frames
        for f in range(n_f):
            xb, vb, ms = eng.step(xb, vb, f, K=K)
            if f >= 2:
                ms_list.append(ms)
            # Check penetrations on all frames for B <= 32, or every 4th frame + final for B >= 64
            if B <= 32 or (f % 4 == 0) or (f == n_f - 1):
                pen_tot += eng.count_penetrations(xb)
            m0 = abd_metrics(xb[0, abd_sl], prob.system.abd.lengths, prob.system.abd.joints)
            max_ortho = max(max_ortho, float(m0.get("ortho_err_rms", 0.0)))
            max_jdrift = max(max_jdrift, float(m0.get("joint_drift_max_mm", 0.0)))
            if not bool(torch.isfinite(xb).all().item()) or float(xb.abs().max().item()) > 1e3:
                exploded = True
                break

        mean_ms = sum(ms_list) / max(1, len(ms_list))
        ms_sorted = sorted(ms_list)
        p50_ms = ms_sorted[len(ms_sorted) // 2] if ms_sorted else mean_ms
        ms_per_env = mean_ms / B
        env_steps_s = 1000.0 / max(ms_per_env, 1e-9)
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        rec = {
            "B": B,
            "frames": n_f,
            "K": K,
            "batch_mean_ms": mean_ms,
            "batch_p50_ms": p50_ms,
            "ms_per_env_step": ms_per_env,
            "env_steps_per_sec": env_steps_s,
            "penetrations_checked": pen_tot,
            "ortho_err_rms_max": max_ortho,
            "joint_drift_max_mm": max_jdrift,
            "vram_peak_mb": vram_mb,
            "exploded": exploded,
        }
        out["scaling"][f"B{B}"] = rec
        if B == full_quality_B:
            out["full_72f"] = rec
        print(
            f"[stage3 {tag.upper()}] B={B:3d} ({n_f:2d}f, K={K}): "
            f"batch={mean_ms:6.2f}ms | {ms_per_env:6.3f} ms/env-step | {env_steps_s:7.1f} env-steps/s | "
            f"pen={pen_tot} ortho={max_ortho:.2e} jdrift={max_jdrift:.2f}mm vram={vram_mb:.0f}MB exp={exploded}",
            flush=True,
        )
        del eng, xb, vb
        torch.cuda.empty_cache()

    # Also measure pure GPU Pass-1 DAT (reproj=0, still exact 0-penetration!) at B=32, 64, 128
    out["gpu_only_dat_scaling"] = {}
    for B_g in [b for b in batch_sizes if b >= 32]:
        torch.cuda.empty_cache()
        eng_g = BatchedCoupledHOIEngine(
            prob, batch_size=B_g, model=model, n_soft_sweeps=2, dat_max_reproject_passes=0
        )
        xg, vg = eng_g.initial_state()
        ms_g: list[float] = []
        pen_g = 0
        max_o_g = 0.0
        max_j_g = 0.0
        for f in range(scale_frames):
            xg, vg, ms = eng_g.step(xg, vg, f, K=K)
            if f >= 2:
                ms_g.append(ms)
            if (f % 4 == 0) or (f == scale_frames - 1):
                pen_g += eng_g.count_penetrations(xg)
            m0 = abd_metrics(xg[0, abd_sl], prob.system.abd.lengths, prob.system.abd.joints)
            max_o_g = max(max_o_g, float(m0.get("ortho_err_rms", 0.0)))
            max_j_g = max(max_j_g, float(m0.get("joint_drift_max_mm", 0.0)))
        mean_g = sum(ms_g) / max(1, len(ms_g))
        mpe_g = mean_g / B_g
        eps_g = 1000.0 / max(mpe_g, 1e-9)
        out["gpu_only_dat_scaling"][f"B{B_g}"] = {
            "B": B_g,
            "batch_mean_ms": mean_g,
            "ms_per_env_step": mpe_g,
            "env_steps_per_sec": eps_g,
            "penetrations_checked": pen_g,
            "ortho_err_rms_max": max_o_g,
            "joint_drift_max_mm": max_j_g,
        }
        print(
            f"[stage3-gpuDAT {tag.upper()}] B={B_g:3d} ({scale_frames}f, K={K}): "
            f"batch={mean_g:6.2f}ms | {mpe_g:6.3f} ms/env-step | {eps_g:7.1f} env-steps/s | "
            f"pen={pen_g} ortho={max_o_g:.2e} jdrift={max_j_g:.2f}mm",
            flush=True,
        )
        del eng_g, xg, vg
        torch.cuda.empty_cache()

    # Also verify genuine per-environment action independence at B=8!
    eng8 = BatchedCoupledHOIEngine(prob, batch_size=8, model=model, n_soft_sweeps=2)
    x8, v8 = eng8.initial_state()
    n_srv = eng8._total_servos_per_env
    t_indep = torch.linspace(-0.4, 0.4, 8, device=device)[:, None].expand(8, n_srv).contiguous()
    for f in range(5):
        x8, v8, _ = eng8.step(x8, v8, f, K=K, servo_targets_b=t_indep)
    indep_spread = float((x8[-1] - x8[0]).abs().max().item())
    indep_pen = eng8.count_penetrations(x8)
    out["independent_action_check"] = {
        "B": 8,
        "frames": 5,
        "env7_vs_env0_max_diff_m": indep_spread,
        "penetrations": indep_pen,
    }
    print(
        f"[stage3 {tag.upper()}] independent per-env actions (B=8): spread={indep_spread:.4f}m pen={indep_pen}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-ckpt", default="/tmp/nedo_audit_out/hybrid_abd_gnn_stage2.pt")
    ap.add_argument("--no-gnn", action="store_true")
    ap.add_argument("--out-json", default="/tmp/nedo_audit_out/stage3_rtx4090.json")
    ap.add_argument("--batch-sizes", default="1,4,8,16,32,64,128")
    ap.add_argument("--K", type=int, default=8)
    args = ap.parse_args()

    dev = torch.device("cuda")
    bs_list = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    model = None if args.no_gnn else _load_stage2_model(args.stage2_ckpt, dev)
    print(f"[stage3] device={torch.cuda.get_device_name(dev)} gnn_loaded={model is not None} B={bs_list}", flush=True)

    results: dict[str, Any] = {"gnn_loaded": model is not None, "K": args.K}
    for tag, scene_name in [
        ("us1", "story_dex_hand_inhand_reorient"),
        ("us2", "story_soft_fingers_cloth_fold"),
    ]:
        results[tag] = bench_scene(tag, scene_name, bs_list, device=dev, model=model, K=args.K)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
