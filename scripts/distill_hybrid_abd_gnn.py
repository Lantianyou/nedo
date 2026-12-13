#!/usr/bin/env python3
"""Distill Stage 2 (P4) ContactEdgeEquivariantGNN from exact DynamicContactSAAMG teacher trajectories.

Collects exact teacher directions (``p_teacher``) along real 72-frame US-1 & US-2 trajectories,
trains the lightweight O(3)-equivariant Contact-Edge Multigrid GNN with Hessian-norm + cosine
direction + descent-guard loss, saves the checkpoint, and evaluates full 72-frame RTX 4090
rollout speed & physics quality (0-penetration, ortho error, joint drift) vs Stage 1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from nedo.bench_hoi.eval_hoi import (
    DynamicContactLearnedNeDOSolver,
    _extract_problem_contact_pack,
)
from nedo.bench_hoi.scenes_stories import build_user_story_scene
from nedo.bench_v2.solvers import _init_candidate
from nedo.checkpoint import load_optimizer
from nedo.nn.hybrid_abd_gnn import (
    ContactEdgeEquivariantGNN,
    ExactABDCore,
    HybridABDCoreContactSolver,
)

DEFAULT_TEACHER_CKPT = "/data/shared/runs/unified/t2_soup_hoi_us1_us2_v7/weights_ema_000400.pt"


@torch.no_grad()
def collect_teacher_dataset(
    teacher_net: Any,
    device: torch.device,
    *,
    num_frames: int = 72,
    k_us1: int = 8,
    k_us2: int = 12,
    n_soft_sweeps: int = 2,
) -> list[dict[str, Any]]:
    """Roll out exact Stage-1 teacher on US-1 & US-2 and record (state, p_teacher) pairs."""
    core = ExactABDCore(n_soft_sweeps=n_soft_sweeps)
    samples: list[dict[str, Any]] = []

    for tag, scene_name, K in [
        ("us1", "story_dex_hand_inhand_reorient", k_us1),
        ("us2", "story_soft_fingers_cloth_fold", k_us2),
    ]:
        t0 = time.perf_counter()
        prob = build_user_story_scene(scene_name, device=device)
        teacher = DynamicContactLearnedNeDOSolver(teacher_net, device, n_cg=12)
        prob.reset_servos(prob.initial_positions)
        teacher.reset_scene(prob)
        assert teacher.runner is not None and teacher.graph is not None

        x = prob.initial_positions.clone().to(device=device, dtype=torch.float32)
        v = torch.zeros_like(x)
        pinned = prob.pinned.to(device=device, dtype=torch.bool)
        pin_col = pinned[:, None]

        # Retrieve topo once
        ctx0 = prob.prepare_step(x, prob.initial_body(), prob.control_at(0))
        _, _, h_rest = prob.eval_f32(x, x, x, ctx0, need_energy=False, need_grad=False, need_hess=True)
        assert h_rest is not None
        st = teacher.runner._cache.get_or_build(
            teacher.graph, x, h_rest, prob.inertia_diag, max_coarse=16, is_cold_start=False
        )
        topo = st.topo
        u_e_cpu = topo.u_e.cpu()
        v_e_cpu = topo.v_e.cpu()
        f2c_cpu = topo.f2c_top.cpu()
        in_clq_cpu = topo.in_clique.cpu()
        pin_cpu = pinned.cpu()
        inert_cpu = prob.inertia_diag.cpu()
        c_cnt = int(topo.C_top)

        b_curr = prob.initial_body()
        for f in range(num_frames):
            ctrl = prob.control_at(f)
            ctx = prob.prepare_step(x, b_curr, ctrl)
            inertial = x + prob.dt * v
            b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else b_curr
            teacher._reset_frame_secants()
            cand, b_pos = _init_candidate(prob, x, inertial, b_curr, ctrl, ctx, None)
            s_prev = torch.zeros_like(cand)

            for _it in range(K):
                e_b, grad, h6 = prob.eval_f32(cand, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
                assert grad is not None and h6 is not None
                cpack = _extract_problem_contact_pack(prob, cand, x, ctx)
                upd, next_hist = teacher.runner(
                    gradient=grad[None],
                    history=teacher.history,
                    pinned=pinned,
                    graph=teacher.graph,
                    hessian6=h6,
                    inertia_diag=prob.inertia_diag,
                    positions=cand,
                    contact_pack=cpack,
                )
                p_teacher = upd[0].masked_fill(pin_col, 0.0)

                # Compute exact ABD core + soft pre-relaxation features at this exact state
                dx_base, p_jac, h_tr, c_tr = core.solve(
                    grad, h6, prob.inertia_diag, pinned, topo, cand, cpack
                )

                # Store compact CPU sample (keep up to 2048 active stencils to keep training fast)
                st_n = st_w = st_k = None
                if cpack is not None and cpack.stencil_nodes is not None and cpack.stencil_weights is not None and cpack.stencil_k33 is not None:
                    sn, sw, sk = cpack.stencil_nodes, cpack.stencil_weights, cpack.stencil_k33
                    if cpack.stencil_valid is not None:
                        vm = cpack.stencil_valid
                        sn, sw, sk = sn[vm], sw[vm], sk[vm]
                    if sn.shape[0] > 0:
                        if sn.shape[0] > 2048:
                            k_tr_s = (sk[:, 0, 0] + sk[:, 1, 1] + sk[:, 2, 2]).abs()
                            top_idx = torch.topk(k_tr_s, 2048).indices
                            sn, sw, sk = sn[top_idx], sw[top_idx], sk[top_idx]
                        st_n = sn.cpu()
                        st_w = sw.float().cpu()
                        st_k = sk.float().cpu()

                samples.append({
                    "scene": tag,
                    "dx_base": dx_base.cpu(),
                    "p_jacobi": p_jac.cpu(),
                    "gradient": grad.cpu(),
                    "s_prev": s_prev.cpu(),
                    "h_tr": h_tr.cpu(),
                    "inertia_diag": inert_cpu,
                    "contact_tr": c_tr.cpu(),
                    "pinned": pin_cpu,
                    "in_clique": in_clq_cpu,
                    "positions": cand.cpu(),
                    "u_e": u_e_cpu,
                    "v_e": v_e_cpu,
                    "f2c": f2c_cpu,
                    "c_cnt": c_cnt,
                    "st_nodes": st_n,
                    "st_weights": st_w,
                    "st_k33": st_k,
                    "p_teacher": p_teacher.cpu(),
                })

                # Advance teacher state cleanly (DAT + Armijo)
                x_prop = cand + p_teacher
                if ctrl.pin_targets is not None and bool(pinned.any()):
                    x_prop = torch.where(pin_col, cand, x_prop)
                proj = prob.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
                x_new = proj.positions
                b_pos = proj.body_positions
                p_safe = (x_new - cand).masked_fill(pin_col, 0.0)
                e_a_t, _, _ = prob.eval_f32(x_new, inertial, x, ctx, need_energy=True, need_grad=False, need_hess=False)
                eb = float(e_b.item()) if e_b is not None else 0.0
                ea = float(e_a_t.item()) if e_a_t is not None else eb
                sl = float((grad.double() * p_safe.double()).sum().item())
                if sl < 0.0 and ea > eb + 1e-4 * sl + 1e-10 * max(abs(eb), 1.0):
                    alpha = 0.5
                    for _ in range(6):
                        x_try = cand + alpha * p_safe
                        if ctrl.pin_targets is not None and bool(pinned.any()):
                            x_try = torch.where(pin_col, cand, x_try)
                        et_t, _, _ = prob.eval_f32(x_try, inertial, x, ctx, need_energy=True, need_grad=False, need_hess=False)
                        et = float(et_t.item()) if et_t is not None else float("inf")
                        if et <= eb + 1e-4 * alpha * sl + 1e-10 * max(abs(eb), 1.0):
                            x_new = x_try
                            break
                        alpha *= 0.5
                s_prev = (x_new - cand).masked_fill(pin_col, 0.0)
                from nedo.state import History

                teacher.history = History(
                    next_hist.last_gradient,
                    s_prev[None],
                    next_hist.log_scale,
                    next_hist.latent,
                    positions=teacher._rest_positions,
                    evec_init=next_hist.evec_init,
                    evec_prev=next_hist.evec_prev,
                    evec_valid=next_hist.evec_valid,
                    ext_force_seen=next_hist.ext_force_seen,
                    krylov_s=next_hist.krylov_s,
                    krylov_y=next_hist.krylov_y,
                    krylov_valid=next_hist.krylov_valid,
                    krylov_ptr=next_hist.krylov_ptr,
                )
                cand = x_new
            v = (cand - x) / prob.dt
            x = cand
            b_curr = b_pos
        print(f"[collect] {tag}: {num_frames}f x K={K} collected in {time.perf_counter()-t0:.1f}s (total={len(samples)})", flush=True)
    return samples


def train_student(
    samples: list[dict[str, Any]],
    device: torch.device,
    *,
    hidden_dim: int = 48,
    n_layers: int = 2,
    epochs: int = 25,
    lr: float = 2e-3,
    batch_accum: int = 8,
) -> ContactEdgeEquivariantGNN:
    model = ContactEdgeEquivariantGNN(hidden_dim=hidden_dim, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    n_samp = len(samples)
    # Pre-stage all compact samples directly on GPU VRAM (~170 MB) for 3x faster distillation!
    gpu_samples: list[dict[str, Any]] = []
    for s in samples:
        gs: dict[str, Any] = {}
        for k, v in s.items():
            gs[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        gpu_samples.append(gs)

    t_start = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samp).tolist()
        tot_loss = 0.0
        tot_rel = 0.0
        tot_cos = 0.0
        n_used = 0
        opt.zero_grad(set_to_none=True)

        for idx_i, s_idx in enumerate(perm):
            s = gpu_samples[s_idx]
            dx_b = s["dx_base"]
            p_j = s["p_jacobi"]
            g = s["gradient"]
            sp = s["s_prev"]
            htr = s["h_tr"]
            inert = s["inertia_diag"]
            ctr = s["contact_tr"]
            pinned = s["pinned"]
            in_clq = s["in_clique"]
            pos = s["positions"]
            u_e = s["u_e"]
            v_e = s["v_e"]
            f2c = s["f2c"]
            st_n = s["st_nodes"]
            st_w = s["st_weights"]
            st_k = s["st_k33"]
            p_t = s["p_teacher"]

            pred = model(
                dx_base=dx_b,
                p_jacobi=p_j,
                gradient=g,
                s_prev=sp,
                h_tr=htr,
                inertia_diag=inert,
                contact_tr=ctr,
                pinned=pinned,
                in_clique=in_clq,
                live_positions=pos,
                u_e=u_e,
                v_e=v_e,
                f2c=f2c,
                c_cnt=s["c_cnt"],
                st_nodes=st_n,
                st_weights=st_w,
                st_k33=st_k,
            )

            free_f = (~pinned).float()[:, None]
            diff = (pred - p_t) * free_f
            # Scale-invariant relative L2 + log-Hessian-weighted L2 + cosine + descent penalty
            w_h = torch.log1p(htr.clamp_min(0.0)).clamp(1.0, 40.0)[:, None]
            pt_sq = (p_t * free_f).square().sum()
            if float(pt_sq.item()) < 1e-18:
                continue
            rel_l2 = (diff.square().sum()) / pt_sq.clamp_min(1e-12)
            rel_hw = (w_h * diff.square()).sum() / (w_h * (p_t * free_f).square()).sum().clamp_min(1e-12)
            # Soft-domain focus loss (ABD is already exact from ExactABDCore!)
            soft_f = ((~pinned) & (~in_clq)).float()[:, None]
            pt_soft_sq = (p_t * soft_f).square().sum()
            rel_soft = (
                (diff * soft_f).square().sum() / pt_soft_sq.clamp_min(1e-12)
                if float(pt_soft_sq.item()) > 1e-18
                else rel_l2 * 0.0
            )
            # Smooth safe-norm cosine & descent alignment (zero NaN at pred == 0!)
            ug = (pred * g * free_f).sum()
            gn = torch.sqrt((g * free_f).square().sum() + 1e-18)
            pn = torch.sqrt((pred * free_f).square().sum() + 1e-18)
            tn = torch.sqrt(pt_sq + 1e-18)
            desc_pen = F.relu(ug / (gn * pn))
            cos_sim = ((pred * p_t * free_f).sum()) / (pn * tn)

            loss = 0.4 * rel_l2 + 0.3 * rel_hw + 0.5 * rel_soft + 0.2 * (1.0 - cos_sim) + 0.2 * desc_pen
            if not bool(torch.isfinite(loss).item()):
                continue
            (loss / batch_accum).backward()

            if (idx_i + 1) % batch_accum == 0 or (idx_i + 1) == n_samp:
                grad_ok = True
                for p in model.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        grad_ok = False
                        break
                if grad_ok:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)

            tot_loss += float(loss.item())
            tot_rel += float(torch.sqrt(rel_l2.clamp_min(0.0)).item())
            tot_cos += float(cos_sim.item())
            n_used += 1

        sched.step()
        denom = max(1, n_used)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(
                f"[train] ep={ep+1:2d}/{epochs} loss={tot_loss/denom:.4f} "
                f"rel_err={tot_rel/denom:.4f} cos={tot_cos/denom:.4f} "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--out-ckpt", default="/tmp/nedo_audit_out/hybrid_abd_gnn_stage2.pt")
    ap.add_argument("--out-json", default="/tmp/nedo_audit_out/stage2_rtx4090.json")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden-dim", type=int, default=48)
    ap.add_argument("--n-layers", type=int, default=2)
    args = ap.parse_args()

    dev = torch.device("cuda")
    teacher_net = load_optimizer(args.teacher_ckpt, device=dev)
    samples = collect_teacher_dataset(teacher_net, dev, num_frames=args.frames)
    model = train_student(
        samples, dev, hidden_dim=args.hidden_dim, n_layers=args.n_layers, epochs=args.epochs
    )
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {"hidden_dim": args.hidden_dim, "n_layers": args.n_layers},
            "state_dict": model.state_dict(),
        },
        out_p,
    )
    print(f"[save] saved distilled checkpoint -> {out_p}")

    # Full 72-frame RTX 4090 rollout benchmark!
    import audit_100x_trace as aud

    results: dict[str, Any] = {}
    for tag, scene_name in [
        ("us1", "story_dex_hand_inhand_reorient"),
        ("us2", "story_soft_fingers_cloth_fold"),
    ]:
        results[tag] = {}
        for K in (8, 15):
            prob = build_user_story_scene(scene_name, device=dev)
            solver = HybridABDCoreContactSolver(model=model, device=dev, n_soft_sweeps=2)
            out = aud.run_uninstrumented_rollout(prob, solver, K=K, num_frames=args.frames, warmup_frames=2)
            s = out["summary"]
            results[tag][f"K{K}"] = s
            print(
                f"\n=== Stage 2 Hybrid {tag.upper()} K={K} RTX 4090 ({args.frames}f) ===\n"
                f"  Wall: mean={s['wall_ms_stats']['mean']:.2f}ms  p50={s['wall_ms_stats']['p50']:.2f}ms  "
                f"p95={s['wall_ms_stats']['p95']:.2f}ms\n"
                f"  Quality: pen={s['penetrations_total']} tun={s['tunneling_total']} "
                f"ortho={s['ortho_err_rms_max']:.3e} jdrift={s['joint_drift_max_mm']:.3f}mm "
                f"exploded={s['exploded']} graphs={len(solver._step_graphs)}",
                flush=True,
            )

    # Also run a clean 10-frame Stage 2 component timing breakdown on US-1 & US-2 (K=8)
    for tag, scene_name in [
        ("us1", "story_dex_hand_inhand_reorient"),
        ("us2", "story_soft_fingers_cloth_fold"),
    ]:
        prob = build_user_story_scene(scene_name, device=dev)
        solver = HybridABDCoreContactSolver(model=model, device=dev, n_soft_sweeps=2)
        solver.reset_scene(prob)
        t_eval = t_pred = t_dat = 0.0
        n_eval = n_pred = n_dat = 0
        orig_eval = prob.eval_f32
        orig_dat = prob.project_dat
        orig_pred = solver._predict_graphed

        def _w_eval(*a: Any, _fn: Any = orig_eval, **kw: Any) -> Any:
            nonlocal t_eval, n_eval
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            r = _fn(*a, **kw)
            torch.cuda.synchronize(dev)
            t_eval += (time.perf_counter() - t0) * 1000.0
            n_eval += 1
            return r

        def _w_dat(*a: Any, _fn: Any = orig_dat, **kw: Any) -> Any:
            nonlocal t_dat, n_dat
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            r = _fn(*a, **kw)
            torch.cuda.synchronize(dev)
            t_dat += (time.perf_counter() - t0) * 1000.0
            n_dat += 1
            return r

        def _w_pred(*a: Any, _fn: Any = orig_pred, **kw: Any) -> Any:
            nonlocal t_pred, n_pred
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            r = _fn(*a, **kw)
            torch.cuda.synchronize(dev)
            t_pred += (time.perf_counter() - t0) * 1000.0
            n_pred += 1
            return r

        prob.eval_f32 = _w_eval  # type: ignore[method-assign]
        prob.project_dat = _w_dat  # type: ignore[method-assign]
        solver._predict_graphed = _w_pred  # type: ignore[method-assign]
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b = prob.initial_body()
        # 2 warmup frames + 15 measured frames (frames 20..34 mid-contact)
        for f in range(35):
            ctrl = prob.control_at(f)
            ctx = prob.prepare_step(x, b, ctrl)
            if f == 20:
                t_eval = t_pred = t_dat = 0.0
                n_eval = n_pred = n_dat = 0
            out = solver.solve_step(prob, x, v, b, ctrl, ctx, K=8)
            v = (out.positions - x) / prob.dt
            x = out.positions
            b = out.body_positions
        nf = 15
        bd = {
            "eval_f32_ms": t_eval / nf,
            "eval_calls_per_frame": n_eval / nf,
            "predict_ms": t_pred / nf,
            "dat_ms": t_dat / nf,
            "sum_ms": (t_eval + t_pred + t_dat) / nf,
        }
        results[tag]["breakdown_K8_f20_34"] = bd
        print(
            f"[breakdown] {tag.upper()} K=8 (f20..34): eval_f32={bd['eval_f32_ms']:.2f}ms ({bd['eval_calls_per_frame']:.1f} calls/f) "
            f"| predict={bd['predict_ms']:.2f}ms | dat={bd['dat_ms']:.2f}ms | sum={bd['sum_ms']:.2f}ms",
            flush=True,
        )

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] wrote {args.out_json}")


if __name__ == "__main__":
    main()
