"""CLI trainer for articulated Affine Body Dynamics (ABD) & rigid-soft coupling specialist."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.checkpoint import save_checkpoint
from nedo.config import NetworkConfig
from nedo.nn import MeshGraph, MultigridMeshGraph
from nedo.nn import extract_packed_features as packed_features_for
from nedo.nn import forward_packed_step as forward_packed
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.state import History
from nedo.train.batch import _TotalEnergy, _TotalEnergyNormalized
from nedo.train.unroll import _unroll_weights

from ..optim import build_optimizers as _build_optimizers
from ..optim import cosine_lr as _lr_at
from .batch import ABDEpisodePool, PackedBatch
from .curriculum import DT_CHOICES, ABDCurriculumSampler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--coarse-depth", type=int, default=2)
    parser.add_argument("--coarse-levels", type=int, default=2)
    parser.add_argument("--hessian-features", type=str, default="none", choices=["none", "scalar", "diag3x3"])
    parser.add_argument("--step-anchor", type=str, default="none", choices=["none", "newton_scale", "newton_hybrid"])
    parser.add_argument("--coarsen-mode", type=str, default="fixed", choices=["fixed", "adaptive_ratio", "stiffness_amg"])
    parser.add_argument("--target-coarsen-ratio", type=float, default=10.0)
    parser.add_argument("--amg-ratio-threshold", type=float, default=10.0)
    parser.add_argument("--offset-min", type=float, default=-5.0)
    parser.add_argument("--offset-max", type=float, default=1.0)
    parser.add_argument("--coarse-skip", action="store_true")
    parser.add_argument("--grad-norm-mode", type=str, default="l2", choices=["l2", "asinh"])
    parser.add_argument("--grad-asinh-scale", type=float, default=1.0)
    parser.add_argument("--kappa-min", type=float, default=1.0e5)
    parser.add_argument("--kappa-max", type=float, default=1.0e7)
    parser.add_argument("--k-joint-min", type=float, default=1.0e5)
    parser.add_argument("--k-joint-max", type=float, default=1.0e7)
    parser.add_argument("--max-bodies", type=int, default=6)
    parser.add_argument("--mass-ratio-max", type=float, default=1000.0)
    parser.add_argument("--stiff-ratio-max", type=float, default=1000.0)
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_scale = 0.25 if args.step_anchor != "none" else 1e-4
    max_ls = 4.0 if args.step_anchor != "none" else 0.0

    net_cfg = NetworkConfig(
        width=args.width,
        depth=1,
        initial_scale=init_scale,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=args.coarse_levels,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=max_ls,
        hessian_features=args.hessian_features,
        step_anchor=args.step_anchor,
        coarsen_mode=args.coarsen_mode,
        target_coarsen_ratio=args.target_coarsen_ratio,
        amg_ratio_threshold=args.amg_ratio_threshold,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        coarse_skip=args.coarse_skip,
    )
    network = build_from_config(net_cfg, device, train=True)
    if args.init_weights is not None:
        ck = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        network.load_state_dict(ck["network"], strict=False)

    opt_adam, opt_muon = _build_optimizers(network, args.lr, device=device)
    sampler = ABDCurriculumSampler(
        seed=args.seed,
        device=device,
        dt_choices=DT_CHOICES,
        bodies_range=(2, args.max_bodies),
        kappa_range=(args.kappa_min, args.kappa_max),
        k_joint_range=(args.k_joint_min, args.k_joint_max),
        mass_ratio_range=(1.0, args.mass_ratio_max),
        stiffness_ratio_range=(1.0, args.stiff_ratio_max),
    )
    pool = ABDEpisodePool(sampler, network, device, pool_size=args.pool_size)

    use_hess = args.hessian_features != "none"
    need_hess_step = use_hess

    def _step_impl(
        gradient, last_gradient, last_update, log_scale, latent,
        pinned, lengths, node_ids,
        neighbors, row_ptr, c_neighbors, c_row_ptr, f2c, r_members, r_row_ptr,
        hess6, inert_diag, grad_scale,
    ):
        coarse = MeshGraph(c_neighbors, c_row_ptr)
        graph = MultigridMeshGraph(neighbors, row_ptr, coarse, f2c, r_members, r_row_ptr)
        hist = History(last_gradient, last_update, log_scale, latent)
        feats, raw_g, p_newt, p_sc = packed_features_for(
            network,
            gradient=gradient,
            history=hist,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            local_features=True,
            hessian6=hess6 if use_hess else None,
            inertia_diag=inert_diag if use_hess else None,
            hessian_features=args.hessian_features,
            return_newton=True,
        )
        upd, next_ls, next_lat = forward_packed(
            network, feats, graph, log_scale, lengths, node_ids,
            previous_latent=latent, pinned=pinned, grad_scale=grad_scale,
            p_newton=p_newt, p_scale=p_sc,
        )
        return upd, next_ls, next_lat, raw_g

    compiled_step = _step_impl if args.no_compile else torch.compile(_step_impl, mode="default", dynamic=True)

    n_params = sum(p.numel() for p in network.parameters())
    start_meta = {
        "event": "start",
        "params": n_params,
        "network": asdict(net_cfg),
        "args": vars(args),
    }
    print(json.dumps(start_meta), flush=True)
    with (out_dir / "config.json").open("w") as f:
        json.dump(start_meta, f, indent=2)

    t0 = time.monotonic()
    gen = torch.Generator().manual_seed(args.seed + 1000)

    acc_rho: list[float] = []
    acc_mono_hits = 0
    acc_mono_tot = 0
    acc_zz: list[float] = []
    acc_ortho: list[float] = []
    acc_drift: list[float] = []
    acc_regime_rho: dict[str, list[float]] = {}

    for step in range(1, args.steps + 1):
        lr = _lr_at(step, args.steps, args.lr, args.lr_min)
        for g in opt_adam.param_groups:
            g["lr"] = lr
        if opt_muon is not None:
            for g in opt_muon.param_groups:
                g["lr"] = lr

        selected = torch.randperm(args.pool_size, generator=gen)[: args.batch_size].tolist()
        group = [pool.episodes[i] for i in selected]

        batch = PackedBatch([e.problem for e in group], dtype=torch.float32, device=device)
        v_sizes = batch.node_counts
        v_lens = batch.v_lens
        node_ids = batch.node_ids
        pinned = batch.pinned
        pin_mask = batch.pin_mask

        cand = torch.cat([e.candidate for e in group]).detach()
        inert = torch.cat([e.inertial for e in group]).detach()
        cur = torch.cat([e.positions for e in group]).detach()
        inert_diag = torch.cat([e.inertia_diag for e in group])

        graph = join_graphs([e.graph for e in group])
        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        latent = torch.cat([e.history.latent[0] for e in group]).detach()

        log_step = (step == 1 or step % args.log_every == 0 or step == args.steps)

        e_prev, grad, hess6 = batch.eval(
            cand, inert, cur, need_energy=log_step, need_grad=True, need_hess=(need_hess_step or log_step),
        )
        grad0 = grad.masked_fill(pin_mask, 0.0) if log_step else None

        k_steps = min(args.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")
        weight_tensors = [cand.new_tensor(w) for w in weights]

        for p in network.parameters():
            p.grad = None

        episode_ok = torch.ones(len(group), dtype=torch.bool, device=device)
        total_loss = None
        prev_u_probe = None
        dummy_h = cand.new_empty((0, 6))
        dummy_i = cand.new_empty((0,))

        for k in range(k_steps):
            upd, next_ls, next_lat, raw_g = compiled_step(
                grad, last_grad, last_upd, log_scale, latent,
                pinned, v_lens, node_ids,
                graph.neighbors, graph.row_ptr,
                graph.coarse.neighbors, graph.coarse.row_ptr,
                graph.fine_to_coarse, graph.restrict_members, graph.restrict_row_ptr,
                hess6 if use_hess else dummy_h,
                inert_diag if use_hess else dummy_i,
                weight_tensors[k],
            )
            upd_free = upd.masked_fill(pin_mask, 0.0)
            proposal = cand + upd_free
            after, prop_grad, prop_hess = batch.eval(
                proposal.detach(), inert, cur, need_energy=True, need_grad=True,
                need_hess=(need_hess_step and (k + 1 < k_steps)),
            )

            if args.grad_norm_mode != "l2" or k_steps > 1:
                step_e = _TotalEnergyNormalized.apply(
                    proposal, after, prop_grad, node_ids, v_lens, tuple(v_sizes),
                    args.grad_norm_mode, args.grad_asinh_scale, None, None,
                )
            else:
                step_e = _TotalEnergy.apply(proposal, after, prop_grad, node_ids)

            p_fin = torch.segment_reduce(
                torch.isfinite(proposal).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            ls_exp = next_ls.detach().exp()
            ls_ok = (torch.isfinite(ls_exp) & (ls_exp >= torch.finfo(ls_exp.dtype).tiny)).all(dim=(1, 2))
            lat_ok = torch.segment_reduce(
                torch.isfinite(next_lat).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            episode_ok = episode_ok & torch.isfinite(after) & p_fin & ls_ok & lat_ok

            if log_step and e_prev is not None:
                acc_mono_hits += int((after < e_prev).sum())
                acc_mono_tot += len(group)
                e_prev = after.detach()
                if prev_u_probe is not None:
                    u_cur_p = upd_free.detach()
                    un = u_cur_p.norm(dim=-1)
                    pun = prev_u_probe.norm(dim=-1)
                    mz = (~pinned) & (un > 1e-12) & (pun > 1e-12)
                    if bool(mz.any()):
                        cz = ((u_cur_p[mz] * prev_u_probe[mz]).sum(-1) / (un[mz] * pun[mz])).clamp(-1.0, 1.0)
                        acc_zz.append(float(torch.median(cz)))
                prev_u_probe = upd_free.detach()

            w_loss = step_e.sum() * weights[k] if k_steps > 1 else step_e.sum()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            if k + 1 < k_steps:
                cand = proposal.detach()
                last_grad = raw_g.detach()
                last_upd = upd_free.detach()
                log_scale = next_ls
                latent = next_lat
                grad = prop_grad
                hess6 = prop_hess

        ok_flags = episode_ok.cpu().tolist()
        all_ok = all(ok_flags)
        finite_grad = False
        if all_ok and total_loss is not None:
            total_loss.backward()
            grads = [p.grad for p in network.parameters() if p.grad is not None]
            finite_grad = bool(torch.stack(torch._foreach_norm(grads, float("inf"))).isfinite().all()) if grads else True
            if finite_grad:
                torch._foreach_div_(grads, len(group))
                opt_adam.step()
                if opt_muon is not None:
                    opt_muon.step()

        metrics = batch.episode_metrics(proposal.detach()) if all_ok else None

        # Online 5-layer convergence probes on log steps
        if log_step and all_ok and grad0 is not None:
            grad_end = prop_grad.masked_fill(pin_mask, 0.0)
            off = 0
            for row, (ep, sz) in enumerate(zip(group, v_sizes)):
                sl = slice(off, off + sz)
                off += sz
                fr = ~ep.problem.pinned()
                if bool(fr.any()):
                    g0_r = float(grad0[sl][fr].square().mean().sqrt())
                    gk_r = float(grad_end[sl][fr].square().mean().sqrt())
                    if g0_r > 1e-12 and gk_r > 0.0:
                        rho_v = math.log10(g0_r / max(gk_r, 1e-20)) / k_steps
                        acc_rho.append(rho_v)
                        acc_regime_rho.setdefault(ep.problem.regime, []).append(rho_v)
                acc_ortho.append(float(metrics["ortho_err_rms"][row]))
                acc_drift.append(float(metrics["joint_drift_rms_mm"][row]))

        # Update episodes or reset bad ones
        if all_ok and finite_grad:
            pos_slices = proposal.detach().split(v_sizes)
            rg_slices = raw_g.detach().split(v_sizes)
            u_slices = upd_free.detach().split(v_sizes)
            lat_slices = next_lat.detach().split(v_sizes)
            ls_det = next_ls.detach()
            for row, slot in enumerate(selected):
                ep = pool.episodes[slot]
                ep.candidate = pos_slices[row]
                ep.history = History(
                    rg_slices[row][None], u_slices[row][None], ls_det[row:row + 1], lat_slices[row][None])
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    m = {k: float(v[row]) for k, v in metrics.items()}
                    max_disp = float((ep.candidate - ep.problem.initial_state().to(device)).abs().max())
                    bad = (not torch.isfinite(ep.candidate).all()) or (max_disp > 10.0)
                    bad = bad or (m["ortho_err_max"] > 0.5) or (m["det_min"] < 0.2)
                    if ep.problem.tet is not None and m["j_min"] < -0.5:
                        bad = True
                    if bad or (ep.frame + 1 >= ep.horizon):
                        pool.reset(slot, step)
                    else:
                        ep.velocity = (ep.candidate - ep.positions) / ep.problem.dt
                        ep.positions = ep.candidate.clone()
                        ep.frame += 1
                        ep.iteration = 0
                        ep.inertial = ep.positions + ep.problem.dt * ep.velocity
                        pins = ep.problem.pinned()
                        if bool(pins.any()):
                            ep.inertial[pins] = ep.positions[pins]
                        ep.candidate = ep.inertial.clone()
        else:
            for slot, ok in zip(selected, ok_flags):
                if (not ok) or (not finite_grad):
                    pool.reset(slot, step)

        if log_step:
            rec = {
                "step": step,
                "loss": float(after.mean()) if all_ok else None,
                "accepted": len(group) if (all_ok and finite_grad) else 0,
                "lr": lr,
                "resets": pool.resets,
                "rho_K": sum(acc_rho) / len(acc_rho) if acc_rho else None,
                "monotone_rate": acc_mono_hits / max(1, acc_mono_tot) if acc_mono_tot else None,
                "zigzag_cos_p50": sum(acc_zz) / len(acc_zz) if acc_zz else None,
                "ortho_err_rms": sum(acc_ortho) / len(acc_ortho) if acc_ortho else None,
                "joint_drift_rms_mm": sum(acc_drift) / len(acc_drift) if acc_drift else None,
                "rho_by_regime": {k: sum(v) / len(v) for k, v in acc_regime_rho.items() if v},
                "seconds": time.monotonic() - t0,
            }
            line = json.dumps(rec)
            print(line, flush=True)
            with (out_dir / "train.jsonl").open("a") as f:
                f.write(line + "\n")
            acc_rho.clear()
            acc_mono_hits = 0
            acc_mono_tot = 0
            acc_zz.clear()
            acc_ortho.clear()
            acc_drift.clear()
            acc_regime_rho.clear()

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "network": {k: v.detach().cpu() for k, v in network.state_dict().items()},
                "config": {"network": asdict(net_cfg)},
            }
            save_checkpoint(out_dir / f"weights_{step:06d}.pt", payload)
            save_checkpoint(out_dir / "weights_latest.pt", payload)


if __name__ == "__main__":
    main()
