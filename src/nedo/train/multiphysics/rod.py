"""1D Discrete Rod specialist trainer."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from nedo.checkpoint import (
    build_optimizer_from_config,
    save_checkpoint,
)
from nedo.checkpoint import (
    load_optimizer as load_foundation_network,
)
from nedo.config import NetworkConfig
from nedo.eval.rod_benchmarks import _rod_graph, build_rod_crucibles, evaluate_rod_crucibles
from nedo.nn import extract_packed_features, forward_packed_step
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.physics.rod import RodCurriculumSampler, RodSystem
from nedo.state import History
from nedo.train.batch import _TotalEnergyNormalized
from nedo.train.unroll import _unroll_weights


def train_rod_specialist(args):
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    net_cfg = NetworkConfig(
        width=args.width,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
        hessian_features=args.hessian_features,
        step_anchor="none",
        coarsen_mode=args.coarsen_mode,
        target_coarsen_ratio=8.0,
        amg_ratio_threshold=10.0,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        coarse_skip=args.coarse_skip,
    )
    net = build_optimizer_from_config(net_cfg, device, train=True)

    matrix, other = [], []
    out_heads = [
        net.direction_head[-1],
        net.scale_head[-1],
        getattr(net, "latent_head", None),
        getattr(net, "coarse_update_head", None),
    ]
    out_ids = {id(p) for h in out_heads if h is not None for p in h.parameters()}
    for p in net.parameters():
        (matrix if p.ndim == 2 and id(p) not in out_ids else other).append(p)
    opt_adam = torch.optim.AdamW(other, lr=args.lr, weight_decay=1e-6, fused=True)
    opt_muon = torch.optim.Muon(matrix, lr=args.lr, weight_decay=1e-6, adjust_lr_fn="match_rms_adamw") if matrix else None

    sampler = RodCurriculumSampler(seed=args.seed)
    regimes = ["catenary_chain", "hanging_cable", "net", "braid"]
    pool = []

    def make_ep(reg):
        s = sampler.sample(device, regime=reg)
        sys = RodSystem(
            rest=s.rest, edges=s.edges, hinges=s.hinges,
            stretch_stiffness=s.stretch_stiffness, bend_stiffness=s.bend_stiffness,
            mass=s.vertex_mass, pinned=s.pinned, dt=s.dt, gravity=s.gravity,
            has_ground=s.has_ground, ground_y=s.ground_y,
        )
        _, _, h6_r = sys.eval_all(s.rest, s.rest, s.rest, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h6_r[:, 0] + h6_r[:, 1] + h6_r[:, 2]) / 3.0
        graph = _rod_graph(s.edges, len(s.rest), net, v_stiff=v_stiff)
        pos = s.initial_positions.clone()
        vel = s.initial_velocity.clone()
        inert = pos + s.dt * vel
        if s.pin_targets is not None and bool(s.pinned.any()):
            inert[s.pinned] = s.pin_targets
        return {
            "s": s, "sys": sys, "graph": graph, "inert_diag": s.vertex_mass / (s.dt * s.dt),
            "pos": pos, "vel": vel, "cand": inert.clone(), "inert": inert,
            "hist": net.initial_history(pos[None]), "frame": 0, "iter": 0,
            "budget": int(np.random.choice([12, 20, 32])), "horizon": int(np.random.choice([4, 8, 16])),
            "regime": reg,
        }

    for i in range(args.pool_size):
        pool.append(make_ep(regimes[i % len(regimes)]))

    use_hess = args.hessian_features != "none"
    gen = torch.Generator().manual_seed(args.seed + 100)
    t0 = time.monotonic()
    resets = 0
    crucibles = build_rod_crucibles(device)

    for step in range(1, args.steps + 1):
        frac = min(step / max(args.steps, 1), 1.0)
        lr = 1e-6 + 0.5 * (1.0 + math.cos(math.pi * frac)) * (args.lr - 1e-6)
        for g in opt_adam.param_groups:
            g["lr"] = lr
        if opt_muon is not None:
            for g in opt_muon.param_groups:
                g["lr"] = lr

        sel = torch.randperm(args.pool_size, generator=gen)[:args.batch_size].tolist()
        grp = [pool[i] for i in sel]
        v_sizes = [len(e["s"].rest) for e in grp]
        v_lens = torch.tensor(v_sizes, dtype=torch.int64, device=device)
        node_ids = torch.repeat_interleave(torch.arange(len(grp), device=device, dtype=torch.int64), v_lens)

        cand = torch.cat([e["cand"] for e in grp]).detach()
        pinned = torch.cat([e["s"].pinned for e in grp])
        pin_mask = pinned[:, None]
        inert_diag = torch.cat([e["inert_diag"] for e in grp])
        graph = join_graphs([e["graph"] for e in grp])
        last_g = torch.cat([e["hist"].last_gradient[0] for e in grp]).detach()
        last_u = torch.cat([e["hist"].last_update[0] for e in grp]).detach()
        ls = torch.cat([e["hist"].log_scale for e in grp]).detach()
        lat = torch.cat([e["hist"].latent[0] for e in grp]).detach()

        def eval_grp(x_cat, need_e, need_h, _grp=grp, _v_sizes=v_sizes):
            es, gs, hs = [], [], []
            for e, x_i in zip(_grp, x_cat.split(_v_sizes)):
                ev, gv, hv = e["sys"].eval_all(x_i, e["inert"], e["pos"], need_energy=need_e, need_grad=True, need_hess=need_h)
                if need_e:
                    es.append(ev)
                gs.append(gv)
                if need_h:
                    hs.append(hv)
            return (torch.stack(es) if need_e else None), torch.cat(gs), (torch.cat(hs) if need_h else None)

        _, grad, h6 = eval_grp(cand, False, use_hess)
        k_steps = min(args.unroll_steps, min(max(1, e["budget"] - e["iter"]) for e in grp))
        weights = _unroll_weights(k_steps, "linear")

        for p in net.parameters():
            p.grad = None
        total_loss = None
        ep_ok = torch.ones(len(grp), dtype=torch.bool, device=device)

        for k in range(k_steps):
            hist = History(last_g, last_u, ls, lat)
            feats, raw_g, p_newt, p_sc = extract_packed_features(
                net,
                gradient=grad, history=hist, pinned=pinned, lengths=v_lens, node_ids=node_ids,
                graph=graph, local_features=True,
                hessian6=h6 if use_hess else None, inertia_diag=inert_diag if use_hess else None,
                hessian_features=args.hessian_features, return_newton=True,
            )
            upd, next_ls, next_lat = forward_packed_step(
                net, feats, graph, ls, v_lens, node_ids,
                previous_latent=lat, pinned=pinned, grad_scale=cand.new_tensor(weights[k]),
                p_newton=p_newt, p_scale=p_sc,
            )
            upd_free = upd.masked_fill(pin_mask, 0.0)
            proposal = cand + upd_free
            after, prop_grad, prop_h6 = eval_grp(proposal.detach(), True, use_hess and (k + 1 < k_steps))
            step_e = _TotalEnergyNormalized.apply(
                proposal, after, prop_grad, node_ids, v_lens, tuple(v_sizes), "l2", 1.0, None, None,
            )
            ep_ok = ep_ok & torch.isfinite(after) & torch.segment_reduce(torch.isfinite(proposal).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            w_loss = step_e.sum() * weights[k] if k_steps > 1 else step_e.sum()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)
            if k + 1 < k_steps:
                cand = proposal.detach()
                last_g = raw_g.detach()
                last_u = upd_free.detach()
                ls = next_ls
                lat = next_lat
                grad = prop_grad
                h6 = prop_h6

        all_ok = bool(ep_ok.all())
        if all_ok and total_loss is not None:
            total_loss.backward()
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if bool(torch.stack(torch._foreach_norm(grads, float("inf"))).isfinite().all()):
                torch._foreach_div_(grads, len(grp))
                opt_adam.step()
                if opt_muon is not None:
                    opt_muon.step()
                for row, slot in enumerate(sel):
                    e = pool[slot]
                    e["cand"] = proposal.detach().split(v_sizes)[row]
                    e["hist"] = History(raw_g.detach().split(v_sizes)[row][None], upd_free.detach().split(v_sizes)[row][None], next_ls.detach()[row:row + 1], next_lat.detach().split(v_sizes)[row][None])
                    e["iter"] += k_steps
                    if e["iter"] >= e["budget"]:
                        max_d = float((e["cand"] - e["s"].rest).abs().max())
                        if max_d > 5.0 or e["frame"] + 1 >= e["horizon"]:
                            pool[slot] = make_ep(e["regime"])
                            resets += 1
                        else:
                            e["vel"] = (e["cand"] - e["pos"]) / e["s"].dt
                            e["pos"] = e["cand"].clone()
                            e["frame"] += 1
                            e["iter"] = 0
                            e["inert"] = e["pos"] + e["s"].dt * e["vel"]
                            if e["s"].pin_targets is not None and bool(e["s"].pinned.any()):
                                e["inert"][e["s"].pinned] = e["s"].pin_targets
                            e["cand"] = e["inert"].clone()
            else:
                all_ok = False
        if not all_ok:
            for slot in sel:
                pool[slot] = make_ep(pool[slot]["regime"])
                resets += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            rec = {"step": step, "loss": float(after.mean()) if all_ok else None, "lr": lr, "resets": resets, "seconds": time.monotonic() - t0}
            print(json.dumps(rec), flush=True)
            with (out_dir / "train.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.save_every == 0 or step == args.steps:
            payload = {"step": step, "network": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "config": {"network": asdict(net_cfg)}}
            save_checkpoint(out_dir / f"weights_{step:06d}.pt", payload)
            net.eval()
            evaluate_rod_crucibles(f"{args.name}_{step // 1000}k", net, crucibles, device, out_dir / "eval")
            net.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--name", type=str, default="rod")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--pool-size", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--coarse-depth", type=int, default=2)
    parser.add_argument("--hessian-features", type=str, default="none")
    parser.add_argument("--coarsen-mode", type=str, default="fixed")
    parser.add_argument("--offset-min", type=float, default=-5.0)
    parser.add_argument("--offset-max", type=float, default=1.0)
    parser.add_argument("--coarse-skip", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=5000)
    args = parser.parse_args()

    if args.mode == "eval":
        device = torch.device("cuda:0")
        net = load_foundation_network(args.ckpt, device)
        evaluate_rod_crucibles(args.name, net, build_rod_crucibles(device), device, Path(args.out))
    else:
        train_rod_specialist(args)


if __name__ == "__main__":
    main()
