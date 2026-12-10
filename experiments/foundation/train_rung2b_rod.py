"""Rung 2B: 1D Discrete Rod / Cable Micro-Crucible (10^3:1 - 10^5:1 stretch-to-bend) & Specialist Trainer.

Tests 1D topology (degree=2) + extreme stretch/bend ill-conditioning using verified nedo/physics/rod.py.
Outputs clean JSONL + CSV metrics under <out>/.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from nedo.config import NetworkConfig, load_checkpoint, save_checkpoint
from experiments.foundation._compat import (
    MeshGraph,
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    build_from_config,
    forward_packed_any as forward_packed,
    join_multigrid_graphs as join_graphs,
    load_foundation_network,
    packed_features_for,
)
from nedo.physics.rod import (
    ProceduralRodSample,
    RodCurriculumSampler,
    RodSystem,
    rod_metrics,
)
from nedo.state import History
from nedo.train.batch import _TotalEnergy, _TotalEnergyNormalized
from nedo.train.unroll import _unroll_weights


def _rod_graph(edges: torch.Tensor, num_verts: int, network: LearnedOptimizer | None, v_stiff: torch.Tensor | None = None) -> MeshGraph:
    device = edges.device
    loops = torch.arange(num_verts, device=device, dtype=torch.int64).expand(2, -1)
    if edges.numel() > 0:
        e = edges.to(torch.int64)
        adj = torch.cat((e.T, e.T.flip(0), loops), dim=1)
    else:
        adj = loops
    mg = False if network is None else getattr(network, "multigrid", False)
    cl = 2 if network is None else getattr(network, "coarse_levels", 2)
    cm = "fixed" if network is None else getattr(network, "coarsen_mode", "fixed")
    tr = 10.0 if network is None else getattr(network, "target_coarsen_ratio", 10.0)
    at = 10.0 if network is None else getattr(network, "amg_ratio_threshold", 10.0)
    return build_foundation_graph(
        adj, num_verts, multigrid=mg, coarse_levels=cl,
        coarsen_mode=cm, target_coarsen_ratio=tr, vertex_stiffness=v_stiff, amg_ratio_threshold=at,
    )


def _solve_rod_lbfgs_truth(sys: RodSystem, x0: torch.Tensor, inert: torch.Tensor, cur: torch.Tensor, pin_targets: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    """High-precision float64 L-BFGS ground-truth reference solver for 1D rods."""
    pinned = sys.pinned
    free = ~pinned
    x = x0.detach().clone().double()
    if pin_targets is not None and bool(pinned.any()):
        x[pinned] = pin_targets.double()

    sys64 = RodSystem(
        rest=sys.rest.double(),
        edges=sys.edges,
        hinges=sys.hinges,
        stretch_stiffness=sys.stretch_stiffness.double(),
        bend_stiffness=sys.bend_stiffness.double(),
        mass=sys.vertex_mass.double(),
        pinned=pinned,
        dt=sys.dt,
        gravity=sys.gravity,
        has_ground=sys.has_ground,
        ground_y=sys.ground_y,
        ground_radius=sys.ground_radius,
        ground_k=sys.ground_k,
    )
    inert64 = inert.detach().double()
    cur64 = cur.detach().double()

    e0, g0, _ = sys64.eval_all(x, inert64, cur64, need_energy=True, need_grad=True, need_hess=False)
    g0_rms = float(g0.masked_fill(pinned[:, None], 0.0)[free].square().mean().sqrt()) if bool(free.any()) else 0.0

    # Pure PyTorch float64 L-BFGS on free DOFs using analytical gradients via custom autograd
    free_idx = free.nonzero().flatten()
    x_free = x[free_idx].clone().requires_grad_(True)

    class _RodFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, xf):
            xf_full = x.clone()
            xf_full[free_idx] = xf.detach()
            e, g, _ = sys64.eval_all(xf_full, inert64, cur64, need_energy=True, need_grad=True, need_hess=False)
            ctx.save_for_backward(g[free_idx])
            return e

        @staticmethod
        def backward(ctx, go):
            (gf,) = ctx.saved_tensors
            return go * gf

    opt = torch.optim.LBFGS([x_free], lr=1.0, max_iter=300, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _RodFn.apply(x_free)
        loss.backward()
        return loss

    opt.step(closure)
    x_star = x.clone()
    x_star[free_idx] = x_free.detach()
    e_star, g_star, _ = sys64.eval_all(x_star, inert64, cur64, need_energy=True, need_grad=True, need_hess=False)
    g_star_rms = float(g_star.masked_fill(pinned[:, None], 0.0)[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    return x_star.float(), {"e0": float(e0), "e_star": float(e_star), "g0_rms": g0_rms, "g_star_rms": g_star_rms}


def build_rod_crucibles(device: torch.device) -> list[tuple[str, ProceduralRodSample, int, int]]:
    sampler = RodCurriculumSampler(seed=777)
    specs = []
    # 1. Stiff catenary cable (10^4:1 stretch-to-bend, dt=1/60)
    s1 = sampler.sample(device, regime="catenary_chain")
    s1.dt = 1.0 / 60.0
    s1.stretch_stiffness = torch.full_like(s1.stretch_stiffness, 1e4)
    s1.bend_stiffness = torch.full_like(s1.bend_stiffness, 1.0)
    specs.append(("rod_catenary_1e4_dt60", s1, 20, 15))

    # 2. Extreme stiff cable (10^5:1 stretch-to-bend, dt=1/30)
    s2 = sampler.sample(device, regime="hanging_cable")
    s2.dt = 1.0 / 30.0
    s2.stretch_stiffness = torch.full_like(s2.stretch_stiffness, 1e5)
    s2.bend_stiffness = torch.full_like(s2.bend_stiffness, 1.0)
    specs.append(("rod_cable_1e5_dt30", s2, 16, 15))

    # 3. Multi-strand net (dt=1/60)
    s3 = sampler.sample(device, regime="net")
    s3.dt = 1.0 / 60.0
    specs.append(("rod_net_dt60", s3, 20, 15))

    # 4. Braid (dt=1/60)
    s4 = sampler.sample(device, regime="braid")
    s4.dt = 1.0 / 60.0
    specs.append(("rod_braid_dt60", s4, 20, 15))
    return specs


@torch.no_grad()
def evaluate_rod_crucibles(model_name: str, network: LearnedOptimizer, specs, device: torch.device, out_dir: Path) -> list[dict]:
    use_hess = getattr(network, "hessian_features", "none") != "none"
    rows = []
    for name, s, frames, K in specs:
        sys = RodSystem(
            rest=s.rest, edges=s.edges, hinges=s.hinges,
            stretch_stiffness=s.stretch_stiffness, bend_stiffness=s.bend_stiffness,
            mass=s.vertex_mass, pinned=s.pinned, dt=s.dt, gravity=s.gravity,
            has_ground=s.has_ground, ground_y=s.ground_y,
        )
        _, _, h6_r = sys.eval_all(s.rest, s.rest, s.rest, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h6_r[:, 0] + h6_r[:, 1] + h6_r[:, 2]) / 3.0
        inert_diag = s.vertex_mass / (s.dt * s.dt)
        graph = _rod_graph(s.edges, len(s.rest), network, v_stiff=v_stiff)
        free = ~s.pinned

        pos = s.initial_positions.clone()
        vel = s.initial_velocity.clone()
        hist = network.initial_history(pos[None])
        rho_list, gap_list, grms_list = [], [], []
        mono_hits, mono_tot = 0, 0
        exploded = False
        probe_frames = {0, frames // 2, frames - 1}
        t0 = time.perf_counter()

        for f in range(frames):
            inert = pos + s.dt * vel
            if s.pin_targets is not None and bool(s.pinned.any()):
                inert[s.pinned] = s.pin_targets
            cand = inert.clone()
            e_init, g_cur, h6_cur = sys.eval_all(cand, inert, pos, need_energy=True, need_grad=True, need_hess=use_hess)
            g0_rms = float(g_cur.masked_fill(s.pinned[:, None], 0.0)[free].square().mean().sqrt()) if bool(free.any()) else 0.0

            e_star_local = None
            if f in probe_frames and torch.isfinite(e_init) and g0_rms > 1e-7:
                _, info = _solve_rod_lbfgs_truth(sys, cand, inert, pos, s.pin_targets)
                e_star_local = info["e_star"]

            prev_e = float(e_init)
            for k in range(K):
                upd, hist = network(
                    gradient=g_cur[None], history=hist, pinned=s.pinned, graph=graph,
                    hessian6=h6_cur if use_hess else None,
                    inertia_diag=inert_diag if use_hess else None,
                )
                cand = cand + upd[0].masked_fill(s.pinned[:, None], 0.0)
                if s.pin_targets is not None and bool(s.pinned.any()):
                    cand[s.pinned] = s.pin_targets
                e_next, g_cur, h6_cur = sys.eval_all(cand, inert, pos, need_energy=True, need_grad=True, need_hess=use_hess)
                if not torch.isfinite(e_next) or not torch.isfinite(cand).all():
                    exploded = True
                    break
                mono_tot += 1
                if float(e_next) < prev_e:
                    mono_hits += 1
                prev_e = float(e_next)
            if exploded:
                break
            g_end = float(g_cur.masked_fill(s.pinned[:, None], 0.0)[free].square().mean().sqrt()) if bool(free.any()) else 0.0
            grms_list.append(g_end)
            if g0_rms > 1e-12 and g_end > 0.0:
                rho_list.append(math.log10(g0_rms / max(g_end, 1e-20)) / K)
            if e_star_local is not None and (float(e_init) - e_star_local) > 1e-12:
                gap_list.append((prev_e - e_star_local) / (float(e_init) - e_star_local))
            vel = (cand - pos) / s.dt
            pos = cand

        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, frames)
        rm = rod_metrics(pos, s.edges, sys.rest_lengths) if not exploded else {"stretch_p99": float("nan"), "max_stretch_err": float("nan")}
        rec = {
            "model": model_name,
            "scene": name,
            "family": "rod_1d",
            "verts": len(s.rest),
            "dt": s.dt,
            "K": K,
            "exploded": exploded,
            "rho_K": float(np.mean(rho_list)) if rho_list else float("nan"),
            "rel_energy_gap": float(np.mean(gap_list)) if gap_list else float("nan"),
            "r_gRMS": float(np.mean(grms_list)) if grms_list else float("nan"),
            "stretch_p99": float(rm["stretch_p99"]),
            "max_stretch_err": float(rm["max_stretch_err"]),
            "monotone_rate": mono_hits / max(1, mono_tot),
            "ms_per_step": ms,
        }
        rows.append(rec)
        print(
            f"[{model_name:22s}] {name:22s} | expl={str(exploded):5s} | rhoK={rec['rho_K']:+.3f} "
            f"| relE={rec['rel_energy_gap']:.2e} | str99={rec['stretch_p99']:.4f} | mono={rec['monotone_rate']:.2f}",
            flush=True,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"summary_rod_{model_name}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / f"summary_rod_{model_name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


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
    net = build_from_config(net_cfg, device, train=True)

    matrix, other = [], []
    out_heads = [net.direction_head[-1], net.scale_head[-1], net.latent_head]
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

        def eval_grp(x_cat, need_e, need_h):
            es, gs, hs = [], [], []
            for e, x_i in zip(grp, x_cat.split(v_sizes)):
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
            feats, raw_g, p_newt, p_sc = packed_features_for(
                net,
                gradient=grad, history=hist, pinned=pinned, lengths=v_lens, node_ids=node_ids,
                graph=graph, local_features=True,
                hessian6=h6 if use_hess else None, inertia_diag=inert_diag if use_hess else None,
                hessian_features=args.hessian_features, return_newton=True,
            )
            upd, next_ls, next_lat = forward_packed(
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
