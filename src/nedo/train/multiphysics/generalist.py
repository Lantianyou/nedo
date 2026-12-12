"""Multi-physics generalist trainer with DDP coalesced AllReduce and gradient-conflict diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nedo.checkpoint import adapt_optimizer_state_dict, save_checkpoint
from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.config import NetworkConfig

from .adapters import (
    ABDFamilyAdapter,
    ClothFamilyAdapter,
    CoupledFamilyAdapter,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
)
from .health import GRAD_EPS, FamilySignal, UpdateGuard, gradient_norm, rank_consensus, reduce_signals
from .optim import (
    ModelEMA,
)
from .optim import (
    build_optimizers as _build_optimizers,
)
from .optim import (
    cosine_lr as _lr_at,
)
from .optim import (
    parameter_groups as _parameter_groups,
)

ALL_FAMILIES = ("cloth", "proc_cloth", "tet", "rod", "abd", "coupled")

@torch.no_grad()
def _compute_conflict_record(
    step: int,
    family_grads: dict[str, list[torch.Tensor]],
    groups: dict[str, list[int]],
) -> dict:
    fams = list(family_grads.keys())
    norms = {}
    for f in fams:
        s = sum(float(g.float().square().sum().item()) for g in family_grads[f])
        norms[f] = math.sqrt(max(0.0, s))

    cos_by_group: dict[str, dict[str, float]] = {}
    all_groups = dict(groups)
    all_groups["all"] = sorted({idx for idxs in groups.values() for idx in idxs})

    for gname, idxs in all_groups.items():
        if not idxs:
            continue
        pair_map: dict[str, float] = {}
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                fa, fb = fams[i], fams[j]
                dot = 0.0
                na2 = 0.0
                nb2 = 0.0
                for idx in idxs:
                    ga = family_grads[fa][idx].float()
                    gb = family_grads[fb][idx].float()
                    dot += float((ga * gb).sum().item())
                    na2 += float(ga.square().sum().item())
                    nb2 += float(gb.square().sum().item())
                denom = math.sqrt(na2 * nb2)
                pair_map[f"{fa}_vs_{fb}"] = dot / denom if denom > 1e-18 else 0.0
        cos_by_group[gname] = pair_map

    return {"step": step, "grad_norms": norms, "cosine": cos_by_group}


@torch.no_grad()
def _allreduce_grads(params: list[torch.Tensor], world_size: int, *, local_ok: bool = True, valid_ranks: int | None = None):
    if world_size <= 1:
        return
    if local_ok:
        flat = torch.cat([
            (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
            for p in params
        ])
    else:
        flat = torch.cat([torch.zeros_like(p).reshape(-1) for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    denom = float(world_size if valid_ranks is None else max(1, valid_ranks))
    flat.div_(denom)
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = flat[off:off + n].view_as(p).clone()
        else:
            p.grad.copy_(flat[off:off + n].view_as(p))
        off += n


def _parse_iter_budgets(spec: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(item.strip()) for item in spec.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("iteration budgets must be comma-separated positive integers") from exc
    if not budgets or any(budget <= 0 for budget in budgets):
        raise argparse.ArgumentTypeError("iteration budgets must be comma-separated positive integers")
    return budgets


def _parse_kv_str(spec: str, defaults: dict[str, str]) -> dict[str, str]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def _parse_kv_int(spec: str, defaults: dict[str, int]) -> dict[str, int]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = int(v.strip())
    return out


def _parse_kv_float(spec: str, defaults: dict[str, float]) -> dict[str, float]:
    out = dict(defaults)
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = float(v.strip())
    return out


def network_config(args: argparse.Namespace) -> NetworkConfig:
    return NetworkConfig(
        width=args.width,
        depth=args.depth,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=args.coarse_levels,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=args.latent_dim,
        hessian_features=args.hessian_features,
        step_anchor=args.step_anchor,
        coarsen_mode=args.coarsen_mode,
        target_coarsen_ratio=args.target_coarsen_ratio,
        amg_ratio_threshold=args.amg_ratio_threshold,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        coarse_skip=args.coarse_skip,
        interface_features=args.interface_features,
        spectral_film=args.spectral_film,
        secant_momentum=args.secant_momentum,
        hessian_frame=args.hessian_frame,
        stiff_msg=args.stiff_msg,
        rodrigues_coarse=args.rodrigues_coarse,
        monotone_guard=args.monotone_guard,
        coarse_local_scale=args.coarse_local_scale,
        conserve_momentum=args.conserve_momentum,
        geom_features=args.geom_features,
        jacobi_smoother=args.jacobi_smoother,
        zero_dir_bias=args.zero_dir_bias,
        krylov_dim=args.krylov_dim,
        krylov_pre_residual=args.krylov_pre_residual,
        krylov_res_encoder=args.krylov_res_encoder,
        sa_amg_nn_residual=args.sa_amg_nn_residual,
        equivariant_vec=args.equivariant_vec,
        equiv_rigid_scale=args.equiv_rigid_scale,
        equiv_scale_gap=args.equiv_scale_gap,
    )


def parse_options(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Rung 3 & Rung 4 Unified Multi-Physics Foundation Trainer")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--families", type=str, default="cloth,tet,rod,abd")
    p.add_argument("--batch-spec", type=str, default="cloth=4,tet=4,rod=2,abd=2")
    p.add_argument("--pool-spec", type=str, default="cloth=16,tet=24,rod=16,abd=16")
    p.add_argument("--weight-spec", type=str, default="cloth=1.0,tet=1.0,rod=1.0,abd=1.0")
    p.add_argument(
        "--family-grad-norm-spec",
        type=str,
        default="",
        help="Optional per-family grad_norm_mode override (e.g. cloth=asinh,tet=l2,rod=l2,abd=l2). "
        "When --dat-ipc is set and this is empty, cloth uses asinh while smooth families stay on --grad-norm-mode.",
    )
    p.add_argument(
        "--max-verts-per-family",
        type=int,
        default=0,
        help="Optional per-family total vertex budget per batch (0 = unlimited; e.g. 16384 for 24GB 4090s).",
    )
    p.add_argument("--proc-cloth-min-verts", type=int, default=150)
    p.add_argument("--proc-cloth-max-verts", type=int, default=2000)
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--wide-cloth-material", action="store_true", default=True)
    p.add_argument("--no-wide-cloth-material", dest="wide_cloth_material", action="store_false")
    p.add_argument("--multi-dt-cloth", action="store_true", default=True)
    p.add_argument("--dat-ipc", action="store_true", help="Enable Stage 4B DAT-in-the-loop + IPC cloth barrier")
    p.add_argument("--cloth-contact-model", type=str, default="", choices=["", "cubic", "ipc_cloth", "ipc"])
    p.add_argument("--cloth-dat", type=str, default="auto", choices=["auto", "true", "false"])
    p.add_argument("--cloth-dat-ste", type=str, default="auto", choices=["auto", "tangent", "detach", "ste"])
    p.add_argument("--cloth-dat-unproj-weight", type=float, default=-1.0)
    p.add_argument("--cloth-contact-stiffness", type=float, default=-1.0)
    p.add_argument("--clean-cloth-init", action="store_true", help="Relax & audit garment initial positions so iter-0 enters with zero body/self penetration")
    p.add_argument("--tet-max-hetero-ratio", type=float, default=10000.0, help="Upper bound of TetCurriculumSampler stiffness_ratio_range")
    p.add_argument("--tet-loss-mode", type=str, default="global", choices=["global", "precond_h025", "precond_h050"], help="Optional rest-Hessian diagonal preconditioning for heterogeneous Tet backward loss")
    p.add_argument("--tet-bptt-unroll", action="store_true", help="Enable balanced local + terminal telescoping BPTT in TetFamilyAdapter")
    p.add_argument("--sync-k-steps", dest="sync_k_steps", action="store_true", default=True,
                   help="Broadcast rank-0 unroll k_steps across DDP ranks to reduce barrier wait")
    p.add_argument("--no-sync-k-steps", dest="sync_k_steps", action="store_false")
    p.add_argument("--contact-ramp-steps", type=int, default=10000)
    p.add_argument(
        "--coupled-loss-mode",
        type=str,
        default="global",
        choices=["global", "subdomain", "precond_h025", "precond_h050"],
        help="Coupled backward loss balancing; subdomain information is never exposed to the network.",
    )
    p.add_argument(
        "--coupled-ref-cache",
        type=str,
        default="",
        help="Optional directory of pre-computed OOD-isolated procedural CoupledCurriculumSampler float64 trajectories.",
    )
    p.add_argument(
        "--coupled-disp-weight",
        type=float,
        default=0.0,
        help="Blend weight in [0, 1] for per-subdomain kappa=1 displacement supervision ||x - x*|| in coupled training.",
    )
    p.add_argument(
        "--reset-rot-head-scale",
        action="store_true",
        help="Reset coarse_rot_head.bias[6] to 0.0 (s_rigid=+2.0) after loading --init-weights.",
    )
    p.add_argument(
        "--bptt-unroll",
        action="store_true",
        help="Keep telescoping candidate sum attached across unroll steps in CoupledFamilyAdapter (multi-step variational BPTT).",
    )
    p.add_argument("--coupled-stiff-max", type=float, default=1e5, help="Upper bound of coupled stiffness_span_range.")
    p.add_argument("--coupled-k-max", type=float, default=1e6, help="Upper bound of coupled coupling_stiffness_range.")
    p.add_argument("--coupled-mag-weight", action="store_true", help="Weight coupled episode losses by log(1 + ||g_k||/||g_0||) to penalize k=0 blowups and terminal gradient spikes.")

    # Architecture knobs (Foundation V2 defaults)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--coarse-depth", type=int, default=4)
    p.add_argument("--coarse-levels", type=int, default=2)
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--hessian-features", type=str, default="diag3x3", choices=["none", "scalar", "diag3x3"])
    p.add_argument("--step-anchor", type=str, default="none", choices=["none", "newton_scale", "newton_hybrid"])
    p.add_argument("--coarsen-mode", type=str, default="stiffness_amg", choices=["fixed", "adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg"])
    p.add_argument("--target-coarsen-ratio", type=float, default=10.0)
    p.add_argument("--amg-ratio-threshold", type=float, default=10.0)
    p.add_argument("--offset-min", type=float, default=-9.0)
    p.add_argument("--offset-max", type=float, default=2.0)
    p.add_argument("--coarse-skip", action="store_true")
    p.add_argument("--no-coarse-skip", dest="coarse_skip", action="store_false")
    p.set_defaults(coarse_skip=True)
    p.add_argument("--interface-features", action="store_true", help="Enable 3 scale-invariant cross-interface stiffness-jump features")
    p.add_argument("--spectral-film", action="store_true", help="Enable zero-scatter per-vertex Spectral FiLM epilogue modulation")
    p.add_argument("--secant-momentum", action="store_true", help="Enable 6 world-frame secant curvature features + learned momentum/backtrack skip")
    p.add_argument("--hessian-frame", action="store_true", help="Enable 6 unit-norm deviatoric 3x3 Hessian orientation features")
    p.add_argument("--stiff-msg", action="store_true", help="Enable stiffness-weighted dual neighbor aggregation")
    p.add_argument("--rodrigues-coarse", action="store_true", help="Enable live-pose exact SO(3) Rodrigues 6-DOF coarse rigid-body update + torque restriction")
    p.add_argument("--monotone-guard", action="store_true", help="Enable posterior secant monotone backtrack + descent projection gate")
    p.add_argument("--coarse-local-scale", action="store_true", help="Scale coarse_dir by per-vertex effective_log_scale instead of bare global log_scale")
    p.add_argument("--conserve-momentum", action="store_true", help="Enable exact Newton's 3rd Law free-axis linear momentum conservation projection")
    p.add_argument("--geom-features", action="store_true", help="Enable co-rotational lever-arm geometric features in fine & post-prolongation blocks")
    p.add_argument("--jacobi-smoother", action="store_true", help="Enable strictly contractive learned per-vertex damped block-Jacobi residual smoother (w in (0, 0.85))")
    p.add_argument("--zero-dir-bias", action="store_true", help="Zero vector-direction readout biases for reflection symmetry on unforced axes")
    p.add_argument("--krylov-dim", type=int, default=0, help="O(m^2 N) Galerkin Neural Krylov subspace dimension (0=disabled, >=2 enabled)")
    p.add_argument("--krylov-pre-residual", action="store_true", help="Pre-Krylov residual feedback: feed g_rem = g + H u_sub into MultigridOptimizer")
    p.add_argument("--krylov-res-encoder", action="store_true", help="Clean zero-init, zero-bias g_rem residual + coarse-torque encoder")
    p.add_argument(
        "--sa-amg-nn-residual",
        type=float,
        default=0.0,
        help="Opt-in stiff-mode-filtered neural residual weight inside SA-AMG (default 0.0).",
    )
    p.add_argument(
        "--sa-amg-cotrain",
        action="store_true",
        help="Co-train the differentiable SA-AMG residual on proc_cloth. Coupled keeps its regular training path.",
    )
    p.add_argument("--equivariant-vec", action="store_true", help="Use exact O(3)-equivariant vector-scalar multigrid with coarse axial/Featherstone coupling")
    p.add_argument("--equiv-rigid-scale", action="store_true", help="Learned O(3)-invariant coarse 6-DOF (s_rot, s_trans) log-scale boost in [-8, +8]")
    p.add_argument("--equiv-scale-gap", action="store_true", help="Dimensionless O(3)/mass-invariant Newton-step vs log_scale gap features")

    # Optimization & logging knobs
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--unroll-steps", type=int, default=4)
    p.add_argument(
        "--iter-budgets",
        type=_parse_iter_budgets,
        default="10,15,25",
        help="Comma-separated positive per-frame iteration budgets sampled for each episode.",
    )
    p.add_argument("--grad-norm-mode", type=str, default="l2", choices=["l2", "asinh"])
    p.add_argument("--grad-asinh-scale", type=float, default=1.0)
    p.add_argument("--eq-family-grad", action="store_true", help="Equalize L2 norm of per-family gradients before sum")
    p.add_argument("--lr-max", type=float, default=1e-4)
    p.add_argument("--lr-min", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay (<= 0 disables EMA)")
    p.add_argument(
        "--horizon-step-offset",
        type=int,
        default=0,
        help="Step offset added when querying adapter horizon/contact schedules.",
    )
    p.add_argument("--init-weights", type=str, default="")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--conflict-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, help="Checkpoint interval (250 with funnel, otherwise 10000)")
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(dynamic=True) on packed feature extraction and MultigridOptimizer.forward_packed.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-inactive-steps", type=int, default=32, help="Stop after this many consecutive global no-update steps (0 disables)")
    p.add_argument("--max-skip-fraction", type=float, default=0.9, help="Stop at this skipped fraction in the last 100 steps (0 disables)")
    p.add_argument("--screen-scene", default="extreme_stiff_1e8_coupled")
    p.add_argument("--screen-k", type=int, default=30)
    p.add_argument("--screen-patience", type=int, default=0, help="Stop after N consecutive failed checkpoint screens (0 keeps training)")
    p.add_argument("--auto-bench", choices=("fast", "standard", "funnel"), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.save_every is None:
        args.save_every = 250 if args.auto_bench == "funnel" else 10000
    if min(args.steps, args.log_every, args.save_every, args.screen_k) < 1 or min(args.max_inactive_steps, args.screen_patience) < 0:
        p.error("Intervals and budgets must be positive and patience nonnegative")
    if not 0 <= args.max_skip_fraction <= 1:
        p.error("--max-skip-fraction must be in [0,1]")
    if args.screen_patience and args.auto_bench != "funnel":
        p.error("--screen-patience requires the cluster funnel")
    if args.auto_bench == "funnel":
        from nedo.bench_v2.unified import PROFILES
        if args.screen_scene not in PROFILES["all"]["scenes"]:
            p.error(f"Unknown screen scene {args.screen_scene}")
    return args


def main():
    args = parse_options()
    events = Path(args.out) / "auto_bench"
    iteration_budgets: tuple[int, ...] = args.iter_budgets

    # DDP setup
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + 1000 * rank)
    out_dir = Path(args.out)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.auto_bench:
            events.mkdir(exist_ok=True)
            if (events / "done").exists() or (events / "stop.json").exists() or any(events.glob("*.ready")):
                raise FileExistsError(f"Use a fresh auto-bench run directory: {out_dir}")

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in families:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown family {f!r}, expected subset of {ALL_FAMILIES}")

    batch_spec = _parse_kv_int(
        args.batch_spec, {"cloth": 4, "proc_cloth": 4, "tet": 4, "rod": 2, "abd": 2, "coupled": 2},
    )
    pool_spec = _parse_kv_int(
        args.pool_spec, {"cloth": 16, "proc_cloth": 16, "tet": 24, "rod": 16, "abd": 16, "coupled": 10},
    )
    weight_spec = _parse_kv_float(
        args.weight_spec,
        {"cloth": 1.0, "proc_cloth": 1.0, "tet": 1.0, "rod": 1.0, "abd": 1.0, "coupled": 1.0},
    )
    default_gn = {f: args.grad_norm_mode for f in ALL_FAMILIES}
    if args.dat_ipc and not args.family_grad_norm_spec:
        # Stage 4B rule: tight-contact cloth uses asinh, while smooth elasticity families remain on l2
        # to prevent Rod/Tet regression during contact polish.
        default_gn["cloth"] = "asinh"
    grad_norm_spec = _parse_kv_str(args.family_grad_norm_spec, default_gn)
    for f, mode in grad_norm_spec.items():
        if mode not in ("l2", "asinh"):
            raise ValueError(f"Unknown grad_norm_mode {mode!r} for family {f!r}")
    w_sum = sum(weight_spec[f] for f in families)
    fam_weights = {f: weight_spec[f] / max(1e-8, w_sum) for f in families}

    net_cfg = network_config(args)
    network = build_from_config(net_cfg, device, train=True)

    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd = ckpt.get("ema_network", ckpt.get("network", ckpt.get("model", ckpt)))
        sd, adapt_notes = adapt_optimizer_state_dict(network, sd)
        missing, unexpected = network.load_state_dict(sd, strict=False)
        # If warm-starting a deeper model (e.g. depth=2 from depth=1), zero-init the output
        # projections of newly added residual fine blocks so step-0 outputs stay bit-identical.
        if hasattr(network, "blocks"):
            for bi, blk in enumerate(network.blocks):
                if f"blocks.{bi}.projection.weight" in missing:
                    with torch.no_grad():
                        blk.projection.weight.zero_()
                        blk.projection.bias.zero_()
                        blk.mlp[2].weight.zero_()
                        blk.mlp[2].bias.zero_()
        if args.reset_rot_head_scale and getattr(network, "coarse_rot_head", None) is not None:
            with torch.no_grad():
                network.coarse_rot_head.bias[6].zero_()
        if rank == 0:
            note_str = f" adapt={adapt_notes}" if adapt_notes else ""
            print(f"[init] loaded {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)}){note_str}", flush=True)

    # Broadcast initial weights across DDP ranks so all ranks start bit-identical
    if world_size > 1:
        for p_tensor in network.parameters():
            dist.broadcast(p_tensor.data, src=0)

    ema = ModelEMA(network, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    if args.compile and device.type == "cuda":
        from nedo.nn import features as _feat_mod
        from nedo.nn import multigrid as _mg_mod

        compiled_pf = torch.compile(_feat_mod.packed_multigrid_node_features, dynamic=True)
        _feat_mod.packed_multigrid_node_features = compiled_pf
        _mg_mod.packed_multigrid_node_features = compiled_pf
        if hasattr(network, "forward_packed"):
            network.forward_packed = torch.compile(network.forward_packed, dynamic=True)
        if rank == 0:
            print("[compile] enabled torch.compile(dynamic=True) on packed features + forward_packed", flush=True)

    params = [p_t for p_t in network.parameters() if p_t.requires_grad]
    n_params = sum(p_t.numel() for p_t in params)
    layer_groups = _parameter_groups(network)

    data_root = Path(args.data_root) if args.data_root else (Path(__file__).resolve().parents[4] / "datasets")

    adapters = {}
    for f in families:
        f_seed = args.seed + 1000 * rank + 97 * ALL_FAMILIES.index(f)
        f_gn = grad_norm_spec[f]
        if f == "cloth":
            cloth_dat_opt = None if args.cloth_dat == "auto" else (args.cloth_dat == "true")
            cloth_ste_opt = None if args.cloth_dat_ste == "auto" else args.cloth_dat_ste
            cloth_unproj_opt = None if args.cloth_dat_unproj_weight < 0.0 else float(args.cloth_dat_unproj_weight)
            cloth_stiff_opt = None if args.cloth_contact_stiffness < 0.0 else float(args.cloth_contact_stiffness)
            adapters[f] = ClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["cloth"], batch_size=batch_spec["cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                data_root=data_root, wide_material=args.wide_cloth_material,
                multi_dt=args.multi_dt_cloth, dat_ipc=args.dat_ipc,
                contact_model=args.cloth_contact_model or None,
                cloth_dat=cloth_dat_opt,
                dat_ste_mode=cloth_ste_opt,
                dat_unproj_weight=cloth_unproj_opt,
                cloth_contact_stiffness=cloth_stiff_opt,
                contact_ramp_steps=args.contact_ramp_steps,
                clean_cloth_init=args.clean_cloth_init,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "proc_cloth":
            adapters[f] = ProcClothFamilyAdapter(
                network, device,
                pool_size=pool_spec["proc_cloth"], batch_size=batch_spec["proc_cloth"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                vert_range=(args.proc_cloth_min_verts, args.proc_cloth_max_verts),
                max_verts_mesh=args.proc_cloth_max_verts,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
                sa_amg_cotrain=args.sa_amg_cotrain,
                sa_amg_nn_residual=args.sa_amg_nn_residual,
            )
        elif f == "tet":
            adapters[f] = TetFamilyAdapter(
                network, device,
                pool_size=pool_spec["tet"], batch_size=batch_spec["tet"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                max_hetero_ratio=args.tet_max_hetero_ratio,
                loss_mode=args.tet_loss_mode,
                bptt_unroll=args.tet_bptt_unroll,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "rod":
            adapters[f] = RodFamilyAdapter(
                network, device,
                pool_size=pool_spec["rod"], batch_size=batch_spec["rod"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "abd":
            adapters[f] = ABDFamilyAdapter(
                network, device,
                pool_size=pool_spec["abd"], batch_size=batch_spec["abd"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                sync_k_steps=args.sync_k_steps,
            )
        elif f == "coupled":
            adapters[f] = CoupledFamilyAdapter(
                network, device,
                pool_size=pool_spec["coupled"], batch_size=batch_spec["coupled"],
                unroll_steps=args.unroll_steps, grad_norm_mode=f_gn,
                grad_asinh_scale=args.grad_asinh_scale, seed=f_seed,
                loss_mode=args.coupled_loss_mode,
                iteration_budgets=iteration_budgets,
                max_verts=args.max_verts_per_family,
                ref_cache_dir=args.coupled_ref_cache or None,
                disp_weight=args.coupled_disp_weight,
                bptt_unroll=args.bptt_unroll,
                stiffness_max=args.coupled_stiff_max,
                coupling_max=args.coupled_k_max,
                mag_weight=args.coupled_mag_weight,
                sync_k_steps=args.sync_k_steps,
            )

    optimizers = _build_optimizers(network, lr=args.lr_max)

    if rank == 0:
        cfg_meta = {
            "args": vars(args),
            "network_config": net_cfg.__dict__,
            "n_params": n_params,
            "world_size": world_size,
            "families": families,
            "fam_weights": fam_weights,
            "auto_bench": args.auto_bench,
            "residual_families": [f for f in families if getattr(adapters[f], "sa_amg_cotrain", False)
                                  and args.sa_amg_nn_residual > 0 and args.krylov_dim > 0],
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n")
        print(
            f"[start] families={families} world_size={world_size} params={n_params:,} "
            f"width={args.width} cd={args.coarse_depth} hess={args.hessian_features} "
            f"amg={args.coarsen_mode} cskip={args.coarse_skip} eqgrad={args.eq_family_grad} dat_ipc={args.dat_ipc}",
            flush=True,
        )

    def _save_ckpt(step_idx: int):
        if rank != 0:
            return
        payload = {
            "step": step_idx,
            "network": network.state_dict(),
            "config": {"network": net_cfg.__dict__},
            "args": vars(args),
        }
        if ema is not None:
            ema_sd = ema.state_dict()
            payload["ema_network"] = ema_sd
            ema_payload = {
                "step": step_idx,
                "network": ema_sd,
                "raw_network": payload["network"],
                "config": {"network": net_cfg.__dict__},
                "args": vars(args),
            }
            save_checkpoint(out_dir / f"weights_ema_{step_idx:06d}.pt", ema_payload)
            save_checkpoint(out_dir / "weights_ema_latest.pt", ema_payload)
        save_checkpoint(out_dir / f"weights_{step_idx:06d}.pt", payload)
        save_checkpoint(out_dir / "weights_latest.pt", payload)
        if args.auto_bench:
            # Numbered files are immutable. Only publish after the atomic checkpoint renames.
            prefix = "weights_ema" if ema is not None else "weights"
            event = {"step": step_idx, "ckpt": f"{prefix}_{step_idx:06d}.pt", "scene": args.screen_scene,
                     "k": args.screen_k, "patience": args.screen_patience, "created": time.time()}
            ready = events / f"{step_idx:09d}.ready"
            ready.with_suffix(".tmp").write_text(json.dumps(event))
            ready.with_suffix(".tmp").replace(ready)

    t0 = time.perf_counter()
    log_path = out_dir / "train.jsonl"
    conflict_path = out_dir / "grad_conflict.jsonl"
    running = {
        f: {
            "rho_K": [], "monotone_rate": [], "loss": [], "resets": 0,
            "clip_frac": [], "dat_refreshes": [], "body_pen_verts": [], "disp_err_mm": [],
        }
        for f in families
    }
    skipped_steps = 0
    guard = UpdateGuard(args.max_inactive_steps, max_skipped=args.max_skip_fraction)
    signals = {f: FamilySignal() for f in families}

    for step in range(1, args.steps + 1):
        lr = _lr_at(step - 1, args.steps, args.lr_max, args.lr_min, warmup=args.warmup)
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)

        measure_conflict = (len(families) > 1) and (args.conflict_every > 0) and (step % args.conflict_every == 0)
        # Always separate per-family grads when multiple families run so post-backward family weights work
        # (pre-backward scaling of loss_f is cancelled by Normalize*Backward).
        need_separate_grads = len(families) > 1

        fam_grads: dict[str, list[torch.Tensor]] = {}
        fam_norms: dict[str, float] = {}
        batch_stats = {}
        valid_norms: dict[str, float] = {}
        any_valid = False
        all_grads_finite = True

        for f in families:
            loss_f, st = adapters[f].forward_loss(step + args.horizon_step_offset)
            batch_stats[f] = st
            running[f]["rho_K"].append(st["rho_K"])
            running[f]["monotone_rate"].append(st["monotone_rate"])
            running[f]["loss"].append(st["loss"])
            running[f]["resets"] = st["resets"]
            if "clip_frac" in st:
                running[f]["clip_frac"].append(st["clip_frac"])
                running[f]["dat_refreshes"].append(st["dat_refreshes"])
                running[f]["body_pen_verts"].append(st["body_pen_verts"])
            if "disp_err_mm" in st:
                running[f]["disp_err_mm"].append(st["disp_err_mm"])

            if loss_f is None or not bool(torch.isfinite(loss_f)):
                if need_separate_grads:
                    fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                    fam_norms[f] = 0.0
                continue

            if need_separate_grads:
                for pt in params:
                    pt.grad = None
            if st.get("zero_residual_jacobian", False):
                # Count as a valid zero rank, retaining the original reduction denominator.
                del loss_f
                st["backward_bypassed"] = 1
                norm = 0.0
            else:
                loss_f.backward()
                norm = gradient_norm(params)
            if math.isfinite(norm):
                valid_norms[f] = norm
                any_valid = True
            else:
                all_grads_finite = False
            if need_separate_grads:
                fam_norms[f] = valid_norms.get(f, 0.0)
                fam_grads[f] = [
                    (pt.grad.detach().clone() if f in valid_norms and pt.grad is not None else torch.zeros_like(pt))
                    for pt in params
                ]

        if need_separate_grads and any_valid and all_grads_finite:
            if measure_conflict and rank == 0:
                rec = _compute_conflict_record(step, fam_grads, layer_groups)
                with open(conflict_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")

            # Recombine per-family gradients into p.grad using multi-tensor foreach ops (zero extra syncs)
            if args.eq_family_grad:
                active_norms = [v for v in fam_norms.values() if v > GRAD_EPS]
                mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
                scales = {
                    f: (fam_weights[f] * (mean_norm / fam_norms[f]) if fam_norms[f] > GRAD_EPS else 0.0)
                    for f in families
                }
            else:
                scales = fam_weights

            acc_list = [torch.zeros_like(pt) for pt in params]
            for f in families:
                sc = scales[f]
                if sc > 0.0:
                    torch._foreach_add_(acc_list, fam_grads[f], alpha=sc)
            for pt, acc in zip(params, acc_list):
                pt.grad = acc

        # Fault-tolerant DDP finiteness sync: bad ranks contribute 0 gradient instead of
        # aborting the entire cluster step (critical at 16-24 GPUs).
        local_norm = gradient_norm(params) if need_separate_grads else valid_norms.get(families[0], 0.0)
        local_ok = any_valid and all_grads_finite and math.isfinite(local_norm)
        requested = rank == 0 and args.screen_patience > 0 and step % 5 == 0 and (events / "stop.json").exists()
        valid_ranks, global_ok, pruned = rank_consensus(local_ok, local_norm > GRAD_EPS, requested, device)
        if global_ok:
            _allreduce_grads(params, world_size, local_ok=local_ok, valid_ranks=valid_ranks)
            if args.grad_clip > 0.0:
                clip_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                norm = float(clip_norm) if world_size > 1 else local_norm
            else:
                norm = gradient_norm(params) if world_size > 1 else local_norm
            global_ok = math.isfinite(norm) and norm > GRAD_EPS
        if global_ok:
            for opt in optimizers:
                opt.step()
            if ema is not None:
                ema.update(network)
        else:
            skipped_steps += 1
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

        for f in families:
            contributes = local_ok and global_ok and (not need_separate_grads or fam_weights[f] > 0)
            signals[f].record(valid_norms.get(f), contributes, batch_stats[f])
        stop_reason = guard.observe(global_ok) or ("screen_patience" if pruned else None)
        if step % args.log_every == 0 or step == 1 or step == args.steps or stop_reason:
            reports = reduce_signals(signals, device)
            signals = {f: FamilySignal() for f in families}
            elapsed = time.perf_counter() - t0
            if rank == 0:
                rec = {
                    "step": step,
                    "lr": lr,
                    "seconds": elapsed,
                    "world_size": world_size,
                    "skipped": skipped_steps,
                    "updates": step - skipped_steps,
                    "stop_reason": stop_reason,
                    "families": {},
                }
                parts = []
                for f in families:
                    r = running[f]
                    rho_m = float(np.mean(r["rho_K"])) if r["rho_K"] else 0.0
                    mono_m = float(np.mean(r["monotone_rate"])) if r["monotone_rate"] else 0.0
                    loss_m = float(np.mean(r["loss"])) if r["loss"] else 0.0
                    rec["families"][f] = {
                        **reports[f],
                        "loss": loss_m,
                        "rho_K": rho_m,
                        "monotone_rate": mono_m,
                        "resets": r["resets"],
                    }
                    extra_s = ""
                    if r["clip_frac"]:
                        cf_m = float(np.mean(r["clip_frac"]))
                        dr_m = float(np.mean(r["dat_refreshes"]))
                        bp_m = float(np.mean(r["body_pen_verts"]))
                        rec["families"][f]["clip_frac"] = cf_m
                        rec["families"][f]["dat_refreshes"] = dr_m
                        rec["families"][f]["body_pen_verts"] = bp_m
                        extra_s = f",cf={cf_m:.3f},dr={dr_m:.1f},bp={bp_m:.0f}"
                        r["clip_frac"].clear()
                        r["dat_refreshes"].clear()
                        r["body_pen_verts"].clear()
                    if r["disp_err_mm"]:
                        dm_m = float(np.mean(r["disp_err_mm"]))
                        rec["families"][f]["disp_err_mm"] = dm_m
                        extra_s += f",disp={dm_m:.2f}mm"
                        r["disp_err_mm"].clear()
                    parts.append(f"{f}:rho={rho_m:.3f},m={mono_m:.2f},rst={r['resets']}{extra_s}")
                    r["rho_K"].clear()
                    r["monotone_rate"].clear()
                    r["loss"].clear()
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:6d}/{args.steps}] lr={lr:.2e} t={elapsed:6.1f}s skip={skipped_steps} | "
                    + " | ".join(parts),
                    flush=True,
                )

        if stop_reason:
            if rank == 0:
                (out_dir / "early_stop.json").write_text(json.dumps({
                    "step": step, "reason": stop_reason, "skipped": skipped_steps, "families": reports,
                }, indent=2))
                print(f"[early-stop] step={step} reason={stop_reason}", flush=True)
            break
        if step % args.save_every == 0 or step == args.steps:
            _save_ckpt(step)

    if rank == 0 and args.auto_bench:
        (events / "done").touch()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
