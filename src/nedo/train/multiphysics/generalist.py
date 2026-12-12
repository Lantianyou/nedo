"""Multi-physics generalist trainer with DDP coalesced AllReduce and gradient-conflict diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nedo import profile as _prof
from nedo.checkpoint import CHECKPOINT_SCHEMA_VERSION, adapt_optimizer_state_dict, save_checkpoint
from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.config import NetworkConfig
from nedo.manifest import (
    RunManifest,
    canonical_config_hash,
    capture_environment,
    detect_git_state,
    infer_algorithm_id,
    make_run_id,
    sha256_file,
    utc_now_iso,
    write_manifest,
)

from .adapters import (
    ABDFamilyAdapter,
    ClothFamilyAdapter,
    CoupledFamilyAdapter,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
)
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


@dataclass
class _FamilyRunningStats:
    rho_K: list[float] = field(default_factory=list)
    monotone_rate: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    resets: int = 0
    clip_frac: list[float] = field(default_factory=list)
    dat_refreshes: list[float] = field(default_factory=list)
    body_pen_verts: list[float] = field(default_factory=list)


def _parse_profile_steps(spec: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(item.strip()) for item in spec.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("profile-steps must be three comma-separated integers: wait,warmup,active") from exc
    if len(parts) != 3 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0:
        raise argparse.ArgumentTypeError("profile-steps must be wait,warmup,active with wait>=0, warmup>=0, active>0")
    return parts[0], parts[1], parts[2]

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
def _allreduce_grads(params: Sequence[torch.Tensor], world_size: int, *, local_ok: bool = True, valid_ranks: int | None = None):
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


def main():
    p = argparse.ArgumentParser(description="Rung 3 & Rung 4 Unified Multi-Physics Foundation Trainer")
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
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile-trace", type=str, default=None, help="Optional output directory for PyTorch profiler trace and summary.")
    p.add_argument("--profile-steps", type=_parse_profile_steps, default="2,2,4", help="Comma-separated wait,warmup,active steps for --profile-trace.")
    args = p.parse_args()
    iteration_budgets: tuple[int, ...] = args.iter_budgets
    prof_wait, prof_warmup, prof_active = args.profile_steps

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

    net_cfg = NetworkConfig(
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
        equivariant_vec=args.equivariant_vec,
        equiv_rigid_scale=args.equiv_rigid_scale,
        equiv_scale_gap=args.equiv_scale_gap,
    )
    network = build_from_config(net_cfg, device, train=True)

    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd = ckpt.get("ema_network", ckpt.get("network", ckpt.get("model", ckpt)))
        sd, adapt_notes = adapt_optimizer_state_dict(network, sd)
        missing, unexpected = network.load_state_dict(sd, strict=False)
        # If warm-starting a deeper model (e.g. depth=2 from depth=1), zero-init the output
        # projections of newly added residual fine blocks so step-0 outputs stay bit-identical.
        blocks = getattr(network, "blocks", None)
        if isinstance(blocks, torch.nn.ModuleList):
            for bi, blk in enumerate(blocks):
                if f"blocks.{bi}.projection.weight" in missing:
                    proj = getattr(blk, "projection", None)
                    mlp = getattr(blk, "mlp", None)
                    with torch.no_grad():
                        if isinstance(proj, torch.nn.Linear):
                            proj.weight.zero_()
                            if proj.bias is not None:
                                proj.bias.zero_()
                        if isinstance(mlp, torch.nn.Sequential) and len(mlp) > 2:
                            mlp_out = mlp[2]
                            if isinstance(mlp_out, torch.nn.Linear):
                                mlp_out.weight.zero_()
                                if mlp_out.bias is not None:
                                    mlp_out.bias.zero_()
        rot_head = getattr(network, "coarse_rot_head", None)
        if args.reset_rot_head_scale and isinstance(rot_head, torch.nn.Linear) and rot_head.bias is not None:
            with torch.no_grad():
                rot_head.bias[6].zero_()
        if rank == 0:
            note_str = f" adapt={adapt_notes}" if adapt_notes else ""
            print(f"[init] loaded {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)}){note_str}", flush=True)

    # Broadcast initial weights across DDP ranks so all ranks start bit-identical
    if world_size > 1:
        for p_tensor in network.parameters():
            dist.broadcast(p_tensor.data, src=0)

    ema = ModelEMA(network, decay=args.ema_decay) if args.ema_decay > 0.0 else None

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

    manifest_path = out_dir / "run_manifest.json"
    manifest: RunManifest | None = None
    if rank == 0:
        cfg_meta = {
            "args": vars(args),
            "network_config": net_cfg.__dict__,
            "n_params": n_params,
            "world_size": world_size,
            "families": families,
            "fam_weights": fam_weights,
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n")
        parent_ckpt = str(args.init_weights) if args.init_weights else None
        parent_sha = sha256_file(parent_ckpt) if (parent_ckpt and Path(parent_ckpt).is_file()) else None
        git_sha, git_dirty = detect_git_state()
        manifest = RunManifest(
            run_id=make_run_id(out_dir.name, git_sha),
            run_name=out_dir.name,
            run_kind="train_generalist",
            algorithm_id=infer_algorithm_id(net_cfg),
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_hash=canonical_config_hash(cfg_meta),
            network_config=dict(net_cfg.__dict__),
            train_args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            families=list(families),
            seed=int(args.seed),
            n_params=int(n_params),
            parent_checkpoint=parent_ckpt,
            parent_checkpoint_sha256=parent_sha,
            environment=capture_environment(world_size=world_size),
            artifacts={
                "config": "config.json",
                "train_log": "train.jsonl",
                "grad_conflict": "grad_conflict.jsonl",
            },
        )
        write_manifest(manifest_path, manifest)
        print(
            f"[start] run_id={manifest.run_id} alg={manifest.algorithm_id} families={families} "
            f"world_size={world_size} params={n_params:,} "
            f"width={args.width} cd={args.coarse_depth} hess={args.hessian_features} "
            f"amg={args.coarsen_mode} cskip={args.coarse_skip} eqgrad={args.eq_family_grad} dat_ipc={args.dat_ipc}",
            flush=True,
        )

    def _save_ckpt(step_idx: int) -> None:
        nonlocal manifest
        if rank != 0:
            return
        raw_lineage = (
            manifest.make_checkpoint_lineage(step=step_idx, variant="raw").model_dump(mode="json")
            if manifest is not None
            else None
        )
        payload: dict[str, object] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step": step_idx,
            "network": network.state_dict(),
            "config": {"network": net_cfg.__dict__},
            "args": vars(args),
        }
        if raw_lineage is not None:
            payload["lineage"] = raw_lineage
        primary_ckpt_path = out_dir / "weights_latest.pt"
        if ema is not None:
            ema_sd = ema.state_dict()
            payload["ema_network"] = ema_sd
            ema_lineage = (
                manifest.make_checkpoint_lineage(step=step_idx, variant="ema").model_dump(mode="json")
                if manifest is not None
                else None
            )
            ema_payload: dict[str, object] = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "step": step_idx,
                "network": ema_sd,
                "raw_network": payload["network"],
                "config": {"network": net_cfg.__dict__},
                "args": vars(args),
            }
            if ema_lineage is not None:
                ema_payload["lineage"] = ema_lineage
            save_checkpoint(out_dir / f"weights_ema_{step_idx:06d}.pt", ema_payload)
            primary_ckpt_path = out_dir / "weights_ema_latest.pt"
            save_checkpoint(primary_ckpt_path, ema_payload)
        save_checkpoint(out_dir / f"weights_{step_idx:06d}.pt", payload)
        save_checkpoint(out_dir / "weights_latest.pt", payload)
        if manifest is not None:
            manifest = manifest.model_copy(
                update={
                    "latest_step": step_idx,
                    "latest_checkpoint": primary_ckpt_path.name,
                    "latest_checkpoint_sha256": sha256_file(primary_ckpt_path),
                },
            )
            write_manifest(manifest_path, manifest)

    t0 = time.perf_counter()
    log_path = out_dir / "train.jsonl"
    conflict_path = out_dir / "grad_conflict.jsonl"
    running: dict[str, _FamilyRunningStats] = {f: _FamilyRunningStats() for f in families}
    skipped_steps = 0

    try:
        with _prof.trace_context(
            args.profile_trace,
            wait=prof_wait,
            warmup=prof_warmup,
            active=prof_active,
            rank=rank,
        ) as prof_handle:
            for step in range(1, args.steps + 1):
                _step_cm = _prof.nvtx_range("train.step") if _prof.ENABLED else None
                if _step_cm is not None:
                    _step_cm.__enter__()
                try:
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
                    any_valid = False
                    all_grads_finite = True

                    for f in families:
                        if _prof.ENABLED:
                            with _prof.nvtx_range(f"train.fam.{f}.fwd"):
                                loss_f, st = adapters[f].forward_loss(step + args.horizon_step_offset)
                        else:
                            loss_f, st = adapters[f].forward_loss(step + args.horizon_step_offset)
                        r_stat = running[f]
                        r_stat.rho_K.append(float(st["rho_K"]))
                        r_stat.monotone_rate.append(float(st["monotone_rate"]))
                        r_stat.loss.append(float(st["loss"]))
                        r_stat.resets = int(st["resets"])
                        if "clip_frac" in st:
                            r_stat.clip_frac.append(float(st["clip_frac"]))
                            r_stat.dat_refreshes.append(float(st["dat_refreshes"]))
                            r_stat.body_pen_verts.append(float(st["body_pen_verts"]))

                        if loss_f is None or not bool(torch.isfinite(loss_f)):
                            if need_separate_grads:
                                fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                            continue

                        if need_separate_grads:
                            for pt in params:
                                pt.grad = None
                            if _prof.ENABLED:
                                with _prof.nvtx_range(f"train.fam.{f}.bwd"):
                                    loss_f.backward()
                            else:
                                loss_f.backward()
                            fam_ok = all(pt.grad is None or bool(torch.isfinite(pt.grad).all()) for pt in params)
                            if not fam_ok:
                                all_grads_finite = False
                                fam_grads[f] = [torch.zeros_like(pt) for pt in params]
                            else:
                                fam_grads[f] = [
                                    (pt.grad.detach().clone() if pt.grad is not None else torch.zeros_like(pt))
                                    for pt in params
                                ]
                                any_valid = True
                        else:
                            if _prof.ENABLED:
                                with _prof.nvtx_range(f"train.fam.{f}.bwd"):
                                    loss_f.backward()
                            else:
                                loss_f.backward()
                            any_valid = True

                    if need_separate_grads and any_valid and all_grads_finite:
                        if measure_conflict and rank == 0:
                            rec = _compute_conflict_record(step, fam_grads, layer_groups)
                            with open(conflict_path, "a") as fh:
                                fh.write(json.dumps(rec) + "\n")

                        # Recombine per-family gradients into p.grad
                        if args.eq_family_grad:
                            norms = {}
                            for f in families:
                                s = sum(float(g.float().square().sum().item()) for g in fam_grads[f])
                                norms[f] = math.sqrt(max(0.0, s))
                            active_norms = [v for v in norms.values() if v > 1e-12]
                            mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
                            scales = {
                                f: (fam_weights[f] * (mean_norm / norms[f]) if norms[f] > 1e-12 else 0.0)
                                for f in families
                            }
                        else:
                            scales = fam_weights

                        for idx_p, pt in enumerate(params):
                            acc = torch.zeros_like(pt)
                            for f in families:
                                sc = scales[f]
                                if sc > 0.0:
                                    acc.add_(fam_grads[f][idx_p], alpha=sc)
                            pt.grad = acc

                    # Fault-tolerant DDP finiteness sync: bad ranks contribute 0 gradient instead of
                    # aborting the entire cluster step (critical at 16-24 GPUs).
                    local_ok = any_valid and all_grads_finite and all(
                        (pt.grad is None or bool(torch.isfinite(pt.grad).all())) for pt in params
                    )
                    if world_size > 1:
                        ok_t = torch.tensor(1 if local_ok else 0, dtype=torch.int32, device=device)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.SUM)
                        valid_ranks = int(ok_t.item())
                        global_ok = valid_ranks > 0
                    else:
                        valid_ranks = 1 if local_ok else 0
                        global_ok = local_ok

                    if global_ok:
                        if _prof.ENABLED:
                            with _prof.nvtx_range("train.ddp_allreduce"):
                                _allreduce_grads(params, world_size, local_ok=local_ok, valid_ranks=valid_ranks)
                            with _prof.nvtx_range("train.opt_step"):
                                if args.grad_clip > 0.0:
                                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                                for opt in optimizers:
                                    opt.step()
                                if ema is not None:
                                    ema.update(network)
                        else:
                            _allreduce_grads(params, world_size, local_ok=local_ok, valid_ranks=valid_ranks)
                            if args.grad_clip > 0.0:
                                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                            for opt in optimizers:
                                opt.step()
                            if ema is not None:
                                ema.update(network)
                    else:
                        skipped_steps += 1
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)

                    if step % args.log_every == 0 or step == 1:
                        elapsed = time.perf_counter() - t0
                        if rank == 0:
                            rec: dict[str, object] = {
                                "step": step,
                                "lr": lr,
                                "seconds": elapsed,
                                "world_size": world_size,
                                "skipped": skipped_steps,
                                "families": {},
                            }
                            fam_rec: dict[str, dict[str, float | int]] = {}
                            rec["families"] = fam_rec
                            parts = []
                            for f in families:
                                r = running[f]
                                rho_m = float(np.mean(r.rho_K)) if r.rho_K else 0.0
                                mono_m = float(np.mean(r.monotone_rate)) if r.monotone_rate else 0.0
                                loss_m = float(np.mean(r.loss)) if r.loss else 0.0
                                fam_rec[f] = {
                                    "loss": loss_m,
                                    "rho_K": rho_m,
                                    "monotone_rate": mono_m,
                                    "resets": r.resets,
                                }
                                extra_s = ""
                                if r.clip_frac:
                                    cf_m = float(np.mean(r.clip_frac))
                                    dr_m = float(np.mean(r.dat_refreshes))
                                    bp_m = float(np.mean(r.body_pen_verts))
                                    fam_rec[f]["clip_frac"] = cf_m
                                    fam_rec[f]["dat_refreshes"] = dr_m
                                    fam_rec[f]["body_pen_verts"] = bp_m
                                    extra_s = f",cf={cf_m:.3f},dr={dr_m:.1f},bp={bp_m:.0f}"
                                    r.clip_frac.clear()
                                    r.dat_refreshes.clear()
                                    r.body_pen_verts.clear()
                                parts.append(f"{f}:rho={rho_m:.3f},m={mono_m:.2f},rst={r.resets}{extra_s}")
                                r.rho_K.clear()
                                r.monotone_rate.clear()
                                r.loss.clear()
                            with open(log_path, "a") as fh:
                                fh.write(json.dumps(rec) + "\n")
                            print(
                                f"[step {step:6d}/{args.steps}] lr={lr:.2e} t={elapsed:6.1f}s skip={skipped_steps} | "
                                + " | ".join(parts),
                                flush=True,
                            )

                    if step % args.save_every == 0 or step == args.steps:
                        _save_ckpt(step)
                finally:
                    if _step_cm is not None:
                        _step_cm.__exit__(None, None, None)
                prof_handle.step()
    except Exception:
        if rank == 0 and manifest is not None:
            manifest = manifest.model_copy(update={"status": "failed", "finished_at": utc_now_iso()})
            write_manifest(manifest_path, manifest)
        raise

    if rank == 0 and manifest is not None:
        manifest = manifest.model_copy(update={"status": "completed", "finished_at": utc_now_iso()})
        write_manifest(manifest_path, manifest)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
