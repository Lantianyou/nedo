"""Multi-physics generalist trainer with DDP coalesced AllReduce and gradient-conflict diagnostics."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch
import torch.distributed as dist

from nedo import profile as _prof
from nedo.checkpoint import CHECKPOINT_SCHEMA_VERSION, adapt_optimizer_state_dict, save_checkpoint
from nedo.checkpoint import build_optimizer_from_config as build_from_config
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

from .config import (
    ALL_FAMILIES,
    GeneralistConfig,
    _parse_iter_budgets,
    _parse_kv_float,
    _parse_kv_int,
    _parse_kv_str,
    _parse_profile_steps,
    dump_generalist_yaml,
    parse_generalist_config,
)
from .family import (
    FamilyAdapter,
    FamilyBuildContext,
    FamilyStats,
    as_family_stats,
    build_family_adapter,
    registered_families,
)
from .health import GRAD_EPS, FamilySignal, UpdateGuard, gradient_norm, rank_consensus, reduce_signals
from .optim import ModelEMA
from .optim import build_optimizers as _build_optimizers
from .optim import cosine_lr as _lr_at
from .optim import parameter_groups as _parameter_groups

if TYPE_CHECKING:
    from nedo.checkpoint import OptimizerNetwork
    from nedo.config import NetworkConfig

__all__ = [
    "ALL_FAMILIES",
    "GeneralistConfig",
    "GradSync",
    "_parse_iter_budgets",
    "_parse_kv_float",
    "_parse_kv_int",
    "_parse_kv_str",
    "_parse_profile_steps",
    "main",
]


@dataclass
class _FamilyRunningStats:
    rho_K: list[float] = field(default_factory=list)
    monotone_rate: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    resets: int = 0
    clip_frac: list[float] = field(default_factory=list)
    dat_refreshes: list[float] = field(default_factory=list)
    disp_err_mm: list[float] = field(default_factory=list)
    body_pen_verts: list[float] = field(default_factory=list)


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


# ---------------------------------------------------------------------------
# Distributed gradient synchronization
# ---------------------------------------------------------------------------


class GradSync:
    """Fault-tolerant coalesced DDP gradient all-reduce with rank consensus and clipping.

    Bad ranks contribute zero gradient rather than aborting the entire cluster step
    (critical at 16-24 GPUs).
    """

    def __init__(self, world_size: int, device: torch.device, *, grad_clip: float = 0.0) -> None:
        self.world_size = int(world_size)
        self.device = device
        self.grad_clip = float(grad_clip)

    @staticmethod
    @torch.no_grad()
    def allreduce_grads(
        params: Sequence[torch.Tensor],
        world_size: int,
        *,
        local_ok: bool = True,
        valid_ranks: int | None = None,
    ) -> None:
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

    def sync_and_clip(
        self,
        params: Sequence[torch.Tensor],
        *,
        local_ok: bool,
        local_norm: float,
        requested_stop: bool,
    ) -> tuple[bool, bool]:
        """Run rank consensus, coalesced all-reduce, and optional clipping.

        Returns ``(global_ok, pruned)``.
        """
        valid_ranks, global_ok, pruned = rank_consensus(
            local_ok, local_norm > GRAD_EPS, requested_stop, self.device,
        )
        if not global_ok:
            return False, pruned
        with _prof.nvtx_range("train.ddp_allreduce"):
            self.allreduce_grads(params, self.world_size, local_ok=local_ok, valid_ranks=valid_ranks)
        if self.grad_clip > 0.0:
            clip_norm = torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            norm = float(clip_norm) if self.world_size > 1 else local_norm
        else:
            norm = gradient_norm(params) if self.world_size > 1 else local_norm
        return math.isfinite(norm) and norm > GRAD_EPS, pruned


_allreduce_grads = GradSync.allreduce_grads


# ---------------------------------------------------------------------------
# Run setup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DistEnv:
    world_size: int
    rank: int
    local_rank: int
    device: torch.device


def _init_distributed() -> _DistEnv:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DistEnv(world_size=world_size, rank=rank, local_rank=local_rank, device=device)


def _prepare_out_dir(out_dir: Path, events: Path, auto_bench: str | None, rank: int) -> None:
    if rank != 0:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if auto_bench:
        events.mkdir(exist_ok=True)
        if (events / "done").exists() or (events / "stop.json").exists() or any(events.glob("*.ready")):
            raise FileExistsError(f"Use a fresh auto-bench run directory: {out_dir}")


def _build_network(args: GeneralistConfig, device: torch.device) -> tuple[NetworkConfig, OptimizerNetwork]:
    """Construct the learned optimizer network from the architecture knobs (kept isolated on purpose)."""
    net_cfg = args.to_network_config()
    network = build_from_config(net_cfg, device, train=True)
    return net_cfg, network


@torch.no_grad()
def _zero_init_new_fine_blocks(network: torch.nn.Module, missing: Sequence[str]) -> None:
    """Warm-starting a deeper model (e.g. depth=2 from depth=1): zero the output projections of newly
    added residual fine blocks so step-0 outputs stay bit-identical."""
    blocks = getattr(network, "blocks", None)
    if not isinstance(blocks, torch.nn.ModuleList):
        return
    for bi, blk in enumerate(blocks):
        if f"blocks.{bi}.projection.weight" not in missing:
            continue
        proj = getattr(blk, "projection", None)
        mlp = getattr(blk, "mlp", None)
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


def _warm_start(network: OptimizerNetwork, args: GeneralistConfig, device: torch.device, rank: int) -> None:
    ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
    sd = ckpt.get("ema_network", ckpt.get("network", ckpt.get("model", ckpt)))
    sd, adapt_notes = adapt_optimizer_state_dict(network, sd)
    missing, unexpected = network.load_state_dict(sd, strict=False)
    _zero_init_new_fine_blocks(network, missing)
    rot_head = getattr(network, "coarse_rot_head", None)
    if args.reset_rot_head_scale and isinstance(rot_head, torch.nn.Linear) and rot_head.bias is not None:
        with torch.no_grad():
            rot_head.bias[6].zero_()
    if rank == 0:
        note_str = f" adapt={adapt_notes}" if adapt_notes else ""
        print(f"[init] loaded {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)}){note_str}", flush=True)


def _maybe_compile(network: OptimizerNetwork, args: GeneralistConfig, device: torch.device, rank: int) -> None:
    if not (args.compile and device.type == "cuda"):
        return
    from nedo.nn import features as _feat_mod
    from nedo.nn import multigrid as _mg_mod

    compiled_pf = torch.compile(_feat_mod.packed_multigrid_node_features, dynamic=True)
    cast(Any, _feat_mod).packed_multigrid_node_features = compiled_pf
    cast(Any, _mg_mod).packed_multigrid_node_features = compiled_pf
    if hasattr(network, "forward_packed"):
        cast(Any, network).forward_packed = torch.compile(cast(Any, network).forward_packed, dynamic=True)
    if rank == 0:
        print("[compile] enabled torch.compile(dynamic=True) on packed features + forward_packed", flush=True)


def _build_adapters(
    args: GeneralistConfig, network: OptimizerNetwork, env: _DistEnv, families: Sequence[str],
) -> dict[str, FamilyAdapter]:
    """Construct every requested family through the registry (each family declares its own factory)."""
    batch_spec = args.parsed_batch_spec()
    pool_spec = args.parsed_pool_spec()
    grad_norm_spec = args.parsed_grad_norm_spec()
    iteration_budgets = args.parsed_iter_budgets()
    data_root = Path(args.data_root) if args.data_root else (Path(__file__).resolve().parents[4] / "datasets")
    order = registered_families()
    adapters: dict[str, FamilyAdapter] = {}
    for f in families:
        ctx = FamilyBuildContext(
            network=network,
            device=env.device,
            cfg=args,
            pool_size=pool_spec[f],
            batch_size=batch_spec[f],
            grad_norm_mode=grad_norm_spec[f],
            seed=args.seed + 1000 * env.rank + 97 * order.index(f),
            data_root=data_root,
            iteration_budgets=iteration_budgets,
        )
        adapters[f] = build_family_adapter(f, ctx)
    return adapters


@dataclass
class _Run:
    """Immutable-per-run training objects shared by the step, logging, and checkpoint helpers."""

    args: GeneralistConfig
    env: _DistEnv
    out_dir: Path
    events: Path
    net_cfg: NetworkConfig
    network: OptimizerNetwork
    ema: ModelEMA | None
    params: list[torch.nn.Parameter]
    n_params: int
    layer_groups: dict[str, list[int]]
    adapters: dict[str, FamilyAdapter]
    optimizers: list[torch.optim.Optimizer]
    grad_sync: GradSync
    families: list[str]
    fam_weights: dict[str, float]
    args_dict: dict[str, Any]
    manifest: RunManifest | None = None

    @property
    def manifest_path(self) -> Path:
        return self.out_dir / "run_manifest.json"


def _setup_run(args: GeneralistConfig, env: _DistEnv) -> _Run:
    out_dir = Path(args.out)
    events = out_dir / "auto_bench"
    torch.manual_seed(args.seed + 1000 * env.rank)
    _prepare_out_dir(out_dir, events, args.auto_bench, env.rank)

    families = args.parsed_families()
    weight_spec = args.parsed_weight_spec()
    w_sum = sum(weight_spec[f] for f in families)
    fam_weights = {f: weight_spec[f] / max(1e-8, w_sum) for f in families}

    net_cfg, network = _build_network(args, env.device)
    if args.init_weights:
        _warm_start(network, args, env.device, env.rank)
    # Broadcast initial weights across DDP ranks so all ranks start bit-identical
    if env.world_size > 1:
        for p_tensor in network.parameters():
            dist.broadcast(p_tensor.data, src=0)
    ema = ModelEMA(network, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    _maybe_compile(network, args, env.device, env.rank)

    params = [p_t for p_t in network.parameters() if p_t.requires_grad]
    layer_groups = _parameter_groups(network)
    adapters = _build_adapters(args, network, env, families)
    optimizers = _build_optimizers(network, lr=args.lr_max)
    grad_sync = GradSync(env.world_size, env.device, grad_clip=args.grad_clip)
    return _Run(
        args=args, env=env, out_dir=out_dir, events=events, net_cfg=net_cfg, network=network, ema=ema,
        params=params, n_params=sum(p_t.numel() for p_t in params), layer_groups=layer_groups,
        adapters=adapters, optimizers=optimizers, grad_sync=grad_sync, families=families,
        fam_weights=fam_weights, args_dict=args.to_args_dict(),
    )


def _write_run_metadata(run: _Run) -> RunManifest:
    args, families, net_cfg = run.args, run.families, run.net_cfg
    cfg_meta = {
        "args": run.args_dict,
        "network_config": net_cfg.__dict__,
        "n_params": run.n_params,
        "world_size": run.env.world_size,
        "families": families,
        "fam_weights": run.fam_weights,
        "auto_bench": args.auto_bench,
        "residual_families": [
            f for f in families
            if getattr(run.adapters[f], "sa_amg_cotrain", False)
            and net_cfg.sa_amg_nn_residual > 0 and net_cfg.krylov_dim > 0
        ],
    }
    (run.out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n")
    dump_generalist_yaml(args, run.out_dir / "config.yaml")
    parent_ckpt = str(args.init_weights) if args.init_weights else None
    parent_sha = sha256_file(parent_ckpt) if (parent_ckpt and Path(parent_ckpt).is_file()) else None
    git_sha, git_dirty = detect_git_state()
    manifest = RunManifest(
        run_id=make_run_id(run.out_dir.name, git_sha),
        run_name=run.out_dir.name,
        run_kind="train_generalist",
        algorithm_id=infer_algorithm_id(net_cfg),
        git_sha=git_sha,
        git_dirty=git_dirty,
        config_hash=canonical_config_hash(cfg_meta),
        network_config=dict(net_cfg.__dict__),
        train_args={k: (str(v) if isinstance(v, Path) else v) for k, v in run.args_dict.items()},
        families=list(families),
        seed=int(args.seed),
        n_params=int(run.n_params),
        parent_checkpoint=parent_ckpt,
        parent_checkpoint_sha256=parent_sha,
        environment=capture_environment(world_size=run.env.world_size),
        artifacts={
            "config": "config.json",
            "config_yaml": "config.yaml",
            "train_log": "train.jsonl",
            "grad_conflict": "grad_conflict.jsonl",
        },
    )
    write_manifest(run.manifest_path, manifest)
    print(
        f"[start] run_id={manifest.run_id} alg={manifest.algorithm_id} families={families} "
        f"world_size={run.env.world_size} params={run.n_params:,} "
        f"width={args.width} cd={args.coarse_depth} hess={args.hessian_features} "
        f"amg={args.coarsen_mode} cskip={args.coarse_skip} eqgrad={args.eq_family_grad} dat_ipc={args.dat_ipc}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def _checkpoint_payload(
    run: _Run,
    step_idx: int,
    network_sd: dict,
    variant: Literal["raw", "ema", "inference"],
    **extra: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "step": step_idx,
        "network": network_sd,
        **extra,
        "config": {"network": run.net_cfg.canonical()},
        "args": run.args_dict,
    }
    if run.manifest is not None:
        payload["lineage"] = run.manifest.make_checkpoint_lineage(step=step_idx, variant=variant).model_dump(mode="json")
    return payload


def _save_checkpoint(run: _Run, step_idx: int) -> None:
    if run.env.rank != 0:
        return
    out_dir, ema = run.out_dir, run.ema
    payload = _checkpoint_payload(run, step_idx, run.network.state_dict(), "raw")
    primary_ckpt_path = out_dir / "weights_latest.pt"
    if ema is not None:
        ema_sd = ema.state_dict()
        payload["ema_network"] = ema_sd
        ema_payload = _checkpoint_payload(run, step_idx, ema_sd, "ema", raw_network=payload["network"])
        save_checkpoint(out_dir / f"weights_ema_{step_idx:06d}.pt", ema_payload)
        primary_ckpt_path = out_dir / "weights_ema_latest.pt"
        save_checkpoint(primary_ckpt_path, ema_payload)
    save_checkpoint(out_dir / f"weights_{step_idx:06d}.pt", payload)
    save_checkpoint(out_dir / "weights_latest.pt", payload)
    if run.manifest is not None:
        run.manifest = run.manifest.model_copy(
            update={
                "latest_step": step_idx,
                "latest_checkpoint": primary_ckpt_path.name,
                "latest_checkpoint_sha256": sha256_file(primary_ckpt_path),
            },
        )
        write_manifest(run.manifest_path, run.manifest)
    if run.args.auto_bench:
        _publish_checkpoint_event(run, step_idx)


def _publish_checkpoint_event(run: _Run, step_idx: int) -> None:
    # Numbered files are immutable. Only publish after the atomic checkpoint renames.
    args = run.args
    prefix = "weights_ema" if run.ema is not None else "weights"
    event = {
        "step": step_idx, "ckpt": f"{prefix}_{step_idx:06d}.pt", "scene": args.screen_scene,
        "k": args.screen_k, "patience": args.screen_patience, "created": time.time(),
    }
    ready = run.events / f"{step_idx:09d}.ready"
    ready.with_suffix(".tmp").write_text(json.dumps(event))
    ready.with_suffix(".tmp").replace(ready)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Family-Parallel DDP & Stratified Scheduling (P1)
# ---------------------------------------------------------------------------

# Sensible initial wall-time priors (ms) before step-1 live telemetry arrives.
_DEFAULT_FAM_MS_PRIOR: dict[str, float] = {
    "hoi_manip": 2000.0,
    "proc_cloth": 1200.0,
    "contact_manip": 700.0,
    "cloth": 600.0,
    "coupled": 250.0,
    "abd": 180.0,
    "rod": 170.0,
    "tet": 170.0,
}


def plan_family_shards(
    families: Sequence[str],
    fam_ms: dict[str, float],
    world_size: int,
) -> list[list[tuple[str, float]]]:
    """Exact cost-balanced LPT bin-packing of families across `world_size` DDP ranks.

    Any heavy family whose cost exceeds ``1.25 * (total_cost / world_size)`` is
    split across ``k = min(world_size, ceil(cost / target))`` distinct ranks with
    equal fraction ``1 / k`` (so per-rank batch is scaled by ``1 / k`` and
    gradient weight by ``(1 / k) * world_size``). Guarantees:
      - ``sum(frac for r in assignments for (ff, frac) in r if ff == f) == 1.0``
      - Each rank receives at least one slice when ``families`` is non-empty.
      - No two slices of the same family land on the same rank.
    """
    w = max(1, int(world_size))
    fams = list(families)
    if w == 1 or not fams:
        return [[(f, 1.0) for f in fams]]

    costs = {f: max(1.0, float(fam_ms.get(f, _DEFAULT_FAM_MS_PRIOR.get(f, 200.0)))) for f in fams}
    total_cost = sum(costs.values())
    target = total_cost / float(w)

    # Expand heavy families into k equal slices (capped at world_size)
    slices: list[tuple[float, str, float]] = []
    for f in fams:
        c = costs[f]
        k = 1
        if c > 1.25 * target and w > 1:
            k = min(w, max(2, int(math.ceil(c / max(target, 1.0)))))
        # Also if fewer families than ranks, split largest families so every rank stays busy
        frac = 1.0 / float(k)
        for _ in range(k):
            slices.append((c * frac, f, frac))

    # If total slices < world_size, split the largest remaining single-slice family
    while len(slices) < w:
        # Pick the family with largest per-slice cost and count < w
        fam_counts: dict[str, int] = {}
        for _, fn, _ in slices:
            fam_counts[fn] = fam_counts.get(fn, 0) + 1
        eligible = [fn for fn in fams if fam_counts.get(fn, 0) < w]
        if not eligible:
            break
        heaviest = max(eligible, key=lambda fn: costs[fn] / max(1, fam_counts.get(fn, 1)))
        new_k = fam_counts.get(heaviest, 1) + 1
        slices = [s for s in slices if s[1] != heaviest]
        frac = 1.0 / float(new_k)
        for _ in range(new_k):
            slices.append((costs[heaviest] * frac, heaviest, frac))

    # LPT bin-packing: assign heaviest slices first to lightest rank not already owning that family
    slices.sort(key=lambda item: (-item[0], item[1]))
    loads = [0.0] * w
    assignments: list[list[tuple[str, float]]] = [[] for _ in range(w)]
    rank_fams: list[set[str]] = [set() for _ in range(w)]

    for slice_cost, f, frac in slices:
        cand_ranks = [r for r in range(w) if f not in rank_fams[r]]
        if not cand_ranks:
            cand_ranks = list(range(w))
        best_r = min(cand_ranks, key=lambda r: (loads[r], len(assignments[r]), r))
        assignments[best_r].append((f, frac))
        rank_fams[best_r].add(f)
        loads[best_r] += slice_cost

    return assignments


def select_stratified_families(
    families: Sequence[str],
    step: int,
    subsample: int,
    seed: int,
) -> list[str]:
    """Deterministic permuted round-robin family selection covering all families every cycle."""
    fams = list(families)
    n = len(fams)
    if subsample <= 0 or subsample >= n:
        return fams
    n_chunks = int(math.ceil(n / float(subsample)))
    zero_step = max(0, int(step) - 1)
    epoch_idx = zero_step // n_chunks
    chunk_idx = zero_step % n_chunks
    rng = np.random.default_rng(int(seed) + 7919 * epoch_idx)
    perm = [fams[int(i)] for i in rng.permutation(n)]
    start = chunk_idx * subsample
    chosen = perm[start : start + subsample]
    if len(chosen) < subsample:
        # Wrap around to keep exactly `subsample` distinct families per step
        for f in perm:
            if f not in chosen:
                chosen.append(f)
                if len(chosen) == subsample:
                    break
    return chosen


@dataclass
class _TrainState:
    running: dict[str, _FamilyRunningStats]
    signals: dict[str, FamilySignal]
    guard: UpdateGuard
    t0: float
    skipped_steps: int = 0
    fam_ms: dict[str, float] = field(default_factory=dict)
    fam_ms_window: dict[str, list[float]] = field(default_factory=dict)
    shard_plan: list[list[tuple[str, float]]] | None = None


@dataclass
class _FamilyGrads:
    """Per-family forward/backward outcome of one step (separate grads only when >1 family)."""

    stats: dict[str, FamilyStats] = field(default_factory=dict)
    grads: dict[str, list[torch.Tensor]] = field(default_factory=dict)
    norms: dict[str, float] = field(default_factory=dict)
    valid_norms: dict[str, float] = field(default_factory=dict)
    ran_families: list[str] = field(default_factory=list)
    any_valid: bool = False
    all_finite: bool = True


def _record_running(r_stat: _FamilyRunningStats, st: FamilyStats) -> None:
    r_stat.rho_K.append(float(st.rho_K))
    r_stat.monotone_rate.append(float(st.monotone_rate))
    r_stat.loss.append(float(st.loss))
    r_stat.resets = int(st.resets)
    if st.disp_err_mm is not None:
        r_stat.disp_err_mm.append(float(st.disp_err_mm))
    if st.clip_frac is not None:
        r_stat.clip_frac.append(float(st.clip_frac))
        r_stat.dat_refreshes.append(float(st["dat_refreshes"]))
        r_stat.body_pen_verts.append(float(st["body_pen_verts"]))


def _family_forward(run: _Run, f: str, step: int, *, batch_frac: float = 1.0) -> tuple[torch.Tensor | None, FamilyStats]:
    adapter_step = step + run.args.horizon_step_offset
    ad_any: Any = run.adapters[f]
    orig_bs: int | None = None
    if batch_frac < 0.999 and hasattr(ad_any, "batch_size"):
        orig_bs = int(ad_any.batch_size)
        ad_any.batch_size = max(1, int(round(orig_bs * batch_frac)))
    try:
        pop_aux = getattr(run.network, "pop_moe_aux_loss", None)
        if callable(pop_aux):
            pop_aux()
        if _prof.ENABLED:
            with _prof.nvtx_range(f"train.fam.{f}.fwd"):
                loss_f, st = ad_any.forward_loss(adapter_step)
        else:
            loss_f, st = ad_any.forward_loss(adapter_step)
        if callable(pop_aux):
            moe_aux = pop_aux()
            if isinstance(moe_aux, torch.Tensor) and loss_f is not None and run.args.moe_aux_weight > 0.0:
                loss_f = loss_f + float(run.args.moe_aux_weight) * moe_aux.to(loss_f.dtype)
    finally:
        if orig_bs is not None:
            ad_any.batch_size = orig_bs
    return loss_f, as_family_stats(st)


def _family_backward(run: _Run, f: str, loss_f: torch.Tensor) -> float:
    if _prof.ENABLED:
        with _prof.nvtx_range(f"train.fam.{f}.bwd"):
            loss_f.backward()
    else:
        loss_f.backward()
    return gradient_norm(run.params)


def _families_forward_backward(
    run: _Run,
    state: _TrainState,
    step: int,
    need_separate_grads: bool,
    *,
    active_slices: Sequence[tuple[str, float]] | None = None,
    weight_scales: dict[str, float] | None = None,
    inplace_accumulate: bool = False,
) -> _FamilyGrads:
    params = run.params
    out = _FamilyGrads()
    slices = list(active_slices) if active_slices is not None else [(f, 1.0) for f in run.families]
    acc_list: list[torch.Tensor] | None = [torch.zeros_like(pt) for pt in params] if inplace_accumulate else None

    for f, frac in slices:
        t_fam = time.perf_counter()
        loss_f, st = _family_forward(run, f, step, batch_frac=frac)
        out.stats[f] = st
        out.ran_families.append(f)
        _record_running(state.running[f], st)

        if loss_f is None or not bool(torch.isfinite(loss_f)):
            if need_separate_grads and not inplace_accumulate:
                out.grads[f] = [torch.zeros_like(pt) for pt in params]
                out.norms[f] = 0.0
            elapsed_ms = (time.perf_counter() - t_fam) * 1000.0
            prev = state.fam_ms.get(f)
            est_full = elapsed_ms / max(frac, 0.1)
            state.fam_ms[f] = est_full if prev is None else (0.7 * prev + 0.3 * est_full)
            state.fam_ms_window.setdefault(f, []).append(elapsed_ms)
            continue

        if need_separate_grads or inplace_accumulate:
            for pt in params:
                pt.grad = None
        if st.zero_residual_jacobian:
            # Count as a valid zero rank, retaining the original reduction denominator.
            del loss_f
            st.backward_bypassed = 1
            norm = 0.0
        else:
            norm = _family_backward(run, f, loss_f)
        elapsed_ms = (time.perf_counter() - t_fam) * 1000.0
        prev = state.fam_ms.get(f)
        est_full = elapsed_ms / max(frac, 0.1)
        state.fam_ms[f] = est_full if prev is None else (0.7 * prev + 0.3 * est_full)
        state.fam_ms_window.setdefault(f, []).append(elapsed_ms)

        if math.isfinite(norm):
            out.valid_norms[f] = norm
            out.any_valid = True
        else:
            out.all_finite = False

        if inplace_accumulate and acc_list is not None:
            sc = float(weight_scales[f]) if weight_scales is not None else run.fam_weights[f]
            if f in out.valid_norms and sc > 0.0:
                g_cur = [pt.grad.detach() if pt.grad is not None else torch.zeros_like(pt) for pt in params]
                torch._foreach_add_(acc_list, g_cur, alpha=sc)
        elif need_separate_grads:
            out.norms[f] = out.valid_norms.get(f, 0.0)
            out.grads[f] = [
                (pt.grad.detach().clone() if f in out.valid_norms and pt.grad is not None else torch.zeros_like(pt))
                for pt in params
            ]

    if inplace_accumulate and acc_list is not None and out.any_valid and out.all_finite:
        for pt, acc in zip(params, acc_list):
            pt.grad = acc
    return out


def _sync_ddp_family_ms(run: _Run, state: _TrainState) -> None:
    """Gather max measured full-batch family wall-time across ranks so all ranks build identical shard plans."""
    if run.env.world_size <= 1 or not dist.is_available() or not dist.is_initialized():
        return
    vec = torch.tensor(
        [float(state.fam_ms.get(f, 0.0)) for f in run.families],
        dtype=torch.float32,
        device=run.env.device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    vals = vec.cpu().tolist()
    for f, v in zip(run.families, vals):
        if v > 0.0:
            state.fam_ms[f] = float(v)


def _sync_ddp_family_norms(run: _Run, fg: _FamilyGrads) -> dict[str, float]:
    """Gather per-family gradient norms across ranks so `eq_family_grad=True` uses exact global mean_norm."""
    if run.env.world_size <= 1 or not dist.is_available() or not dist.is_initialized():
        return fg.norms
    vec = torch.tensor(
        [float(fg.norms.get(f, 0.0)) for f in run.families],
        dtype=torch.float32,
        device=run.env.device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.MAX)
    vals = vec.cpu().tolist()
    return {f: float(v) for f, v in zip(run.families, vals)}


def _combine_family_grads(
    run: _Run,
    fg: _FamilyGrads,
    step: int,
    measure_conflict: bool,
    *,
    weight_scales: dict[str, float] | None = None,
    global_norms: dict[str, float] | None = None,
) -> None:
    ran = fg.ran_families or run.families
    if measure_conflict and run.env.rank == 0 and len(ran) == len(run.families):
        rec = _compute_conflict_record(step, fg.grads, run.layer_groups)
        with open(run.out_dir / "grad_conflict.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    base_weights = weight_scales if weight_scales is not None else run.fam_weights
    # Recombine per-family gradients into p.grad using multi-tensor foreach ops (zero extra syncs)
    if run.args.eq_family_grad:
        norm_src = global_norms if global_norms is not None else fg.norms
        active_norms = [v for v in norm_src.values() if v > GRAD_EPS]
        mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
        scales = {
            f: (base_weights[f] * (mean_norm / fg.norms[f]) if fg.norms.get(f, 0.0) > GRAD_EPS else 0.0)
            for f in ran
        }
    else:
        scales = {f: base_weights[f] for f in ran}

    acc_list = [torch.zeros_like(pt) for pt in run.params]
    for f in ran:
        sc = scales[f]
        if sc > 0.0:
            torch._foreach_add_(acc_list, fg.grads[f], alpha=sc)
    for pt, acc in zip(run.params, acc_list):
        pt.grad = acc


def _apply_update(run: _Run, local_ok: bool, local_norm: float, requested_stop: bool) -> tuple[bool, bool]:
    """Synchronize gradients via ``GradSync`` and apply or discard the optimizer step."""
    global_ok, pruned = run.grad_sync.sync_and_clip(
        run.params, local_ok=local_ok, local_norm=local_norm, requested_stop=requested_stop,
    )
    if global_ok:
        with _prof.nvtx_range("train.opt_step"):
            for opt in run.optimizers:
                opt.step()
            if run.ema is not None:
                run.ema.update(run.network)
    else:
        for opt in run.optimizers:
            opt.zero_grad(set_to_none=True)
    return global_ok, pruned


def _train_step(run: _Run, state: _TrainState, step: int) -> tuple[float, str | None]:
    """One optimizer step over active families. Returns ``(lr, stop_reason)``."""
    args, families = run.args, run.families
    lr = _lr_at(step - 1, args.steps, args.lr_max, args.lr_min, warmup=args.warmup)
    for opt in run.optimizers:
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

    use_ddp_shard = (
        args.family_schedule == "ddp_shard"
        and run.env.world_size > 1
        and len(families) > 1
    )
    use_stratified = (
        args.family_schedule == "stratified"
        and args.family_subsample > 0
        and args.family_subsample < len(families)
    )

    active_slices: list[tuple[str, float]]
    weight_scales: dict[str, float]

    if use_ddp_shard:
        rebal = max(1, int(args.family_rebalance_every))
        if state.shard_plan is None or step == 2 or (step > 2 and step % rebal == 0):
            if step >= 2:
                _sync_ddp_family_ms(run, state)
            state.shard_plan = plan_family_shards(families, state.fam_ms, run.env.world_size)
            if run.env.rank == 0 and (step <= 2 or step % (rebal * 4) == 0):
                plan_desc = " | ".join(
                    f"r{r}:" + ",".join(f"{fn}({fr:.2f})" if fr < 0.999 else fn for fn, fr in sl)
                    for r, sl in enumerate(state.shard_plan)
                )
                print(f"[ddp-shard] step={step} {plan_desc}", flush=True)
        active_slices = state.shard_plan[run.env.rank]
        # Scale by world_size * frac so GradSync's (1/world_size) * sum_r produces exact sum_f w_f * g_f.
        w_mult = float(run.env.world_size)
        weight_scales = {f: run.fam_weights[f] * frac * w_mult for f, frac in active_slices}
    elif use_stratified:
        chosen = select_stratified_families(families, step, args.family_subsample, args.seed + 1000 * run.env.rank)
        active_slices = [(f, 1.0) for f in chosen]
        sub_w = sum(run.fam_weights[f] for f in chosen)
        weight_scales = {f: run.fam_weights[f] / max(1e-8, sub_w) for f in chosen}
    else:
        active_slices = [(f, 1.0) for f in families]
        weight_scales = run.fam_weights

    measure_conflict = (
        (not use_ddp_shard)
        and (len(active_slices) == len(families))
        and (len(families) > 1)
        and (args.conflict_every > 0)
        and (step % args.conflict_every == 0)
    )
    need_separate_grads = len(active_slices) > 1 or use_ddp_shard
    # Zero-copy in-place foreach accumulation whenever per-family gradient dicts aren't needed.
    inplace_acc = need_separate_grads and (not measure_conflict) and (not args.eq_family_grad)

    fg = _families_forward_backward(
        run,
        state,
        step,
        need_separate_grads,
        active_slices=active_slices,
        weight_scales=weight_scales,
        inplace_accumulate=inplace_acc,
    )
    if need_separate_grads and (not inplace_acc) and fg.any_valid and fg.all_finite:
        g_norms = _sync_ddp_family_norms(run, fg) if (use_ddp_shard and args.eq_family_grad) else None
        _combine_family_grads(run, fg, step, measure_conflict, weight_scales=weight_scales, global_norms=g_norms)

    local_norm = gradient_norm(run.params) if need_separate_grads else fg.valid_norms.get(active_slices[0][0], 0.0)
    local_ok = fg.any_valid and fg.all_finite and math.isfinite(local_norm)
    requested = (
        run.env.rank == 0 and args.screen_patience > 0 and step % 5 == 0 and (run.events / "stop.json").exists()
    )
    global_ok, pruned = _apply_update(run, local_ok, local_norm, requested)
    if not global_ok:
        state.skipped_steps += 1

    for f in fg.ran_families:
        contributes = local_ok and global_ok and (not need_separate_grads or run.fam_weights[f] > 0)
        state.signals[f].record(fg.valid_norms.get(f), contributes, fg.stats[f])
    stop_reason = state.guard.observe(global_ok) or ("screen_patience" if pruned else None)
    return lr, stop_reason


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _family_log_record(f: str, r: _FamilyRunningStats, report: dict) -> tuple[dict[str, float | int | None], str]:
    """Summarize and reset one family's running stats. Returns ``(train.jsonl record, console part)``."""
    rho_m = float(np.mean(r.rho_K)) if r.rho_K else 0.0
    mono_m = float(np.mean(r.monotone_rate)) if r.monotone_rate else 0.0
    loss_m = float(np.mean(r.loss)) if r.loss else 0.0
    rec: dict[str, float | int | None] = {
        **report,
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
        rec["clip_frac"] = cf_m
        rec["dat_refreshes"] = dr_m
        rec["body_pen_verts"] = bp_m
        extra_s = f",cf={cf_m:.3f},dr={dr_m:.1f},bp={bp_m:.0f}"
        r.clip_frac.clear()
        r.dat_refreshes.clear()
        r.body_pen_verts.clear()
    if r.disp_err_mm:
        extra_s += f",disp={np.mean(r.disp_err_mm):.2f}mm"
        rec["disp_err_mm"] = float(np.mean(r.disp_err_mm))
        r.disp_err_mm.clear()
    r.rho_K.clear()
    r.monotone_rate.clear()
    r.loss.clear()
    return rec, f"{f}:rho={rho_m:.3f},m={mono_m:.2f},rst={r.resets}{extra_s}"


def _reduce_running_across_ranks(run: _Run, state: _TrainState) -> None:
    """In `ddp_shard`, aggregate per-family running metrics across ranks so rank 0 logs all families."""
    if (
        run.args.family_schedule != "ddp_shard"
        or run.env.world_size <= 1
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return
    rows = []
    for f in run.families:
        r = state.running[f]
        cnt = float(len(r.rho_K))
        rows.append([
            float(sum(r.rho_K)),
            float(sum(r.monotone_rate)),
            float(sum(r.loss)),
            cnt,
            float(r.resets),
        ])
    t = torch.tensor(rows, dtype=torch.float64, device=run.env.device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    if run.env.rank == 0:
        vals = t.cpu().tolist()
        for f, (s_rho, s_mono, s_loss, cnt, s_rst) in zip(run.families, vals):
            r = state.running[f]
            if cnt > 0.0:
                r.rho_K = [s_rho / cnt]
                r.monotone_rate = [s_mono / cnt]
                r.loss = [s_loss / cnt]
            r.resets = int(round(s_rst))
    else:
        for f in run.families:
            r = state.running[f]
            r.rho_K.clear()
            r.monotone_rate.clear()
            r.loss.clear()


def _log_step(run: _Run, state: _TrainState, step: int, lr: float, stop_reason: str | None) -> dict[str, dict]:
    """Reduce family signals across ranks (collective) and, on rank 0, append train.jsonl and print."""
    reports = reduce_signals(state.signals, run.env.device)
    _reduce_running_across_ranks(run, state)
    state.signals = {f: FamilySignal() for f in run.families}
    elapsed = time.perf_counter() - state.t0
    if run.env.rank != 0:
        return reports
    fam_rec: dict[str, dict[str, float | int | None]] = {}
    rec: dict[str, object] = {
        "step": step,
        "lr": lr,
        "seconds": elapsed,
        "world_size": run.env.world_size,
        "skipped": state.skipped_steps,
        "updates": step - state.skipped_steps,
        "stop_reason": stop_reason,
        "families": fam_rec,
    }
    parts = []
    for f in run.families:
        fam_rec[f], part = _family_log_record(f, state.running[f], reports[f])
        ms_vals = state.fam_ms_window.pop(f, [])
        if ms_vals:
            fam_rec[f]["step_ms"] = round(float(np.mean(ms_vals)), 1)
        elif f in state.fam_ms:
            fam_rec[f]["step_ms"] = round(float(state.fam_ms[f]), 1)
        parts.append(part)
    with open(run.out_dir / "train.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(
        f"[step {step:6d}/{run.args.steps}] lr={lr:.2e} t={elapsed:6.1f}s skip={state.skipped_steps} | "
        + " | ".join(parts),
        flush=True,
    )
    return reports


def _write_early_stop(run: _Run, state: _TrainState, step: int, stop_reason: str, reports: dict) -> None:
    if run.env.rank != 0:
        return
    (run.out_dir / "early_stop.json").write_text(json.dumps({
        "step": step, "reason": stop_reason, "skipped": state.skipped_steps, "families": reports,
    }, indent=2))
    print(f"[early-stop] step={step} reason={stop_reason}", flush=True)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def _train_loop(run: _Run) -> None:
    args = run.args
    prof_wait, prof_warmup, prof_active = args.parsed_profile_steps()
    assert args.save_every is not None
    state = _TrainState(
        running={f: _FamilyRunningStats() for f in run.families},
        signals={f: FamilySignal() for f in run.families},
        guard=UpdateGuard(args.max_inactive_steps, max_skipped=args.max_skip_fraction),
        t0=time.perf_counter(),
    )
    with _prof.trace_context(
        args.profile_trace, wait=prof_wait, warmup=prof_warmup, active=prof_active, rank=run.env.rank,
    ) as prof_handle:
        for step in range(1, args.steps + 1):
            _step_cm = _prof.nvtx_range("train.step") if _prof.ENABLED else None
            if _step_cm is not None:
                _step_cm.__enter__()
            try:
                lr, stop_reason = _train_step(run, state, step)
                reports: dict[str, dict] = {}
                if step % args.log_every == 0 or step == 1 or step == args.steps or stop_reason:
                    reports = _log_step(run, state, step, lr, stop_reason)
                if stop_reason:
                    _write_early_stop(run, state, step, stop_reason, reports)
                    break
                if step % args.save_every == 0 or step == args.steps:
                    _save_checkpoint(run, step)
            finally:
                if _step_cm is not None:
                    _step_cm.__exit__(None, None, None)
            prof_handle.step()


def _finish_manifest(run: _Run, status: str) -> None:
    if run.env.rank == 0 and run.manifest is not None:
        run.manifest = run.manifest.model_copy(update={"status": status, "finished_at": utc_now_iso()})
        write_manifest(run.manifest_path, run.manifest)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_generalist_config(argv)
    if args.save_every is None:
        args.save_every = 250 if args.auto_bench == "funnel" else 10000
    args.parsed_iter_budgets()
    args.parsed_profile_steps()
    env = _init_distributed()
    run = _setup_run(args, env)
    if env.rank == 0:
        run.manifest = _write_run_metadata(run)
    try:
        _train_loop(run)
    except Exception:
        _finish_manifest(run, "failed")
        raise
    finally:
        if env.rank == 0 and args.auto_bench:
            (run.events / "done").touch()
    _finish_manifest(run, "completed")
    if env.world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
