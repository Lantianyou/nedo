"""Strongly-typed ``tyro`` configuration and YAML preset loader for the generalist trainer.

Replaces the 85-flag raw ``argparse`` parser in ``generalist.py`` while keeping 100%
CLI flag backward compatibility, adding ``--config <preset.yaml>`` + CLI overrides,
strict Pydantic ``NetworkConfig`` validation at parse time, and canonical ``config.yaml``
snapshots for effortless run-to-run diffing.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

import yaml
from pydantic import TypeAdapter

from nedo.config import NetworkConfig
from nedo.knobs import pydantic_fields

from .family import family_specs, registered_families

#: Network the trainer builds when no ``arch`` preset is given (historical ``GeneralistConfig`` defaults).
GENERALIST_BASE_NETWORK: dict[str, Any] = {
    "multigrid": True,
    "width": 128,
    "depth": 1,
    "coarse_depth": 4,
    "coarse_levels": 2,
    "latent_dim": 16,
    "hessian_features": "diag3x3",
    "coarsen_mode": "stiffness_amg",
    "offset_min": -9.0,
    "offset_max": 2.0,
    "coarse_skip": True,
}

#: GeneralistConfig fields that map 1:1 onto ``NetworkConfig`` fields.
ARCH_FIELDS: tuple[str, ...] = (
    "width", "depth", "coarse_depth", "coarse_levels", "latent_dim", "hessian_features", "coarsen_mode",
    "target_coarsen_ratio", "amg_ratio_threshold", "offset_min", "offset_max", "coarse_skip", "interface_features",
    "spectral_film", "secant_momentum", "hessian_frame", "stiff_msg", "rodrigues_coarse", "conserve_momentum",
    "geom_features", "zero_dir_bias", "krylov_dim", "krylov_pre_residual", "krylov_res_encoder", "sa_amg_nn_residual",
    "coarse_attn", "physics_moe", "net_bf16",
)

ALL_FAMILIES: tuple[str, ...] = registered_families()
"""Built-in families in canonical (registration) order; the index sets each family's seed offset."""

DEFAULT_BATCH_SPEC: dict[str, int] = {spec.name: spec.default_batch for spec in family_specs()}
DEFAULT_POOL_SPEC: dict[str, int] = {spec.name: spec.default_pool for spec in family_specs()}
DEFAULT_WEIGHT_SPEC: dict[str, float] = {spec.name: spec.default_weight for spec in family_specs()}

_SPEC_FIELDS: tuple[str, ...] = ("batch_spec", "pool_spec", "weight_spec", "family_grad_norm_spec")

LossMode = Literal["global", "precond_h025", "precond_h050", "precond_3x3_h025", "precond_3x3_h050"]


def _parse_profile_steps(spec: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(item.strip()) for item in spec.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "profile-steps must be three comma-separated integers: wait,warmup,active"
        ) from exc
    if len(parts) != 3 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0:
        raise argparse.ArgumentTypeError(
            "profile-steps must be wait,warmup,active with wait>=0, warmup>=0, active>0"
        )
    return parts[0], parts[1], parts[2]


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


# ---------------------------------------------------------------------------
# Per-family option groups
# ---------------------------------------------------------------------------
# The flat ``GeneralistConfig`` fields stay the single serialized source of truth (CLI flags, YAML
# presets, ``config.yaml`` snapshots, manifests and config hashes are unchanged). Each family's
# knobs are additionally exposed as one typed, frozen group (``cfg.cloth``, ``cfg.tet``, ...) that
# also owns the translation into adapter constructor kwargs, and YAML presets may write a group as
# a nested mapping (``cloth: {dat_gamma: 0.5}``) which is flattened on load.


@dataclass(frozen=True)
class ClothOptions:
    """Garment-on-body cloth (``ClothFamilyAdapter``)."""

    FAMILY: ClassVar[str] = "cloth"
    _FLAT_KEYS: ClassVar[dict[str, str]] = {
        "dat_ipc": "dat_ipc",
        "clean_init": "clean_cloth_init",
        "contact_ramp_steps": "contact_ramp_steps",
        "wide_material": "wide_cloth_material",
        "multi_dt": "multi_dt_cloth",
    }
    dat_ipc: bool
    contact_model: Literal["", "cubic", "ipc_cloth", "ipc"]
    dat: Literal["auto", "true", "false"]
    dat_ste: Literal["auto", "tangent", "detach", "ste"]
    dat_unproj_weight: float
    dat_waste_weight: float
    dat_gamma: float
    contact_stiffness: float
    loss_mode: LossMode
    krylov_cotrain: bool
    bptt_unroll: bool
    clean_init: bool
    contact_ramp_steps: int
    wide_material: bool
    multi_dt: bool

    def adapter_kwargs(self) -> dict[str, Any]:
        """Resolve CLI sentinels (``auto`` / negative = adapter default) into adapter kwargs."""
        return {
            "wide_material": self.wide_material,
            "multi_dt": self.multi_dt,
            "dat_ipc": self.dat_ipc,
            "contact_model": self.contact_model or None,
            "cloth_dat": None if self.dat == "auto" else (self.dat == "true"),
            "dat_ste_mode": None if self.dat_ste == "auto" else self.dat_ste,
            "dat_unproj_weight": None if self.dat_unproj_weight < 0.0 else float(self.dat_unproj_weight),
            "dat_waste_weight": self.dat_waste_weight,
            "dat_gamma": None if self.dat_gamma <= 0.0 else float(self.dat_gamma),
            "cloth_contact_stiffness": None if self.contact_stiffness < 0.0 else float(self.contact_stiffness),
            "loss_mode": self.loss_mode,
            "krylov_cotrain": self.krylov_cotrain,
            "bptt_unroll": self.bptt_unroll,
            "contact_ramp_steps": self.contact_ramp_steps,
            "clean_cloth_init": self.clean_init,
        }


@dataclass(frozen=True)
class ProcClothOptions:
    """Procedural multi-layer / stitched / buckling cloth (``ProcClothFamilyAdapter``)."""

    FAMILY: ClassVar[str] = "proc_cloth"
    min_verts: int
    max_verts: int
    buckling_prob: float
    prebuckled_prob: float
    loss_mode: LossMode
    bptt_unroll: bool
    cold_reset_prob: float

    def adapter_kwargs(self) -> dict[str, Any]:
        return {
            "vert_range": (self.min_verts, self.max_verts),
            "max_verts_mesh": self.max_verts,
            "buckling_prob": self.buckling_prob,
            "prebuckled_prob": self.prebuckled_prob,
            "loss_mode": self.loss_mode,
            "bptt_unroll": self.bptt_unroll,
            "cold_reset_prob": self.cold_reset_prob,
        }


@dataclass(frozen=True)
class TetOptions:
    """Heterogeneous volumetric FEM (``TetFamilyAdapter``)."""

    FAMILY: ClassVar[str] = "tet"
    max_hetero_ratio: float
    loss_mode: Literal["global", "precond_h025", "precond_h050"]
    bptt_unroll: bool

    def adapter_kwargs(self) -> dict[str, Any]:
        return {"max_hetero_ratio": self.max_hetero_ratio, "loss_mode": self.loss_mode, "bptt_unroll": self.bptt_unroll}


@dataclass(frozen=True)
class CoupledOptions:
    """Coupled multi-physics (``CoupledFamilyAdapter``). Its BPTT flag is the legacy global ``bptt_unroll``."""

    FAMILY: ClassVar[str] = "coupled"
    _FLAT_KEYS: ClassVar[dict[str, str]] = {"bptt_unroll": "bptt_unroll"}
    loss_mode: Literal["global", "subdomain", "precond_h025", "precond_h050"]
    bptt_unroll: bool
    stiff_max: float
    k_max: float
    mag_weight: bool

    def adapter_kwargs(self) -> dict[str, Any]:
        return {
            "loss_mode": self.loss_mode,
            "bptt_unroll": self.bptt_unroll,
            "stiffness_max": self.stiff_max,
            "coupling_max": self.k_max,
            "mag_weight": self.mag_weight,
        }


@dataclass(frozen=True)
class ContactManipOptions:
    """Bilateral contact-friction cloth manipulation (``ContactManipFamilyAdapter``)."""

    FAMILY: ClassVar[str] = "contact_manip"
    loss_mode: LossMode
    unproj_weight: float
    waste_weight: float
    dat_gamma: float
    krylov_cotrain: bool
    bptt_unroll: bool
    mag_weight: bool
    overshoot_weight: float
    cold_reset_prob: float
    regime_probs: str

    def adapter_kwargs(self) -> dict[str, Any]:
        cm_probs: tuple[float, float, float, float] | None = None
        if self.regime_probs.strip():
            parts = [float(tok.strip()) for tok in self.regime_probs.split(",") if tok.strip()]
            if len(parts) != 4:
                raise ValueError(
                    f"contact_manip_regime_probs must have 4 values, got {self.regime_probs!r}"
                )
            cm_probs = (parts[0], parts[1], parts[2], parts[3])
        return {
            "loss_mode": self.loss_mode,
            "dat_unproj_weight": self.unproj_weight,
            "dat_waste_weight": self.waste_weight,
            "dat_gamma": self.dat_gamma,
            "krylov_cotrain": self.krylov_cotrain,
            "bptt_unroll": self.bptt_unroll,
            "mag_weight": self.mag_weight,
            "overshoot_weight": self.overshoot_weight,
            "cold_reset_prob": self.cold_reset_prob,
            "regime_probs": cm_probs,
        }


@dataclass(frozen=True)
class HOIManipOptions:
    """Rigid-deformable HOI manipulation (``HOIManipFamilyAdapter``)."""

    FAMILY: ClassVar[str] = "hoi_manip"
    loss_mode: LossMode
    unproj_weight: float
    waste_weight: float
    dat_gamma: float
    rigid_dat: bool
    krylov_cotrain: bool
    dynamic_contact_amg: bool
    bptt_unroll: bool

    def adapter_kwargs(self) -> dict[str, Any]:
        return {
            "loss_mode": self.loss_mode,
            "dat_unproj_weight": self.unproj_weight,
            "dat_waste_weight": self.waste_weight,
            "dat_gamma": self.dat_gamma,
            "use_rigid_dat": self.rigid_dat,
            "krylov_cotrain": self.krylov_cotrain,
            "use_dynamic_contact_amg": self.dynamic_contact_amg,
            "bptt_unroll": self.bptt_unroll,
        }


_G = TypeVar("_G", ClothOptions, ProcClothOptions, TetOptions, CoupledOptions, ContactManipOptions, HOIManipOptions)
FamilyOptions = ClothOptions | ProcClothOptions | TetOptions | CoupledOptions | ContactManipOptions | HOIManipOptions
FAMILY_OPTION_GROUPS: dict[str, type[FamilyOptions]] = {
    cls.FAMILY: cls
    for cls in (ClothOptions, ProcClothOptions, TetOptions, CoupledOptions, ContactManipOptions, HOIManipOptions)
}
"""Families with dedicated knobs (rod and abd only use the shared ones)."""


def family_option_keys(group: type[FamilyOptions]) -> dict[str, str]:
    """Map each group field to its flat ``GeneralistConfig`` key."""
    overrides: Mapping[str, str] = getattr(group, "_FLAT_KEYS", {})
    return {f.name: overrides.get(f.name, f"{group.FAMILY}_{f.name}") for f in fields(group)}


@dataclass
class GeneralistConfig:
    """Typed CLI & YAML configuration for the Rung 3 / Rung 4 Unified Multi-Physics Foundation Trainer."""

    # Preset & I/O
    out: str = ""
    """Output directory for checkpoints, config snapshot, train.jsonl, and run_manifest.json."""
    config: str | None = None
    """Optional YAML preset path; any explicit CLI flags override fields loaded from this file."""

    # Family composition & data
    families: str = "cloth,tet,rod,abd"
    """Comma-separated physics families to train on (subset of cloth,proc_cloth,tet,rod,abd,coupled)."""
    batch_spec: str = "cloth=4,tet=4,rod=2,abd=2"
    """Per-family batch size specification (key=int comma list); YAML may also give a family -> value mapping."""
    pool_spec: str = "cloth=16,tet=24,rod=16,abd=16"
    """Per-family episode pool size specification (key=int comma list); YAML may also give a family -> value mapping."""
    weight_spec: str = "cloth=1.0,tet=1.0,rod=1.0,abd=1.0"
    """Per-family loss/gradient weight specification (key=float comma list); YAML may also give a family -> value mapping."""
    family_grad_norm_spec: str = ""
    """Optional per-family grad_norm_mode override (e.g. cloth=asinh,tet=l2,rod=l2,abd=l2).
    When --dat-ipc is set and this is empty, cloth uses asinh while smooth families stay on --grad-norm-mode."""
    max_verts_per_family: int = 0
    """Optional per-family total vertex budget per batch (0 = unlimited; e.g. 16384 for 24GB 4090s)."""
    proc_cloth_min_verts: int = 150
    proc_cloth_max_verts: int = 2000
    proc_cloth_buckling_prob: float = 0.0
    """Probability of drawing an SO(3)-equivariant progressive in-plane buckling episode in ProcClothFamilyAdapter."""
    proc_cloth_prebuckled_prob: float = 0.45
    """Fraction of procedural buckling episodes initialized directly on the curved post-buckling manifold."""
    proc_cloth_loss_mode: LossMode = "global"
    """Optional isotropic or anisotropic 3x3 Hessian-diagonal loss preconditioning in ProcClothFamilyAdapter."""
    proc_cloth_bptt_unroll: bool = False
    """Enable balanced local + terminal telescoping BPTT unroll in ProcClothFamilyAdapter."""
    proc_cloth_cold_reset_prob: float = 0.0
    """Probability of resetting History to cold-start zeros at frame boundaries in ProcClothFamilyAdapter."""
    data_root: str = ""
    wide_cloth_material: bool = True
    multi_dt_cloth: bool = True

    # Cloth contact / DAT-IPC
    dat_ipc: bool = False
    """Enable Stage 4B DAT-in-the-loop + IPC cloth barrier."""
    cloth_contact_model: Literal["", "cubic", "ipc_cloth", "ipc"] = ""
    cloth_dat: Literal["auto", "true", "false"] = "auto"
    cloth_dat_ste: Literal["auto", "tangent", "detach", "ste"] = "auto"
    cloth_dat_unproj_weight: float = -1.0
    cloth_dat_waste_weight: float = 0.0
    """Normalized DAT clipping waste penalty weight in ClothFamilyAdapter (0 = disabled)."""
    cloth_dat_gamma: float = -1.0
    """Optional DAT gamma override for ClothFamilyAdapter (<=0 keeps default 0.5)."""
    cloth_contact_stiffness: float = -1.0
    cloth_loss_mode: LossMode = "global"
    """Optional isotropic or anisotropic 3x3 Hessian-diagonal loss preconditioning in ClothFamilyAdapter."""
    cloth_krylov_cotrain: bool = False
    """Enable in-loop differentiable Galerkin Neural Krylov + contact trust-cap co-training in ClothFamilyAdapter."""
    cloth_bptt_unroll: bool = False
    """Enable balanced local + terminal telescoping BPTT through DAT STE in ClothFamilyAdapter."""
    clean_cloth_init: bool = False
    """Relax & audit garment initial positions so iter-0 enters with zero body/self penetration."""
    contact_ramp_steps: int = 10000

    # Procedural bilateral contact-friction & cloth manipulation curriculum
    contact_manip_loss_mode: LossMode = "precond_3x3_h025"
    """Hessian loss preconditioning mode for ContactManipFamilyAdapter."""
    contact_manip_unproj_weight: float = 0.20
    """Unprojected pre-DAT energy loss weight in ContactManipFamilyAdapter."""
    contact_manip_waste_weight: float = 0.15
    """Normalized DAT clipping waste penalty weight in ContactManipFamilyAdapter."""
    contact_manip_dat_gamma: float = 0.85
    """DAT clearance truncation factor in ContactManipFamilyAdapter."""
    contact_manip_krylov_cotrain: bool = True
    """Enable in-loop differentiable Galerkin Neural Krylov co-training in ContactManipFamilyAdapter."""
    contact_manip_bptt_unroll: bool = True
    """Enable balanced local + terminal telescoping BPTT in ContactManipFamilyAdapter."""
    contact_manip_mag_weight: bool = False
    """Weight contact_manip episodes by log1p(||H^{-alpha} g_k|| / ||H^{-alpha} g_0||) to focus on stalled frames."""
    contact_manip_overshoot_weight: float = 0.0
    """Extra detached weight 1 + w*log1p(rel_energy_increase) applied only when after > e_prev (0 = disabled)."""
    contact_manip_cold_reset_prob: float = 0.0
    """Probability of resetting History to cold-start zeros at frame boundaries (trains Protocol-A cold starts)."""
    contact_manip_regime_probs: str = ""
    """Optional comma-separated 4-tuple of regime sampling probabilities (stick_slip,pinch_lift,slot_insert,shear_slide)."""

    # Procedural HOI dynamic rigid-deformable contact + joint-limit/PD servo curriculum
    hoi_manip_loss_mode: LossMode = "precond_3x3_h025"
    """Anisotropic 3x3 Hessian loss preconditioning mode for HOIManipFamilyAdapter."""
    hoi_manip_unproj_weight: float = 0.15
    """Unprojected pre-DAT energy loss weight in HOIManipFamilyAdapter."""
    hoi_manip_waste_weight: float = 0.08
    """Normalized DAT clipping waste penalty weight in HOIManipFamilyAdapter."""
    hoi_manip_dat_gamma: float = 0.85
    """Rigid-consistent DAT clearance truncation factor in HOIManipFamilyAdapter."""
    hoi_manip_rigid_dat: bool = True
    """Enable anti-rotational-lock RigidConsistentDAT projection in HOIManipFamilyAdapter."""
    hoi_manip_krylov_cotrain: bool = False
    """Enable in-loop differentiable Galerkin Neural Krylov co-training in HOIManipFamilyAdapter."""
    hoi_manip_dynamic_contact_amg: bool = False
    """Enable live DynamicContactPack + DynamicContactSAAMG training-inference parity in HOIManipFamilyAdapter."""
    hoi_manip_bptt_unroll: bool = True
    """Enable balanced local + terminal telescoping BPTT in HOIManipFamilyAdapter."""

    # Tet & DDP sync
    tet_max_hetero_ratio: float = 10000.0
    """Upper bound of TetCurriculumSampler stiffness_ratio_range."""
    tet_loss_mode: Literal["global", "precond_h025", "precond_h050"] = "global"
    """Optional rest-Hessian diagonal preconditioning for heterogeneous Tet backward loss."""
    tet_bptt_unroll: bool = False
    """Enable balanced local + terminal telescoping BPTT in TetFamilyAdapter."""
    sync_k_steps: bool = True
    """Broadcast rank-0 unroll k_steps across DDP ranks to reduce barrier wait."""

    # Coupled multi-physics
    coupled_loss_mode: Literal["global", "subdomain", "precond_h025", "precond_h050"] = "global"
    """Coupled backward loss balancing; subdomain information is never exposed to the network."""
    reset_rot_head_scale: bool = False
    """Reset coarse_rot_head.bias[6] to 0.0 (s_rigid=+2.0) after loading --init-weights."""
    bptt_unroll: bool = False
    """Keep telescoping candidate sum attached across unroll steps in CoupledFamilyAdapter (multi-step variational BPTT)."""
    coupled_stiff_max: float = 1e5
    """Upper bound of coupled stiffness_span_range."""
    coupled_k_max: float = 1e6
    """Upper bound of coupled coupling_stiffness_range."""
    coupled_mag_weight: bool = False
    """Weight coupled episode losses by log(1 + ||g_k||/||g_0||) to penalize k=0 blowups and terminal gradient spikes."""

    # Architecture: a named preset (``nedo.arch.ARCH_PRESETS``) plus explicit overrides.  ``None`` = inherit from the
    # preset (or, without a preset, from ``GENERALIST_BASE_NETWORK``: the historical Foundation V2 trainer defaults).
    # All defaults and cross-field rules live in ``nedo.config.NetworkConfig``.
    arch: str | None = None
    """Named architecture preset, e.g. foundation_v2 or frontier_v3; explicit architecture flags override it."""
    width: int | None = None
    depth: int | None = None
    coarse_depth: int | None = None
    coarse_levels: int | None = None
    latent_dim: int | None = None
    hessian_features: Literal["none", "scalar", "diag3x3"] | None = None
    coarsen_mode: Literal[
        "fixed",
        "adaptive_ratio",
        "stiffness_amg",
        "stiffness_clique_amg",
        "stiffness_twin_amg",
    ] | None = None
    target_coarsen_ratio: float | None = None
    amg_ratio_threshold: float | None = None
    offset_min: float | None = None
    offset_max: float | None = None
    coarse_skip: bool | None = None
    interface_features: bool | None = None
    spectral_film: bool | None = None
    secant_momentum: bool | None = None
    hessian_frame: bool | None = None
    stiff_msg: bool | None = None
    rodrigues_coarse: bool | None = None
    conserve_momentum: bool | None = None
    geom_features: bool | None = None
    zero_dir_bias: bool | None = None
    krylov_dim: int | None = None
    krylov_pre_residual: bool | None = None
    krylov_res_encoder: bool | None = None
    sa_amg_nn_residual: float | None = None
    """Weight of the neural soft-mode correction in SA-AMG (solver knob; see ``nedo.config.NetworkConfig``)."""
    coarse_attn: bool | None = None
    """Experimental: Pre-LN global multi-head self-attention on coarsest aggregates."""
    physics_moe: bool | None = None
    """Experimental: Sparse Top-2 of 8 MoE FFN routed strictly by dimensionless local physical invariants."""
    net_bf16: bool | None = None
    """Experimental: Run neural core under CUDA BF16 autocast while keeping physics/Hessian/AMG in FP32/FP64."""
    moe_aux_weight: float = 0.01
    """Load-balancing auxiliary loss weight when ``physics_moe=True``."""
    sa_amg_cotrain: bool = False
    """Enable differentiable SA-AMG co-training on proc_cloth."""
    compile: bool = False
    """Compile packed feature extraction and the multigrid forward pass."""

    # Optimization & logging knobs
    steps: int = 40000
    unroll_steps: int = 4
    iter_budgets: str = "10,15,25"
    """Comma-separated positive per-frame iteration budgets sampled for each episode."""
    grad_norm_mode: Literal["l2", "asinh"] = "l2"
    grad_asinh_scale: float = 1.0
    eq_family_grad: bool = False
    """Equalize L2 norm of per-family gradients before sum."""
    family_schedule: Literal["all", "ddp_shard", "stratified"] = "all"
    """Multi-family scheduling mode: 'all' (every family on every rank), 'ddp_shard' (exact cost-balanced family-parallel DDP across ranks), or 'stratified' (round-robin subset of `family_subsample` families per step)."""
    family_subsample: int = 0
    """Number of families per step when `family_schedule='stratified'` (0 = all families)."""
    family_rebalance_every: int = 25
    """Steps between dynamic online LPT rebalancing of family shards in `family_schedule='ddp_shard'`."""
    hoi_joint_pack_refresh: int = 2
    """Refresh interval (in unroll sub-steps) for ABD joint SA-AMG preconditioner packs in `hoi_manip` (1 = every sub-step)."""
    lr_max: float = 1e-4
    lr_min: float = 1e-6
    warmup: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    """EMA decay (<= 0 disables EMA)."""
    horizon_step_offset: int = 0
    """Step offset added when querying adapter horizon/contact schedules."""
    init_weights: str = ""
    log_every: int = 200
    conflict_every: int = 1000
    save_every: int | None = None
    """Checkpoint interval, default 250 with funnel and 10000 otherwise."""
    max_inactive_steps: int = 32
    """Stop after this many global no-update steps in a row. Zero disables."""
    max_skip_fraction: float = 0.9
    """Threshold for skipped updates over the last 100 steps. Zero disables."""
    screen_scene: str = "extreme_stiff_1e8_coupled"
    screen_k: int = 30
    screen_patience: int = 0
    """Stop after N consecutive confirmed screen failures. Zero keeps training."""
    auto_bench: Literal["funnel", "fast", "standard"] | None = None
    """Checkpoint event mode set by the cluster launcher."""
    seed: int = 42
    profile_trace: str | None = None
    """Optional output directory for PyTorch profiler trace and summary."""
    profile_steps: str = "2,2,4"
    """Comma-separated wait,warmup,active steps for --profile-trace."""

    def network_overrides(self) -> dict[str, Any]:
        """Architecture fields set explicitly (YAML / CLI) on top of the preset."""
        return {name: getattr(self, name) for name in ARCH_FIELDS if getattr(self, name) is not None}

    def to_network_config(self) -> NetworkConfig:
        """Resolve preset + explicit overrides into a validated ``NetworkConfig``."""
        if self.arch:
            from nedo.arch import network_from_preset

            return network_from_preset(self.arch, **self.network_overrides())
        return NetworkConfig(**{**GENERALIST_BASE_NETWORK, **self.network_overrides()})

    def resolve_arch(self) -> GeneralistConfig:
        """Fill every unset architecture field with its resolved value (in place) and return ``self``.

        Called after parsing so that downstream code and ``config.yaml`` snapshots see concrete values; reloading a
        snapshot (explicit fields override the preset) reproduces the identical network.
        """
        net = self.to_network_config()
        for name in ARCH_FIELDS:
            if getattr(self, name) is None:
                setattr(self, name, getattr(net, name))
        return self

    def __post_init__(self) -> None:
        # Per-family spec mappings (e.g. from Python or YAML) are canonicalized to the legacy string.
        for key in _SPEC_FIELDS:
            val = getattr(self, key)
            if isinstance(val, Mapping):
                setattr(self, key, _spec_to_str(key, val))

    def parsed_families(self) -> list[str]:
        fams = [f.strip() for f in self.families.split(",") if f.strip()]
        if not fams:
            raise ValueError("families must contain at least one physics family")
        known = registered_families()
        for f in fams:
            if f not in known:
                raise ValueError(f"Unknown family {f!r}, expected subset of {known}")
        return fams

    def parsed_iter_budgets(self) -> tuple[int, ...]:
        return _parse_iter_budgets(self.iter_budgets)

    def parsed_profile_steps(self) -> tuple[int, int, int]:
        return _parse_profile_steps(self.profile_steps)

    def parsed_batch_spec(self) -> dict[str, int]:
        return _parse_kv_int(self.batch_spec, {s.name: s.default_batch for s in family_specs()})

    def parsed_pool_spec(self) -> dict[str, int]:
        return _parse_kv_int(self.pool_spec, {s.name: s.default_pool for s in family_specs()})

    def parsed_weight_spec(self) -> dict[str, float]:
        return _parse_kv_float(self.weight_spec, {s.name: s.default_weight for s in family_specs()})

    def parsed_grad_norm_spec(self) -> dict[str, str]:
        default_gn: dict[str, str] = {f: self.grad_norm_mode for f in registered_families()}
        if self.dat_ipc and not self.family_grad_norm_spec:
            # Stage 4B rule: tight-contact cloth uses asinh, while smooth elasticity families remain on l2
            # to prevent Rod/Tet regression during contact polish.
            default_gn["cloth"] = "asinh"
        spec = _parse_kv_str(self.family_grad_norm_spec, default_gn)
        for f, mode in spec.items():
            if mode not in ("l2", "asinh"):
                raise ValueError(f"Unknown grad_norm_mode {mode!r} for family {f!r}")
        return spec

    # -- Per-family option groups (typed views over the flat fields) ---------------------------
    def family_options(self, family: str) -> FamilyOptions | None:
        """The typed option group of ``family`` (``None`` for families with only shared knobs)."""
        group = FAMILY_OPTION_GROUPS.get(family)
        if group is None:
            return None
        return group(**{name: getattr(self, flat) for name, flat in family_option_keys(group).items()})

    def _group(self, group: type[_G]) -> _G:
        return group(**{name: getattr(self, flat) for name, flat in family_option_keys(group).items()})

    @property
    def cloth(self) -> ClothOptions:
        return self._group(ClothOptions)

    @property
    def proc_cloth(self) -> ProcClothOptions:
        return self._group(ProcClothOptions)

    @property
    def tet(self) -> TetOptions:
        return self._group(TetOptions)

    @property
    def coupled(self) -> CoupledOptions:
        return self._group(CoupledOptions)

    @property
    def contact_manip(self) -> ContactManipOptions:
        return self._group(ContactManipOptions)

    @property
    def hoi_manip(self) -> HOIManipOptions:
        return self._group(HOIManipOptions)

    def to_args_dict(self) -> dict[str, Any]:
        """Serialize to a canonical, JSON/YAML-safe dictionary."""
        return asdict(self)

    def validate(self, *, require_out: bool = True) -> NetworkConfig:
        """Validate all runtime invariants and return the validated ``NetworkConfig``."""
        if require_out and not self.out.strip():
            raise ValueError("--out is required (pass via CLI or YAML preset)")
        if (self.save_every is not None and self.save_every < 1) or min(self.log_every, self.screen_k) < 1:
            raise ValueError("Checkpoint, log intervals and screen K must be positive")
        if min(self.max_inactive_steps, self.screen_patience) < 0 or not 0 <= self.max_skip_fraction <= 1:
            raise ValueError("Patience must be nonnegative and max_skip_fraction must be in [0, 1]")
        if self.screen_patience and self.auto_bench != "funnel" and require_out:
            raise ValueError("--screen-patience requires the cluster funnel")
        if self.auto_bench == "funnel":
            from nedo.bench_v2.unified import PROFILES

            if self.screen_scene not in PROFILES["all"]["scenes"]:
                raise ValueError(f"Unknown screen scene {self.screen_scene}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.unroll_steps < 1:
            raise ValueError(f"unroll_steps must be >= 1, got {self.unroll_steps}")
        self.parsed_families()
        self.parsed_iter_budgets()
        self.parsed_profile_steps()
        self.parsed_batch_spec()
        self.parsed_pool_spec()
        self.parsed_weight_spec()
        self.parsed_grad_norm_spec()
        net = self.to_network_config()
        self.resolve_arch()
        return net


_VALID_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(GeneralistConfig))
_ARCH_FIELD_IS_BOOL: dict[str, bool] = {
    name: pydantic_fields(NetworkConfig)[name].annotation is bool for name in ARCH_FIELDS
}
_GENERALIST_ADAPTER: TypeAdapter[GeneralistConfig] = TypeAdapter(GeneralistConfig)


def _spec_to_str(key: str, spec: Mapping[Any, Any]) -> str:
    """Canonicalize a per-family spec mapping (``{cloth: 4}``) to the legacy ``cloth=4`` string."""
    parts = []
    for fam, val in spec.items():
        if not isinstance(fam, str) or isinstance(val, (Mapping, list, tuple)) or val is None:
            raise ValueError(f"{key} mapping must be family -> scalar, got {fam!r}: {val!r}")
        parts.append(f"{fam}={val}")
    return ",".join(parts)


def normalize_generalist_mapping(raw: Mapping[str, Any], *, source: object = "<mapping>") -> dict[str, Any]:
    """Flatten nested per-family groups and mapping-valued specs into flat ``GeneralistConfig`` keys.

    Accepted on top of the canonical flat layout (which is what snapshots are written in):
      * ``batch_spec`` / ``pool_spec`` / ``weight_spec`` / ``family_grad_norm_spec`` as mappings;
      * ``iter_budgets`` / ``profile_steps`` / ``contact_manip_regime_probs`` as lists;
      * a per-family group as a nested mapping, e.g. ``contact_manip: {loss_mode: precond_3x3_h050}``.
    A nested group key that conflicts with an explicit flat key is rejected.
    """
    normalized = dict(raw)
    for family, group in FAMILY_OPTION_GROUPS.items():
        nested = normalized.get(family)
        if nested is None or family in _VALID_FIELD_NAMES:
            continue
        if not isinstance(nested, Mapping):
            raise ValueError(f"{family!r} in {source} must be a mapping of {family} options")
        normalized.pop(family)
        keys = family_option_keys(group)
        unknown = sorted(set(nested) - set(keys))
        if unknown:
            raise ValueError(f"Unknown {family} option(s) in {source}: {unknown}; expected {sorted(keys)}")
        for name, val in nested.items():
            flat = keys[name]
            if flat in raw and raw[flat] != val:
                raise ValueError(f"{source}: {family}.{name}={val!r} conflicts with {flat}={raw[flat]!r}")
            normalized[flat] = val
    for key in _SPEC_FIELDS:
        val = normalized.get(key)
        if isinstance(val, Mapping):
            normalized[key] = _spec_to_str(key, val)
    for key in ("iter_budgets", "profile_steps", "contact_manip_regime_probs"):
        val = normalized.get(key)
        if isinstance(val, (list, tuple)):
            normalized[key] = ",".join(str(x) for x in val)
    return normalized


def load_generalist_yaml(path: str | Path, *, resolve: bool = True) -> GeneralistConfig:
    """Load a ``GeneralistConfig`` preset from YAML, rejecting unknown keys and invalid types.

    ``resolve=False`` keeps unset architecture fields as ``None`` so that a later ``--arch`` CLI override still
    applies to them.
    """
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML preset at {p} must be a mapping, got {type(raw).__name__}")
    normalized = normalize_generalist_mapping(raw, source=p)
    unknown = sorted(set(normalized.keys()) - _VALID_FIELD_NAMES)
    if unknown:
        raise ValueError(f"Unknown key(s) in generalist YAML preset {p}: {unknown}")
    cfg = _GENERALIST_ADAPTER.validate_python(normalized)
    cfg.config = str(p)
    if resolve:
        cfg.validate(require_out=False)
    else:
        cfg.to_network_config()  # still fail fast on invalid architecture combinations
    return cfg


def dump_generalist_yaml(cfg: GeneralistConfig, path: str | Path) -> None:
    """Write a canonical YAML config snapshot for reproducible diffing and re-runs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_args_dict(), sort_keys=False), encoding="utf-8")


def _expand_arch_bool_flags(argv: list[str]) -> list[str]:
    """Keep the legacy ``--interface-features`` / ``--no-interface-features`` flag syntax for tri-state arch fields.

    Architecture booleans are ``bool | None`` (``None`` = inherit from the preset), which tyro exposes as
    ``--interface-features {True,False}``.
    """
    bool_fields = {name for name in ARCH_FIELDS if _ARCH_FIELD_IS_BOOL.get(name)}
    out: list[str] = []
    for i, tok in enumerate(argv):
        name = tok[2:].replace("-", "_") if tok.startswith("--") and "=" not in tok else ""
        nxt = argv[i + 1] if i + 1 < len(argv) else ""
        if name in bool_fields and nxt not in ("True", "False", "true", "false"):
            out += [tok, "True"]
        elif name.startswith("no_") and name[3:] in bool_fields:
            out += ["--" + name[3:].replace("_", "-"), "False"]
        else:
            out.append(tok)
    return out


def _extract_config_path(argv: Sequence[str]) -> str | None:
    for i, tok in enumerate(argv):
        if tok == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--config="):
            return tok.split("=", 1)[1]
    return None


def parse_generalist_config(argv: Sequence[str] | None = None) -> GeneralistConfig:
    """Parse ``GeneralistConfig`` via ``tyro`` with optional ``--config <yaml>`` preset."""
    import sys

    import tyro

    raw_argv = _expand_arch_bool_flags(list(sys.argv[1:] if argv is None else argv))
    preset_path = _extract_config_path(raw_argv)
    default_cfg = load_generalist_yaml(preset_path, resolve=False) if preset_path else GeneralistConfig()
    cfg = tyro.cli(
        GeneralistConfig,
        args=raw_argv,
        default=default_cfg,
        description="Rung 3 & Rung 4 Unified Multi-Physics Foundation Trainer",
    )
    cfg.validate(require_out=True)
    return cfg
