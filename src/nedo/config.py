import warnings
from dataclasses import field
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
import yaml
from pydantic import ConfigDict, Field, StrictInt, model_validator
from pydantic.dataclasses import dataclass

from .knobs import Knob, Requirement, is_active, knobs, pydantic_fields

_STRICT_CONFIG = ConfigDict(extra="forbid")

type _PositiveInt = Annotated[StrictInt, Field(ge=1)]
type _NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
type _FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
type _PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


_HESS = Requirement("hessian_features")
_KRYLOV = Requirement("krylov_dim")


@dataclass(frozen=True, config=_STRICT_CONFIG)
class NetworkConfig:
    """Neural optimizer architecture + solver switches.  Single source of truth for every default.

    Each field carries a :class:`nedo.knobs.Knob` describing its kind, dependencies and backend support; the
    validator below is generated from that metadata.  Prefer named presets (:mod:`nedo.arch`) over setting
    individual switches.
    """

    # --- topology -------------------------------------------------------------------------------------------------
    width: Annotated[_PositiveInt, Knob("arch", "Hidden width (fused engine: 64/96/128/192).", multigrid_only=False)] = 96
    depth: Annotated[_PositiveInt, Knob("arch", "Fine graph blocks (fused engine: 1).", multigrid_only=False)] = 1
    initial_scale: Annotated[
        _PositiveFloat, Knob("behavior", "Initial global step scale.", multigrid_only=False)
    ] = 1e-4
    multigrid: Annotated[
        bool, Knob("arch", "Two-level multigrid network (False = upstream flat LearnedOptimizer).", multigrid_only=False)
    ] = False
    coarse_depth: Annotated[_PositiveInt, Knob("behavior", "Weight-shared coarse block iterations.")] = 2
    post_smooth: Annotated[bool, Knob("arch", "Post-prolongation smoothing block.")] = True
    per_vertex_scale: Annotated[
        bool, Knob("arch", "Per-vertex anisotropic log-scale head (never disabled in any run).", fused=False, stability="frozen")
    ] = True
    local_features: Annotated[
        bool, Knob("arch", "21-channel local feature set (never disabled in any run).", fused=False, stability="frozen")
    ] = True
    latent_dim: Annotated[_NonNegativeInt, Knob("arch", "Recurrent latent channels (fused engine: 16).")] = 16
    coarse_skip: Annotated[bool, Knob("arch", "Direct coarse-level update head.")] = False
    # --- graph construction -------------------------------------------------------------------------------------
    coarse_levels: Annotated[_PositiveInt, Knob("graph", "Coarsening passes.")] = 2
    coarsen_mode: Annotated[
        Literal["fixed", "adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg"],
        Knob("graph", "Aggregation rule for the coarse graph."),
    ] = "fixed"
    target_coarsen_ratio: Annotated[
        float, Field(gt=1.0, allow_inf_nan=False), Knob("graph", "Target fine/coarse ratio for adaptive modes.")
    ] = 10.0
    amg_ratio_threshold: Annotated[_PositiveFloat, Knob("graph", "Stiffness-jump threshold for AMG modes.")] = 10.0
    # --- output parametrisation ---------------------------------------------------------------------------------
    max_log_scale: Annotated[_FiniteFloat | None, Knob("behavior", "Upper clamp of the log step scale.")] = 0.0
    offset_min: Annotated[_FiniteFloat, Knob("behavior", "Lower bound of the per-vertex log-scale offset.")] = -5.0
    offset_max: Annotated[_FiniteFloat, Knob("behavior", "Upper bound of the per-vertex log-scale offset.")] = 1.0
    zero_dir_bias: Annotated[
        bool, Knob("behavior", "Drop direction readout biases (reflection symmetry on unforced axes).")
    ] = False
    conserve_momentum: Annotated[
        bool, Knob("behavior", "Project out net linear momentum on free axes (Newton's third law).")
    ] = False
    # --- input features -----------------------------------------------------------------------------------------
    hessian_features: Annotated[
        Literal["none", "scalar", "diag3x3"], Knob("arch", "Hessian-diagonal input channels.")
    ] = "none"
    interface_features: Annotated[
        bool, Knob("arch", "3 cross-interface stiffness-jump channels.", requires=(_HESS,))
    ] = False
    hessian_frame: Annotated[
        bool, Knob("arch", "6 deviatoric 3x3 Hessian orientation channels.", requires=(_HESS,))
    ] = False
    secant_momentum: Annotated[
        bool, Knob("arch", "6 secant curvature channels + learned momentum/backtrack head.")
    ] = False
    geom_features: Annotated[
        bool, Knob("arch", "Co-rotational lever-arm features in fine and post-prolongation blocks.")
    ] = False
    # --- message passing / heads --------------------------------------------------------------------------------
    spectral_film: Annotated[bool, Knob("arch", "Per-vertex FiLM conditioning of the output hidden state.")] = False
    stiff_msg: Annotated[
        bool, Knob("arch", "Stiffness-weighted dual neighbour aggregation.", requires=(_HESS,))
    ] = False
    rodrigues_coarse: Annotated[
        bool, Knob("arch", "Exact SO(3) Rodrigues 6-DOF coarse rigid update + torque restriction.")
    ] = False
    krylov_res_encoder: Annotated[
        bool,
        Knob("arch", "Zero-init encoder of the unsolved Krylov residual.", requires=(Requirement("krylov_dim", hard=False),)),
    ] = False
    # --- solver wrapper (inference-time; training applies these via per-family co-training) ---------------------
    krylov_dim: Annotated[
        _NonNegativeInt, Knob("solver", "Galerkin neural Krylov subspace size (0 = off, else >= 2).", packed="external")
    ] = 0
    krylov_pre_residual: Annotated[
        bool,
        Knob("solver", "Feed the pre-Krylov residual g + H u_sub to the network.", requires=(_KRYLOV,), packed="external"),
    ] = False
    sa_amg_precond: Annotated[
        bool | None,
        Knob(
            "solver", "2-level 6-DOF SA-AMG preconditioner (None = on iff krylov_dim > 0).",
            requires=(_KRYLOV, Requirement("hessian_features", hard=False)), packed="external",
        ),
    ] = None
    sa_amg_nn_residual: Annotated[
        float,
        Field(ge=0.0, le=1.0, allow_inf_nan=False),
        Knob("solver", "Neural soft-mode correction weight inside SA-AMG.", requires=(Requirement("sa_amg_precond"),), packed="external"),
    ] = 0.0
    # --- experimental next-gen architecture knobs (default OFF; opt-in only) -------------------------------------
    coarse_attn: Annotated[
        bool,
        Knob("arch", "Pre-LN multi-head global self-attention on the coarsest multigrid level.", fused=False, stability="experimental"),
    ] = False
    physics_moe: Annotated[
        bool,
        Knob(
            "arch",
            "Sparse Top-2 of 8 MoE FFN routed strictly by dimensionless local physical invariants (no family ID).",
            requires=(_HESS,),
            fused=False,
            stability="experimental",
        ),
    ] = False
    net_bf16: Annotated[
        bool,
        Knob("behavior", "Run neural core under CUDA BF16 autocast while keeping physics/Hessian/AMG in FP32/FP64.", fused=False, stability="experimental"),
    ] = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> "NetworkConfig":
        if self.offset_max <= self.offset_min:
            raise ValueError(
                f"offset_max ({self.offset_max}) must be strictly greater than offset_min ({self.offset_min})"
            )
        if self.krylov_dim != 0 and self.krylov_dim < 2:
            raise ValueError(f"krylov_dim must be 0 (disabled) or >= 2, got {self.krylov_dim}")
        problems, warns = config_violations(self)
        if problems:
            raise ValueError("; ".join(problems))
        for msg in warns:
            warnings.warn(f"NetworkConfig: {msg}", stacklevel=3)
        return self

    def effective(self, name: str) -> Any:
        """Resolved value of a knob (``sa_amg_precond=None`` resolves to its automatic value)."""
        if name == "sa_amg_precond" and self.sa_amg_precond is None:
            return self.krylov_dim > 0
        return getattr(self, name)

    def canonical(self) -> dict[str, Any]:
        """Fully explicit dict (every field, auto values resolved) as stored in schema >= 4 checkpoints."""
        return {name: self.effective(name) for name in pydantic_fields(type(self))}


def config_violations(cfg: NetworkConfig) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)`` derived from the :class:`Knob` metadata of ``NetworkConfig``."""
    errors: list[str] = []
    warns: list[str] = []
    defaults = _network_defaults()
    for name, knob in knobs(type(cfg)).items():
        value = getattr(cfg, name)
        if knob.stability == "frozen" and value != defaults[name]:
            errors.append(f"{name}={value!r} is frozen at {defaults[name]!r} (never used by any run; removed)")
        if knob.multigrid_only and not cfg.multigrid and value != defaults[name] and value != _auto_value(cfg, name):
            errors.append(f"{name}={value!r} only applies to multigrid=True networks")
        if name == "sa_amg_precond" and value is None:
            continue  # auto: resolves to a consistent value
        if not is_active(value):
            continue
        for req in knob.requires:
            if not is_active(cfg.effective(req.field)):
                msg = f"{name}={value!r} requires {req.field} to be enabled"
                if req.hard:
                    errors.append(msg)
                else:
                    warns.append(msg + " (inert)")
    return errors, warns


def _auto_value(cfg: NetworkConfig, name: str) -> Any:
    """Value an ``auto`` (``None``) default resolves to, so its explicit spelling is not a deviation."""
    if name == "sa_amg_precond":
        return cfg.krylov_dim > 0
    return _network_defaults()[name]


def _network_defaults() -> dict[str, Any]:
    global _NETWORK_DEFAULTS
    if _NETWORK_DEFAULTS is None:
        _NETWORK_DEFAULTS = {
            name: info.default for name, info in pydantic_fields(NetworkConfig).items()
        }
    return _NETWORK_DEFAULTS


_NETWORK_DEFAULTS: dict[str, Any] | None = None


@dataclass(frozen=True, config=_STRICT_CONFIG)
class Material:
    density: _PositiveFloat = 0.2
    tri_ke: _NonNegativeFloat = 10.0  # N/m (includes thickness)
    tri_ka: _NonNegativeFloat = 20.0
    edge_ke: _NonNegativeFloat = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: _NonNegativeFloat = 0.6
    cloth_friction: _NonNegativeFloat | None = None


@dataclass(frozen=True, config=_STRICT_CONFIG)
class TetMaterial:
    density: _PositiveFloat = 1000.0
    young_modulus: _PositiveFloat = 100000.0
    poisson_ratio: Annotated[float, Field(gt=-1.0, lt=0.5, allow_inf_nan=False)] = 0.4
    friction: _NonNegativeFloat = 0.6
    cloth_friction: _NonNegativeFloat | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True, config=_STRICT_CONFIG)
class PhysicsConfig:
    dt: _PositiveFloat = 1 / 300
    gravity: _FiniteFloat = 9.81
    damping_rate: _NonNegativeFloat = 0.0
    body_contact_radius: _NonNegativeFloat = 0.002
    body_contact_stiffness: _NonNegativeFloat = 1000.0
    cloth_contact_radius: _NonNegativeFloat = 0.002
    cloth_contact_stiffness: _NonNegativeFloat = 1000.0
    friction_eps: _PositiveFloat = 0.01
    # Manifests supply a string. Validate the same closed set at the config boundary.
    contact_model: Annotated[str, Field(pattern=r"^(cubic|ipc|ipc_cloth)$")] = "cubic"
    barrier_eps: Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)] = 1e-3


@dataclass(frozen=True, config=_STRICT_CONFIG)
class SolverConfig:
    iterations: _PositiveInt = 30
    cuda_graph: bool = True
    reuse_contacts: bool = False
    # Lagged Hessian: recompute the 3x3 block Hessian only every ``hessian_interval`` iterations
    # (1 = exact, every iteration).  A contact refresh (DAT / new frame) always forces a recompute.
    hessian_interval: _PositiveInt = 1
    dat: bool = False
    dat_clamp_log_scale: bool = True
    query_radius: _NonNegativeFloat = 0.02
    dat_gamma: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.85
    initialization: Literal["inertial", "adaptive", "gravity"] = "adaptive"
    rest_exclusion_radius: _NonNegativeFloat = 0.0
    filter_rings: _NonNegativeInt = 2
    edge_eps: _NonNegativeFloat = 1e-5
    vt_buffer_size: _PositiveInt | None = None
    ee_buffer_size: _PositiveInt | None = None
    grid_row_reserve: tuple[_NonNegativeInt, _NonNegativeInt] | None = None
    graph_pair_reserve: tuple[_NonNegativeInt, _NonNegativeInt] | None = None


@dataclass(frozen=True, config=_STRICT_CONFIG)
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    return Config(
        network=NetworkConfig(**(raw.get("network") or {})),
        material=Material(**(raw.get("material") or {})),
        physics=PhysicsConfig(**(raw.get("physics") or {})),
        solver=SolverConfig(**(raw.get("solver") or {})),
    )


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


def __getattr__(name: str) -> Any:
    # Backwards-compatible lazy re-exports (``nedo.config.load_checkpoint``) without a config <-> checkpoint cycle.
    if name in ("inference_weights", "load_checkpoint", "save_checkpoint"):
        from . import checkpoint

        return getattr(checkpoint, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "config_violations",
    "Config",
    "Material",
    "NetworkConfig",
    "PhysicsConfig",
    "SolverConfig",
    "TetMaterial",
    "load_config",
    "resolve_device",
]
