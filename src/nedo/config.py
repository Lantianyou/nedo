from dataclasses import field
from pathlib import Path
from typing import Annotated, Literal

import torch
import yaml
from pydantic import ConfigDict, Field, StrictInt, model_validator
from pydantic.dataclasses import dataclass

_STRICT_CONFIG = ConfigDict(extra="forbid")

type _PositiveInt = Annotated[StrictInt, Field(ge=1)]
type _NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
type _FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
type _PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


@dataclass(frozen=True, config=_STRICT_CONFIG)
class NetworkConfig:
    width: _PositiveInt = 96
    depth: _PositiveInt = 1
    initial_scale: _PositiveFloat = 1e-4
    multigrid: bool = False
    coarse_depth: _PositiveInt = 2
    coarse_levels: _PositiveInt = 2
    post_smooth: bool = True
    per_vertex_scale: bool = True
    local_features: bool = True
    latent_dim: _NonNegativeInt = 16
    max_log_scale: _FiniteFloat | None = 0.0
    hessian_features: Literal["none", "scalar", "diag3x3"] = "none"
    step_anchor: Literal["none", "newton_scale", "newton_hybrid"] = "none"
    coarsen_mode: Literal[
        "fixed",
        "adaptive_ratio",
        "stiffness_amg",
        "stiffness_clique_amg",
        "stiffness_twin_amg",
    ] = "fixed"
    target_coarsen_ratio: Annotated[float, Field(gt=1.0, allow_inf_nan=False)] = 10.0
    amg_ratio_threshold: _PositiveFloat = 10.0
    offset_min: _FiniteFloat = -5.0
    offset_max: _FiniteFloat = 1.0
    coarse_skip: bool = False
    interface_features: bool = False  # 3 cross-interface stiffness-jump channels (needs hessian_features)
    spectral_film: bool = False       # per-vertex FiLM conditioning of the output hidden state
    secant_momentum: bool = False     # 6 world-frame secant curvature channels + learned momentum/backtrack skip
    hessian_frame: bool = False       # 6 unit-norm deviatoric 3x3 Hessian orientation channels (body/rod/contact frame)
    stiff_msg: bool = False           # stiffness-weighted dual neighbor aggregation in fine & coarse graph blocks
    rodrigues_coarse: bool = False    # live-pose exact SO(3) Rodrigues 6-DOF coarse rigid-body update + torque restriction
    monotone_guard: bool = False      # posterior secant monotone backtrack + descent projection gate
    coarse_local_scale: bool = False  # scale coarse_dir by per-vertex effective_log_scale instead of bare global log_scale
    conserve_momentum: bool = False   # exact Newton's 3rd Law free-axis linear momentum conservation projection
    geom_features: bool = False       # co-rotational lever-arm & aggregate-scale geometric features in fine & post-prolong blocks
    jacobi_smoother: bool = False     # strictly contractive learned per-vertex damped block-Jacobi smoother -w*H_3x3^-1*g (w in (0, 0.85))
    zero_dir_bias: bool = False       # zero vector-direction readout biases to preserve reflection/translation symmetry on unforced axes
    krylov_dim: _NonNegativeInt = 0   # O(m^2 N) Galerkin Neural Krylov subspace projection inside forward() (0=disabled, >=2 enabled)
    krylov_pre_residual: bool = False # Pre-Krylov residual feedback: feed g_rem = g + H u_sub into MultigridOptimizer while keeping true g in History
    krylov_res_encoder: bool = False  # Clean zero-init, zero-bias g_rem residual + coarse-torque encoder (no secant_momentum corruption)
    sa_amg_precond: bool | None = None  # O(N+E) 2-level 6-DOF SA-AMG preconditioner (None=auto when krylov_dim > 0)
    sa_amg_nn_residual: float = 0.0   # Stiff-mode-filtered neural residual weight inside SA-AMG (0.0 = pure SA-AMG)
    equivariant_vec: bool = False     # Exact O(3)-equivariant vector-scalar multigrid with coarse axial/Featherstone coupling
    equiv_rigid_scale: bool = False   # Learned O(3)-invariant coarse 6-DOF (s_rot, s_trans) log-scale boost in [-8, +8] (init 0.0)
    equiv_scale_gap: bool = False     # Dimensionless O(3)/mass-invariant Newton-step vs log_scale gap features [log(p_rms)-ls, log(||p_i||)-ls, log(pr_rms)-ls]

    @model_validator(mode="after")
    def _validate_invariants(self) -> "NetworkConfig":
        if self.offset_max <= self.offset_min:
            raise ValueError(
                f"offset_max ({self.offset_max}) must be strictly greater than offset_min ({self.offset_min})"
            )
        if self.krylov_dim != 0 and self.krylov_dim < 2:
            raise ValueError(f"krylov_dim must be 0 (disabled) or >= 2, got {self.krylov_dim}")
        return self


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


from .checkpoint import inference_weights, load_checkpoint, save_checkpoint  # noqa: E402

__all__ = [
    "Config",
    "Material",
    "NetworkConfig",
    "PhysicsConfig",
    "SolverConfig",
    "TetMaterial",
    "inference_weights",
    "load_checkpoint",
    "load_config",
    "resolve_device",
    "save_checkpoint",
]
