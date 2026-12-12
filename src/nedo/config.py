import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4
    multigrid: bool = False
    coarse_depth: int = 2
    coarse_levels: int = 2
    post_smooth: bool = True
    per_vertex_scale: bool = True
    local_features: bool = True
    latent_dim: int = 16
    max_log_scale: float | None = 0.0
    hessian_features: str = "none"  # "none", "scalar", "diag3x3"
    step_anchor: str = "none"       # "none", "newton_scale", "newton_hybrid"
    coarsen_mode: str = "fixed"     # "fixed", "adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg"
    target_coarsen_ratio: float = 10.0
    amg_ratio_threshold: float = 10.0
    offset_min: float = -5.0
    offset_max: float = 1.0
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
    krylov_dim: int = 0               # O(m^2 N) Galerkin Neural Krylov subspace projection inside forward() (0=disabled, >=2 enabled)
    krylov_pre_residual: bool = False # Pre-Krylov residual feedback: feed g_rem = g + H u_sub into MultigridOptimizer while keeping true g in History
    krylov_res_encoder: bool = False  # Clean zero-init, zero-bias g_rem residual + coarse-torque encoder (no secant_momentum corruption)
    sa_amg_precond: bool | None = None  # O(N+E) 2-level 6-DOF SA-AMG preconditioner (None=auto when krylov_dim > 0)
    sa_amg_nn_residual: float = 0.0   # Stiff-mode-filtered neural residual weight inside SA-AMG (0.0 = pure SA-AMG)
    equivariant_vec: bool = False     # Exact O(3)-equivariant vector-scalar multigrid with coarse axial/Featherstone coupling
    equiv_rigid_scale: bool = False   # Learned O(3)-invariant coarse 6-DOF (s_rot, s_trans) log-scale boost in [-8, +8] (init 0.0)
    equiv_scale_gap: bool = False     # Dimensionless O(3)/mass-invariant Newton-step vs log_scale gap features [log(p_rms)-ls, log(||p_i||)-ls, log(pr_rms)-ls]


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01
    contact_model: str = "cubic"
    barrier_eps: float = 1e-3

    def __post_init__(self):
        if self.contact_model not in ("cubic", "ipc", "ipc_cloth"):
            raise ValueError(f"Unknown contact_model: {self.contact_model!r}")
        if not (math.isfinite(self.barrier_eps) and 0.0 < self.barrier_eps < 1.0):
            raise ValueError(f"barrier_eps must be finite and lie in (0, 1), got {self.barrier_eps!r}")


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    reuse_contacts: bool = False
    # Lagged Hessian: recompute the 3x3 block Hessian only every ``hessian_interval`` iterations
    # (1 = exact, every iteration).  A contact refresh (DAT / new frame) always forces a recompute.
    hessian_interval: int = 1
    dat: bool = False
    dat_clamp_log_scale: bool = True
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None

    def __post_init__(self):
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if isinstance(self.hessian_interval, bool) or not isinstance(self.hessian_interval, int):
            raise ValueError(f"hessian_interval must be an int, got {self.hessian_interval!r}")
        if self.hessian_interval < 1:
            raise ValueError(f"hessian_interval must be >= 1, got {self.hessian_interval!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))


@dataclass(frozen=True)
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
