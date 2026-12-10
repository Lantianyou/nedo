from dataclasses import dataclass, field
import math
import os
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
    coarsen_mode: str = "fixed"     # "fixed", "adaptive_ratio", "stiffness_amg"
    target_coarsen_ratio: float = 10.0
    amg_ratio_threshold: float = 10.0
    offset_min: float = -5.0
    offset_max: float = 1.0
    coarse_skip: bool = False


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
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in sections.items()})


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


_MULTIGRID_CONFIG_KEYS = (
    "coarse_depth",
    "coarse_levels",
    "post_smooth",
    "per_vertex_scale",
    "local_features",
    "latent_dim",
    "max_log_scale",
    "hessian_features",
    "step_anchor",
    "coarsen_mode",
    "target_coarsen_ratio",
    "amg_ratio_threshold",
    "offset_min",
    "offset_max",
    "coarse_skip",
)


def inference_weights(checkpoint):
    network = {key: value.detach().cpu() for key, value in checkpoint["network"].items()}
    net_config = dict(checkpoint["config"]["network"])
    if not net_config.get("multigrid", False):
        net_config.pop("multigrid", None)
        for key in _MULTIGRID_CONFIG_KEYS:
            net_config.pop(key, None)
    else:
        defaults = NetworkConfig()
        for key in _MULTIGRID_CONFIG_KEYS:
            if key in net_config and net_config[key] == getattr(defaults, key):
                net_config.pop(key)
    return {"network": network, "config": {"network": net_config}}


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
