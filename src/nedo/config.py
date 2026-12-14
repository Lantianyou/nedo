"""Physics, material, and scene solver configuration dataclasses."""
from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import Annotated, Literal

import torch
import yaml
from pydantic import ConfigDict, Field, StrictInt
from pydantic.dataclasses import dataclass

_STRICT_CONFIG = ConfigDict(extra="forbid")

type _PositiveInt = Annotated[StrictInt, Field(ge=1)]
type _NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
type _FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
type _PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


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
    # (1 = exact, every iteration). A contact refresh (DAT / new frame) always forces a recompute.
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
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    return Config(
        material=Material(**(raw.get("material") or {})),
        physics=PhysicsConfig(**(raw.get("physics") or {})),
        solver=SolverConfig(**(raw.get("solver") or {})),
    )


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


__all__ = [
    "Config",
    "Material",
    "PhysicsConfig",
    "SolverConfig",
    "TetMaterial",
    "load_config",
    "resolve_device",
]
