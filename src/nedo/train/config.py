from dataclasses import asdict, field, replace
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import ConfigDict, Field, StrictInt
from pydantic.dataclasses import dataclass

from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, load_config

_STRICT_CONFIG = ConfigDict(extra="forbid")

type _PositiveInt = Annotated[StrictInt, Field(ge=1)]
type _NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
type _PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
type _UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]

DEFAULT_MATERIAL_RANGES = {
    "density": (0.1, 1.0),
    "tri_ke": (5.0, 25.0),
    "tri_ka": (10.0, 50.0),
    "edge_ke": (1e-6, 0.005),
    "friction": (0.1, 1.5),
}


@dataclass(frozen=True, config=_STRICT_CONFIG)
class DataConfig:
    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    vto_root: str = "../datasets/vto-dataset/dress"
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    ccraft_garments: list[str] = field(default_factory=list)
    body_shape_range: list[Annotated[float, Field(allow_inf_nan=False)]] = field(default_factory=lambda: [-3.0, 3.0])


@dataclass(frozen=True, config=_STRICT_CONFIG)
class TrainConfig:
    steps: _PositiveInt = 500000
    pool_size: _PositiveInt = 12
    batch_size: _PositiveInt = 8
    dt_subdivisions: list[_PositiveInt] = field(default_factory=lambda: [10])
    iteration_budgets: list[_PositiveInt] | None = field(default_factory=lambda: [10, 20, 30])
    unroll_steps: _PositiveInt = 1
    unroll_weight_mode: Literal["linear", "uniform"] = "linear"
    init_weights: str | None = None
    grad_norm_mode: Literal["l2", "asinh"] = "l2"
    grad_asinh_scale: _PositiveFloat = 1.0
    dat_ste_mode: Literal["ste", "tangent"] = "ste"
    dat_waste_weight: _NonNegativeFloat = 0.0
    dat_unproj_weight: _UnitFloat = 0.0
    optimizer: str = "muon"
    weight_decay: _NonNegativeFloat = 1e-6
    lr_schedule: list[dict[str, Any]] = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-7, "interpolation": "cosine"},
    ])
    horizons: list[_PositiveInt] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    horizon_caps: dict[int, int] = field(default_factory=lambda: {32: 2, 64: 2, 128: 2})
    horizon_unlock_steps: _PositiveInt = 5000
    horizon_max_active: _PositiveInt = 6
    contact_scale_start: _NonNegativeFloat = 1 / 300
    contact_ramp_steps: _NonNegativeInt = 100000
    cloth_contact_prob: _UnitFloat = 1.0
    clean_cloth_init: bool = False
    clean_cloth_min_clearance: _NonNegativeFloat = 0.0025
    clean_cloth_relax_iters: _NonNegativeInt = 12
    clean_cloth_max_attempts: _PositiveInt = 6
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    max_edge_ratio: _PositiveFloat = 4.0
    max_bad_edge_fraction: _UnitFloat = 0.05
    log_every: _PositiveInt = 100
    save_every: _PositiveInt = 10000


@dataclass(frozen=True, config=_STRICT_CONFIG)
class TrainingConfig:
    seed: StrictInt = 317
    data: DataConfig = field(default_factory=DataConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DATA_PATH_FIELDS = ("smpl_root", "hood_root", "ccraft_root", "vto_root", "motion_root")


def load_train_config(path: str | Path) -> TrainingConfig:
    path = Path(path).resolve()
    root = path.parent
    raw = yaml.safe_load(path.read_text()) or {}

    is_train_parent = False
    if "base_config" in raw:
        base_path = (root / raw["base_config"]).resolve()
        base_raw = yaml.safe_load(base_path.read_text()) or {}
        is_train_parent = any(k in base_raw for k in ("data", "train", "base_config"))
        if is_train_parent:
            parent = load_train_config(base_path)
        else:
            base = load_config(base_path)
            parent = TrainingConfig(
                network=base.network, material=base.material,
                physics=base.physics, solver=base.solver,
            )
    else:
        parent = TrainingConfig()

    raw_data = dict(raw.get("data") or {})
    for key in _DATA_PATH_FIELDS:
        if key in raw_data:
            raw_data[key] = str((root / raw_data[key]).resolve())
    data = replace(parent.data, **raw_data)
    if not is_train_parent:
        data = replace(data, **{key: str((root / getattr(data, key)).resolve()) for key in _DATA_PATH_FIELDS})

    raw_train = dict(raw.get("train") or {})
    if raw_train.get("init_weights"):
        raw_train["init_weights"] = str((root / raw_train["init_weights"]).resolve())

    return TrainingConfig(
        seed=raw.get("seed", parent.seed),
        data=data,
        network=replace(parent.network, **(raw.get("network") or {})),
        material=replace(parent.material, **(raw.get("material") or {})),
        physics=replace(parent.physics, **(raw.get("physics") or {})),
        solver=replace(parent.solver, **(raw.get("solver") or {})),
        train=replace(parent.train, **raw_train),
    )
