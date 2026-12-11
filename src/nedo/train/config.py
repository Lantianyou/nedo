import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, load_config

DEFAULT_MATERIAL_RANGES = {
    "density": (0.1, 1.0),
    "tri_ke": (5.0, 25.0),
    "tri_ka": (10.0, 50.0),
    "edge_ke": (1e-6, 0.005),
    "friction": (0.1, 1.5),
}


@dataclass(frozen=True)
class DataConfig:
    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    vto_root: str = "../datasets/vto-dataset/dress"
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    ccraft_garments: list[str] = field(default_factory=list)
    body_shape_range: list[float] = field(default_factory=lambda: [-3.0, 3.0])


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 500000
    pool_size: int = 12
    batch_size: int = 8
    dt_subdivisions: list[int] = field(default_factory=lambda: [10])
    iteration_budgets: list[int] | None = field(default_factory=lambda: [10, 20, 30])
    unroll_steps: int = 1
    unroll_weight_mode: str = "linear"
    init_weights: str | None = None
    grad_norm_mode: str = "l2"
    grad_asinh_scale: float = 1.0
    dat_ste_mode: str = "ste"
    dat_waste_weight: float = 0.0
    dat_unproj_weight: float = 0.0
    optimizer: str = "muon"
    weight_decay: float = 1e-6
    lr_schedule: list = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-7, "interpolation": "cosine"},
    ])
    horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    horizon_caps: dict[int, int] = field(default_factory=lambda: {32: 2, 64: 2, 128: 2})
    horizon_unlock_steps: int = 5000
    horizon_max_active: int = 6
    contact_scale_start: float = 1 / 300
    contact_ramp_steps: int = 100000
    cloth_contact_prob: float = 1.0
    clean_cloth_init: bool = False
    clean_cloth_min_clearance: float = 0.0025
    clean_cloth_relax_iters: int = 12
    clean_cloth_max_attempts: int = 6
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    max_edge_ratio: float = 4.0
    max_bad_edge_fraction: float = 0.05
    log_every: int = 100
    save_every: int = 10000

    def __post_init__(self):
        if self.unroll_steps < 1:
            raise ValueError(f"unroll_steps must be >= 1, got {self.unroll_steps}")
        if self.unroll_weight_mode not in ("linear", "uniform"):
            raise ValueError(f"Unknown unroll_weight_mode: {self.unroll_weight_mode!r}")
        if self.grad_norm_mode not in ("l2", "asinh"):
            raise ValueError(f"Unknown grad_norm_mode: {self.grad_norm_mode!r}")
        if not (math.isfinite(self.grad_asinh_scale) and self.grad_asinh_scale > 0.0):
            raise ValueError(f"grad_asinh_scale must be finite and > 0, got {self.grad_asinh_scale!r}")
        if self.dat_ste_mode not in ("ste", "tangent"):
            raise ValueError(f"Unknown dat_ste_mode: {self.dat_ste_mode!r}")
        if not (math.isfinite(self.dat_waste_weight) and self.dat_waste_weight >= 0.0):
            raise ValueError(f"dat_waste_weight must be finite and >= 0, got {self.dat_waste_weight!r}")
        if not (math.isfinite(self.dat_unproj_weight) and 0.0 <= self.dat_unproj_weight <= 1.0):
            raise ValueError(f"dat_unproj_weight must be finite and lie in [0, 1], got {self.dat_unproj_weight!r}")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 317
    data: DataConfig = field(default_factory=DataConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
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
