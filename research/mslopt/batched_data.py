"""Data, graph conversion, and external simulator adapters for batched multiscale LOpt dev study.

Scope: development study on external procedural Tiny/NeDO simulator (NOT production UnifiedSolver
and NOT locked exam benchmarks). External simulator modules and reference weights are loaded
lazily from ``--inputs``; nothing external is imported at module top level and ``repeat.py`` is
never imported.
"""
from __future__ import annotations

import hashlib
import importlib.util
import random
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

STUDY_SCOPE = "dev_study_not_production_solver"
EVAL_KS: tuple[int, ...] = (5, 8, 15, 20, 30)
EVAL_SEED_BASE = 9_100_000
TRAIN_SEED_BASE = 200_000

_TINY_MODULE_CACHE: dict[Path, tuple[types.ModuleType, types.ModuleType]] = {}
_REF_MODULE_CACHE: dict[Path, tuple[types.ModuleType, types.ModuleType]] = {}


def ensure_local_src_on_path() -> Path:
    """Prepend this checkout's ``src/`` directory so shared venvs import local ``nedo``."""
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    src_str = str(src_dir)
    if src_dir.is_dir() and (not sys.path or sys.path[0] != src_str):
        if src_str in sys.path:
            sys.path.remove(src_str)
        sys.path.insert(0, src_str)
    return repo_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_input_digests(inputs_dir: Path) -> dict[str, str]:
    """Return SHA256 digests of external simulator scripts and weights under ``inputs_dir``."""
    rel_paths = (
        "train/train_tiny_nedo_v2.py",
        "train/train_tiny_nedo_v3.py",
        "reference/state.py",
        "reference/nn/network.py",
        "reference/2026-12-05.pt",
        "reference/2026-12-08.pt",
        "weights/tiny_nedo_v2_w32.f32.bin",
        "weights/tiny_nedo_v3_w32.f32.bin",
    )
    digests: dict[str, str] = {}
    for rel in rel_paths:
        p = inputs_dir / rel
        if p.is_file():
            digests[rel] = sha256_file(p)
    return digests


def load_external_tiny_modules(inputs_dir: Path) -> tuple[types.ModuleType, types.ModuleType]:
    """Lazily load external ``train_tiny_nedo_v2`` and ``train_tiny_nedo_v3`` without ``repeat.py``."""
    root = inputs_dir.resolve()
    cached = _TINY_MODULE_CACHE.get(root)
    if cached is not None:
        return cached

    train_dir = root / "train"
    v2_path = train_dir / "train_tiny_nedo_v2.py"
    v3_path = train_dir / "train_tiny_nedo_v3.py"
    if not v2_path.is_file() or not v3_path.is_file():
        raise FileNotFoundError(
            f"Expected train_tiny_nedo_v2.py and train_tiny_nedo_v3.py under {train_dir}"
        )

    prev_path = list(sys.path)
    prev_v2 = sys.modules.get("train_tiny_nedo_v2")
    try:
        sys.path.insert(0, str(train_dir))
        spec_v2 = importlib.util.spec_from_file_location("train_tiny_nedo_v2", v2_path)
        if spec_v2 is None or spec_v2.loader is None:
            raise ImportError(f"Could not create module spec for {v2_path}")
        mod_v2 = importlib.util.module_from_spec(spec_v2)
        sys.modules["train_tiny_nedo_v2"] = mod_v2
        spec_v2.loader.exec_module(mod_v2)

        spec_v3 = importlib.util.spec_from_file_location("_mslopt_ext_tiny_v3", v3_path)
        if spec_v3 is None or spec_v3.loader is None:
            raise ImportError(f"Could not create module spec for {v3_path}")
        mod_v3 = importlib.util.module_from_spec(spec_v3)
        sys.modules["_mslopt_ext_tiny_v3"] = mod_v3
        spec_v3.loader.exec_module(mod_v3)
    finally:
        sys.path[:] = prev_path
        if prev_v2 is None:
            sys.modules.pop("train_tiny_nedo_v2", None)
        else:
            sys.modules["train_tiny_nedo_v2"] = prev_v2

    _TINY_MODULE_CACHE[root] = (mod_v2, mod_v3)
    return mod_v2, mod_v3


def load_external_reference_modules(inputs_dir: Path) -> tuple[types.ModuleType, types.ModuleType]:
    """Lazily load external NeDO ``reference/state.py`` and ``reference/nn/network.py``."""
    root = inputs_dir.resolve()
    cached = _REF_MODULE_CACHE.get(root)
    if cached is not None:
        return cached

    ref_dir = root / "reference"
    state_path = ref_dir / "state.py"
    net_path = ref_dir / "nn" / "network.py"
    if not state_path.is_file() or not net_path.is_file():
        raise FileNotFoundError(
            f"Expected reference/state.py and reference/nn/network.py under {ref_dir}"
        )

    pkg_name = "_mslopt_ext_nedo_ref"
    nn_pkg_name = f"{pkg_name}.nn"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(ref_dir)]
    nn_pkg = types.ModuleType(nn_pkg_name)
    nn_pkg.__path__ = [str(ref_dir / "nn")]
    sys.modules[pkg_name] = pkg
    sys.modules[nn_pkg_name] = nn_pkg

    spec_s = importlib.util.spec_from_file_location(f"{pkg_name}.state", state_path)
    if spec_s is None or spec_s.loader is None:
        raise ImportError(f"Could not load {state_path}")
    mod_state = importlib.util.module_from_spec(spec_s)
    sys.modules[f"{pkg_name}.state"] = mod_state
    spec_s.loader.exec_module(mod_state)

    spec_n = importlib.util.spec_from_file_location(f"{nn_pkg_name}.network", net_path)
    if spec_n is None or spec_n.loader is None:
        raise ImportError(f"Could not load {net_path}")
    mod_net = importlib.util.module_from_spec(spec_n)
    sys.modules[f"{nn_pkg_name}.network"] = mod_net
    spec_n.loader.exec_module(mod_net)

    _REF_MODULE_CACHE[root] = (mod_state, mod_net)
    return mod_state, mod_net


def _move_object_tensors(obj: Any, device: torch.device, visited: set[int]) -> None:
    oid = id(obj)
    if oid in visited:
        return
    visited.add(oid)
    if not hasattr(obj, "__dict__"):
        return
    for name, val in list(vars(obj).items()):
        if isinstance(val, torch.Tensor):
            setattr(obj, name, val.to(device=device))
        elif isinstance(val, torch.device):
            setattr(obj, name, device)
        elif hasattr(val, "__dict__") and not isinstance(val, types.ModuleType):
            _move_object_tensors(val, device, visited)


def move_pool_to_device(pool: Any, device: torch.device) -> Any:
    """Move all tensors on an external ``BatchedSimPool`` and its hierarchy graphs to ``device``."""
    _move_object_tensors(pool, device, set())
    pool.device = device
    return pool


def edges_from_tiny_pool(pool: Any, device: torch.device | None = None) -> torch.Tensor:
    """Extract directed ``[2, E]`` ``(src, dst)`` edges from ``pool.graph.fine.nbr_idx``."""
    nbr: torch.Tensor = pool.graph.fine.nbr_idx
    dev = device if device is not None else nbr.device
    nbr_dev = nbr.to(device=dev, dtype=torch.long)
    n_verts = int(pool.N)
    valid = nbr_dev < n_verts
    dst = torch.arange(n_verts, device=dev, dtype=torch.long).unsqueeze(1).expand_as(nbr_dev)[valid]
    src = nbr_dev[valid]
    return torch.stack((src, dst), dim=0)


def mesh_graph_from_tiny_pool(pool: Any, device: torch.device | None = None) -> Any:
    """Build common ``nedo.numerics.coarsening.MeshGraph`` derived from ``pool.graph.fine.nbr_idx``."""
    ensure_local_src_on_path()
    from nedo.numerics.coarsening import MeshGraph

    dev = device if device is not None else pool.device
    edges = edges_from_tiny_pool(pool, device=dev)
    return MeshGraph.build(edges, int(pool.N))


def packed_ref_graph_from_tiny_pool(
    pool: Any,
    ref_net_mod: types.ModuleType,
    device: torch.device | None = None,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """Build block-diagonal packed ``reference.nn.network.MeshGraph`` for batched NeDO eval."""
    dev = device if device is not None else pool.device
    edges = edges_from_tiny_pool(pool, device=dev)
    src, dst = edges[0], edges[1]
    batch = int(pool.B)
    n_verts = int(pool.N)
    offsets = (torch.arange(batch, device=dev, dtype=torch.long) * n_verts).view(batch, 1)
    p_src = (src.unsqueeze(0) + offsets).reshape(-1)
    p_dst = (dst.unsqueeze(0) + offsets).reshape(-1)
    packed_edges = torch.stack((p_src, p_dst), dim=0)
    packed_graph = ref_net_mod.MeshGraph.build(packed_edges, batch * n_verts)
    lengths = torch.full((batch,), n_verts, dtype=torch.long, device=dev)
    node_ids = torch.arange(batch, device=dev, dtype=torch.long).repeat_interleave(n_verts)
    return packed_graph, lengths, node_ids


@dataclass(frozen=True)
class EvalBatchSpec:
    case_id: str
    family: Literal["cloth", "tet"]
    kind: Literal["cloth", "tet"]
    nx: int
    ny: int
    nz_or_layers: int
    use_box: bool
    dt_inv: int
    batch: int
    seed: int
    batch_idx: int


@dataclass
class EvalBatch:
    spec: EvalBatchSpec
    pool: Any
    mesh_graph: Any
    sample_uids: list[str]
    initial_candidate: torch.Tensor
    initial_grad: torch.Tensor
    g0_norm: torch.Tensor
    contrast: list[float]
    state_sha256: str


def get_eval_specs(
    profile: str = "standard",
    *,
    train_size: int | None = None,
    seed_offset: int = 0,
) -> list[EvalBatchSpec]:
    """Return fixed held-out procedural cloth + zero-shot tet specs, identical across seeds.

    All sizes, topologies, and seeds are strictly disjoint from:
      - Prior CPU pilot: ``cloth_40x40``, ``cloth_96x96``, ``tet_7x7x7``; seeds 4200..81723 / 1072760..1081723.
      - Tiny v2/v3 training defaults: ``cloth_24x24``, ``48x48``, ``64x64``, ``80x80``, ``24x24x2``, ``28x28``, ``tet_6x6x6``.
      - Our fresh cloth training: square single-layer ``(train_size, train_size, 1, use_box=False)``.
    """
    raw_templates: list[
        tuple[str, Literal["cloth", "tet"], int, int, int, bool, tuple[int, ...], int, int]
    ]
    if profile == "smoke":
        raw_templates = [
            ("cloth_16x12_1L", "cloth", 16, 12, 1, False, (60,), 2, 1),
            ("cloth_14x14_2L", "cloth", 14, 14, 2, False, (120,), 2, 1),
            ("tet_5x4x4_zs", "tet", 5, 4, 4, False, (60,), 2, 1),
        ]
    elif profile == "fast":
        raw_templates = [
            ("cloth_36x28_1L", "cloth", 36, 28, 1, False, (60, 120), 8, 1),
            ("cloth_56x44_box", "cloth", 56, 44, 1, True, (60, 120), 4, 1),
            ("cloth_22x22_2L", "cloth", 22, 22, 2, False, (60, 120), 8, 1),
            ("tet_8x6x6_zs", "tet", 8, 6, 6, False, (60, 120), 8, 1),
            ("tet_9x5x5_zs", "tet", 9, 5, 5, False, (60, 120), 8, 1),
        ]
    elif profile == "standard":
        raw_templates = [
            ("cloth_36x28_1L", "cloth", 36, 28, 1, False, (60, 120), 8, 2),
            ("cloth_56x44_box", "cloth", 56, 44, 1, True, (60, 120), 4, 2),
            ("cloth_22x22_2L", "cloth", 22, 22, 2, False, (60, 120), 8, 2),
            ("tet_8x6x6_zs", "tet", 8, 6, 6, False, (60, 120), 8, 2),
            ("tet_9x5x5_zs", "tet", 9, 5, 5, False, (60, 120), 8, 2),
        ]
    else:
        raise ValueError(f"Unknown eval profile {profile!r}; choose from 'standard', 'fast', 'smoke'")

    specs: list[EvalBatchSpec] = []
    for t_idx, (case_id, kind, nx, ny, nz_or_l, use_box, dts, batch, n_batches) in enumerate(raw_templates):
        if (
            train_size is not None
            and kind == "cloth"
            and nx == train_size
            and ny == train_size
            and nz_or_l == 1
            and not use_box
        ):
            raise ValueError(
                f"Eval case {case_id} matches training topology ({train_size}x{train_size}x1 cloth)"
            )
        for dt_inv in dts:
            for b_idx in range(n_batches):
                seed = EVAL_SEED_BASE + seed_offset + t_idx * 10_000 + dt_inv * 10 + b_idx
                specs.append(
                    EvalBatchSpec(
                        case_id=case_id,
                        family=kind,
                        kind=kind,
                        nx=nx,
                        ny=ny,
                        nz_or_layers=nz_or_l,
                        use_box=use_box,
                        dt_inv=dt_inv,
                        batch=batch,
                        seed=seed,
                        batch_idx=b_idx,
                    )
                )
    return specs


def _hash_pool_initial_state(pool: Any) -> str:
    h = hashlib.sha256()
    for name in ("candidate", "x", "v", "inertial", "mu", "bulk_lam", "mass", "pinned", "dt"):
        t = getattr(pool, name).detach().cpu().contiguous()
        h.update(name.encode("ascii"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _save_rng_state() -> tuple[Any, Any, torch.Tensor, list[torch.Tensor] | None]:
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state(), cuda_state


def _restore_rng_state(state: tuple[Any, Any, torch.Tensor, list[torch.Tensor] | None]) -> None:
    py_s, np_s, th_s, cu_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.random.set_rng_state(th_s)
    if cu_s is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cu_s)


def build_eval_suite(
    inputs_dir: Path,
    device: torch.device,
    *,
    profile: str = "standard",
    train_size: int | None = None,
    seed_offset: int = 0,
) -> tuple[list[EvalBatch], dict[str, Any]]:
    """Construct the fixed held-out evaluation suite on CPU (for device-invariant initial states),
    then move each batch pool + common ``MeshGraph`` to ``device``.
    """
    v2, v3 = load_external_tiny_modules(inputs_dir)
    specs = get_eval_specs(profile=profile, train_size=train_size, seed_offset=seed_offset)
    saved_rng = _save_rng_state()
    batches: list[EvalBatch] = []
    manifest_hasher = hashlib.sha256()
    case_records: list[dict[str, Any]] = []

    try:
        cpu = torch.device("cpu")
        for spec in specs:
            random.seed(spec.seed)
            np.random.seed(spec.seed)
            torch.manual_seed(spec.seed)

            pool = v2.BatchedSimPool(
                spec.kind,
                spec.batch,
                spec.nx,
                spec.ny,
                spec.nz_or_layers,
                use_box=spec.use_box,
                device=cpu,
            )
            pool = v3.upgrade_pool_graph_to_v3(pool, spec.nz_or_layers)
            pool.reset_slots(list(range(spec.batch)), max_horizon=1, forced_dt=1.0 / float(spec.dt_inv))

            state_sha = _hash_pool_initial_state(pool)
            manifest_hasher.update(f"{spec.case_id}:{spec.dt_inv}:{spec.seed}:{state_sha}".encode("ascii"))

            if device.type != "cpu":
                move_pool_to_device(pool, device)

            x0 = pool.candidate.detach().clone()
            g0 = pool.compute_grads(x0).detach()
            g0_norm = (g0 * pool.free_f).norm(dim=(1, 2)).clamp_min(1e-12)
            contrast = [
                float((pool.mu[j].max() / pool.mu[j].min().clamp_min(1e-12)).item())
                for j in range(spec.batch)
            ]
            mesh_graph = mesh_graph_from_tiny_pool(pool, device=device)
            uids = [
                f"{spec.case_id}__dt{spec.dt_inv}__s{spec.seed}__slot{j:02d}"
                for j in range(spec.batch)
            ]
            batches.append(
                EvalBatch(
                    spec=spec,
                    pool=pool,
                    mesh_graph=mesh_graph,
                    sample_uids=uids,
                    initial_candidate=x0,
                    initial_grad=g0,
                    g0_norm=g0_norm,
                    contrast=contrast,
                    state_sha256=state_sha,
                )
            )
            rec = asdict(spec)
            rec["num_verts"] = int(pool.N)
            rec["state_sha256"] = state_sha
            case_records.append(rec)
    finally:
        _restore_rng_state(saved_rng)

    manifest: dict[str, Any] = {
        "scope": STUDY_SCOPE,
        "eval_profile": profile,
        "eval_ks": list(EVAL_KS),
        "total_samples": sum(b.spec.batch for b in batches),
        "cloth_samples": sum(b.spec.batch for b in batches if b.spec.family == "cloth"),
        "tet_samples": sum(b.spec.batch for b in batches if b.spec.family == "tet"),
        "manifest_sha256": manifest_hasher.hexdigest(),
        "cases": case_records,
    }
    return batches, manifest


def build_train_cloth_pool(
    inputs_dir: Path,
    device: torch.device,
    *,
    batch: int,
    train_size: int,
    seed: int,
) -> tuple[Any, Any]:
    """Construct the fresh cloth-only batched training pool and its common ``MeshGraph``."""
    v2, v3 = load_external_tiny_modules(inputs_dir)
    saved_rng = _save_rng_state()
    try:
        init_seed = TRAIN_SEED_BASE + int(seed) * 10_000
        random.seed(init_seed)
        np.random.seed(init_seed)
        torch.manual_seed(init_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(init_seed)
        pool = v2.BatchedSimPool(
            "cloth",
            int(batch),
            int(train_size),
            int(train_size),
            1,
            use_box=False,
            device=device,
        )
        pool = v3.upgrade_pool_graph_to_v3(pool, 1)
    finally:
        _restore_rng_state(saved_rng)

    mesh_graph = mesh_graph_from_tiny_pool(pool, device=device)
    return pool, mesh_graph


def reset_train_slots_seeded(
    pool: Any,
    slots: list[int],
    *,
    max_horizon: int,
    reset_seed: int,
) -> None:
    """Deterministically reset fresh cloth training slots without perturbing model RNG."""
    if not slots:
        return
    saved_rng = _save_rng_state()
    try:
        random.seed(reset_seed)
        np.random.seed(reset_seed % (2**32 - 1))
        torch.manual_seed(reset_seed)
        if pool.device.type == "cuda":
            torch.cuda.manual_seed_all(reset_seed)
        pool.reset_slots(slots, max_horizon=max_horizon)
    finally:
        _restore_rng_state(saved_rng)


__all__ = [
    "EVAL_KS",
    "EVAL_SEED_BASE",
    "STUDY_SCOPE",
    "TRAIN_SEED_BASE",
    "EvalBatch",
    "EvalBatchSpec",
    "build_eval_suite",
    "build_train_cloth_pool",
    "collect_input_digests",
    "edges_from_tiny_pool",
    "ensure_local_src_on_path",
    "get_eval_specs",
    "load_external_reference_modules",
    "load_external_tiny_modules",
    "mesh_graph_from_tiny_pool",
    "move_pool_to_device",
    "packed_ref_graph_from_tiny_pool",
    "reset_train_slots_seeded",
    "sha256_file",
]
