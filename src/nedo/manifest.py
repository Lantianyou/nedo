"""Lightweight, Pydantic-validated run manifest and checkpoint lineage metadata.

Designed for zero-interference passive observability (``ml-vector`` / VictoriaLogs /
DuckDB / ``nedo inspect``): rank-0 writes ``run_manifest.json`` atomically at run start,
checkpoint save, and completion, while checkpoints carry a JSON-safe ``lineage`` dict
compatible with ``torch.load(..., weights_only=True)``.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import secrets
import socket
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from .config import NetworkConfig

MANIFEST_SCHEMA_VERSION = 1
CHECKPOINT_LINEAGE_VERSION = 1

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def utc_now_iso() -> str:
    """Return current local timezone-aware ISO-8601 timestamp (second precision)."""
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def canonical_config_hash(obj: Any) -> str:
    """Compute a deterministic SHA256 hex digest for any config/dataclass/mapping."""
    payload = json.dumps(_to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def infer_algorithm_id(net_cfg: NetworkConfig | Mapping[str, Any]) -> str:
    """Derive a deterministic, human-readable algorithm identifier from NetworkConfig."""
    cfg: Mapping[str, Any] = asdict(net_cfg) if isinstance(net_cfg, NetworkConfig) else net_cfg
    width = int(cfg.get("width", 96))
    depth = int(cfg.get("depth", 1))
    if not bool(cfg.get("multigrid", False)):
        return f"flat-w{width}-d{depth}"

    parts = [f"mg-w{width}-d{depth}-cd{int(cfg.get('coarse_depth', 2))}"]
    coarsen = str(cfg.get("coarsen_mode", "fixed"))
    if coarsen != "fixed":
        parts.append(coarsen)
    if bool(cfg.get("equivariant_vec", False)):
        parts.append("equiv")
    krylov_dim = int(cfg.get("krylov_dim", 0))
    if krylov_dim > 0:
        parts.append(f"krylov{krylov_dim}")
    if bool(cfg.get("rodrigues_coarse", False)):
        parts.append("rodrigues")
    if bool(cfg.get("spectral_film", False)):
        parts.append("film")
    if bool(cfg.get("jacobi_smoother", False)):
        parts.append("jacobi")
    if bool(cfg.get("conserve_momentum", False)):
        parts.append("mom")
    return "-".join(parts)


def detect_git_state(cwd: Path | None = None) -> tuple[str, bool]:
    """Return ``(git_sha, is_dirty)`` safely across git repos and immutable NFS checkouts."""
    env_sha = os.environ.get("NEDO_GIT_SHA", "").strip()
    if env_sha:
        return env_sha, False

    root = Path(cwd) if cwd is not None else Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if sha:
            dirty_out = subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            return sha, bool(dirty_out)
    except Exception:
        pass

    # Immutable NFS checkouts live at /data/shared/checkouts/<sha> without a .git directory.
    if root.parent.name == "checkouts" and _HEX_SHA_RE.match(root.name):
        return root.name, False
    return "unknown", False


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_environment(*, world_size: int = 1) -> EnvironmentInfo:
    """Capture runtime software & GPU metadata without triggering heavy allocations."""
    cuda_ver = getattr(torch.version, "cuda", None)
    gpu_name: str | None = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:
            gpu_name = None
    return EnvironmentInfo(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        cuda=str(cuda_ver) if cuda_ver is not None else None,
        warp=_pkg_version("warp-lang"),
        triton=_pkg_version("triton"),
        hostname=socket.gethostname(),
        gpu_name=gpu_name,
        world_size=max(1, int(world_size)),
    )


def make_run_id(run_name: str, git_sha: str) -> str:
    """Generate a compact, sortable, filesystem-safe unique run ID."""
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = _SAFE_SLUG_RE.sub("-", run_name.strip()).strip("-") or "run"
    short_sha = (git_sha[:7] if git_sha else "unknown")
    nonce = secrets.token_hex(3)
    return f"{ts}_{slug}_{short_sha}_{nonce}"


class EnvironmentInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    python: str
    torch: str
    cuda: str | None = None
    warp: str | None = None
    triton: str | None = None
    hostname: str = ""
    gpu_name: str | None = None
    world_size: int = Field(default=1, ge=1)


class CheckpointLineage(BaseModel):
    """JSON-safe lineage embedded inside ``.pt`` checkpoints under key ``'lineage'``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = CHECKPOINT_LINEAGE_VERSION
    run_id: str
    algorithm_id: str
    git_sha: str
    git_dirty: bool = False
    config_hash: str
    parent_checkpoint: str | None = None
    parent_checkpoint_sha256: str | None = None
    step: int = Field(default=0, ge=0)
    variant: Literal["raw", "ema", "inference"] = "raw"
    created_at: str = Field(default_factory=utc_now_iso)


class RunManifest(BaseModel):
    """Canonical per-run metadata written atomically to ``<out_dir>/run_manifest.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = MANIFEST_SCHEMA_VERSION
    run_id: str
    run_name: str
    run_kind: Literal["train_generalist", "train_cloth", "infer", "bench"]
    status: Literal["running", "completed", "failed"] = "running"
    algorithm_id: str
    git_sha: str
    git_dirty: bool = False
    config_hash: str
    network_config: dict[str, Any]
    train_args: dict[str, Any] = Field(default_factory=dict)
    families: list[str] = Field(default_factory=list)
    seed: int | None = None
    n_params: int | None = Field(default=None, ge=0)
    parent_checkpoint: str | None = None
    parent_checkpoint_sha256: str | None = None
    eval_version: str | None = None
    environment: EnvironmentInfo
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    latest_step: int = Field(default=0, ge=0)
    latest_checkpoint: str | None = None
    latest_checkpoint_sha256: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)

    def make_checkpoint_lineage(
        self,
        *,
        step: int,
        variant: Literal["raw", "ema", "inference"] = "raw",
    ) -> CheckpointLineage:
        """Create a CheckpointLineage record derived from this run manifest."""
        return CheckpointLineage(
            run_id=self.run_id,
            algorithm_id=self.algorithm_id,
            git_sha=self.git_sha,
            git_dirty=self.git_dirty,
            config_hash=self.config_hash,
            parent_checkpoint=self.parent_checkpoint,
            parent_checkpoint_sha256=self.parent_checkpoint_sha256,
            step=step,
            variant=variant,
            created_at=utc_now_iso(),
        )


def write_manifest(path: str | Path, manifest: RunManifest) -> None:
    """Atomically write ``run_manifest.json`` to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def load_manifest(path: str | Path) -> RunManifest:
    """Load and validate a ``run_manifest.json`` file."""
    return RunManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "CHECKPOINT_LINEAGE_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "CheckpointLineage",
    "EnvironmentInfo",
    "RunManifest",
    "canonical_config_hash",
    "capture_environment",
    "detect_git_state",
    "infer_algorithm_id",
    "load_manifest",
    "make_run_id",
    "sha256_file",
    "utc_now_iso",
    "write_manifest",
]
