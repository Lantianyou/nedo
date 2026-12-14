"""Shared protocol, content-addressed hashing, and stdlib HTTP helpers for `nedod`.

Zero external dependencies: runs identically in the workstation `.venv` and on
all 3 cluster GPU nodes (`gpu-130`, `gpu-131`, `gpu-133`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_DAEMON_PORT = 8765
DEFAULT_CONTROL_URL = os.environ.get(
    "NEDOD_URL",
    f"http://gpu-130-ctrl.tail81dc2.ts.net:{DEFAULT_DAEMON_PORT}",
)
LAN_CONTROL_URL = f"http://172.31.0.130:{DEFAULT_DAEMON_PORT}"

# Subtrees whose content determines exact benchmark physics/solver/eval semantics.
# Any edit under these directories invalidates the content-addressed eval cache.
SOLVER_HASH_SUBDIRS: tuple[str, ...] = (
    "src/nedo/bench_v2",
    "src/nedo/eval",
    "src/nedo/physics",
    "src/nedo/collision",
    "src/nedo/network",
    "src/nedo/solver",
    "src/nedo/numerics",
    "src/nedo/kernels",
    "src/nedo/inference",
    "src/nedo/benchmark",
)

_CKPT_SHA_MEMO: dict[tuple[str, int, int], str] = {}
_TREE_SHA_MEMO: dict[str, tuple[str, str]] = {}


def compute_file_sha256(path: str | Path | None) -> str:
    """Return hex SHA256 of a file, memoized by `(resolved_path, mtime_ns, size)`."""
    if not path:
        return "none"
    p = Path(path)
    if not p.exists():
        return f"missing:{path}"
    st = p.stat()
    memo_key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _CKPT_SHA_MEMO.get(memo_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest()
    _CKPT_SHA_MEMO[memo_key] = digest
    return digest


def resolve_checkout_git_sha(checkout_dir: str | Path) -> str:
    """Resolve the real commit SHA for an immutable NFS checkout or git repo.

    Fixes `bench_v2.runner._git_sha()` returning `"unknown"` on archived NFS
    checkouts under `/data/shared/checkouts/<short_sha>` that omit `.git/`.
    """
    root = Path(checkout_dir)
    nedo_sha = root / ".nedo_sha"
    if nedo_sha.is_file():
        txt = nedo_sha.read_text(encoding="utf-8").strip()
        if txt:
            return txt[:12]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    # Fall back to directory basename if it looks like a hex SHA prefix.
    base = root.name
    if len(base) >= 7 and all(c in "0123456789abcdef" for c in base.lower()):
        return base[:12]
    return "unknown"


def compute_solver_tree_sha(checkout_dir: str | Path) -> tuple[str, str]:
    """Return `(git_sha, solver_tree_sha256)` for an immutable checkout.

    Hashes all `.py` files under `SOLVER_HASH_SUBDIRS` so cache invalidation is
    strictly content-addressed and immune to dirty checkouts or missing `.git/`.
    Memoized for immutable `/data/shared/checkouts/*` paths.
    """
    root = Path(checkout_dir).resolve()
    key = str(root)
    is_immutable = "/checkouts/" in key and (root / ".nedo_sha").is_file()
    if is_immutable and key in _TREE_SHA_MEMO:
        return _TREE_SHA_MEMO[key]

    git_sha = resolve_checkout_git_sha(root)
    h = hashlib.sha256()
    for rel_dir in SOLVER_HASH_SUBDIRS:
        sub = root / rel_dir
        if not sub.is_dir():
            continue
        for fp in sorted(sub.rglob("*.py")):
            if "__pycache__" in fp.parts:
                continue
            rel = fp.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(fp.read_bytes())
            h.update(b"\0")
    tree_sha = h.hexdigest()[:32]
    res = (git_sha, tree_sha)
    if is_immutable:
        _TREE_SHA_MEMO[key] = res
    return res


def make_eval_cache_key(
    *,
    scene_id: str,
    ks: list[int],
    stage: int,
    ckpt_sha256: str,
    solver_tree_sha: str,
    use_fused: bool = True,
    rollout_frames: int | None = None,
    anchor_sha256: str = "none",
    include_classical: bool = False,
    newton_proto_a_only: bool = False,
    allow_holdout: bool = False,
) -> str:
    """Deterministic SHA256 cache key for a single scene benchmark shard."""
    payload = {
        "v": 1,
        "scene_id": scene_id,
        "ks": sorted(int(k) for k in ks),
        "stage": int(stage),
        "ckpt_sha256": ckpt_sha256,
        "solver_tree_sha": solver_tree_sha,
        "use_fused": bool(use_fused),
        "rollout_frames": rollout_frames,
        "anchor_sha256": anchor_sha256,
        "include_classical": bool(include_classical),
        "newton_proto_a_only": bool(newton_proto_a_only),
        "allow_holdout": bool(allow_holdout),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def http_get_json(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, body: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def daemon_healthy(base_url: str = DEFAULT_CONTROL_URL, *, timeout: float = 1.5) -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("NEDOD_TEST_ALLOW_LIVE") != "1":
        if "127.0.0.1" not in base_url and "localhost" not in base_url:
            return False
    try:
        res = http_get_json(f"{base_url.rstrip('/')}/health", timeout=timeout)
        return bool(res.get("ok"))
    except Exception:
        return False
