#!/usr/bin/env python3
"""Executable repository invariant linter for NeDO.

Replaces unstructured prose rules with deterministic, fast checks:
1. SHA256 lock over ``src/nedo/bench_v2/*.py`` (complements ``.auto/eval_lock.py``).
2. Schema & provenance validation for ``research/EXPERIMENTS.jsonl`` (no hand-transcribed rows).
3. Cluster script hygiene (forbids ``rsync`` and GPU-polling sleep loops in ``scripts/cluster/``).
   Test device hygiene (forbids ad-hoc ``cuda.is_available`` probes / hand-written ``pytest.mark.cpu``
   in ``tests/`` outside ``tests/conftest.py``; GPU tests use ``@pytest.mark.cuda``).
4. Optional ``--check-docs`` check: verifies relative Markdown links exist and forbids deleted root
   CLI invocations (``python infer.py``, ``python render.py``, ``python train.py``, ``python prepare_data.py``).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_V2_LOCK = REPO_ROOT / ".auto" / "bench_v2_lock.sha256"
BENCH_V2_DIR = REPO_ROOT / "src" / "nedo" / "bench_v2"
LEDGER_PATH = REPO_ROOT / "research" / "EXPERIMENTS.jsonl"
CLUSTER_DIR = REPO_ROOT / "scripts" / "cluster"
TESTS_DIR = REPO_ROOT / "tests"
TEST_CUDA_PROBE_RE = re.compile(r"\bcuda\.is_available\b|\bis_cuda_available\b")
TEST_CPU_MARK_RE = re.compile(r"\bpytest\.mark\.cpu\b")
AGENTS_MAX_BYTES = 2048
RETIRED_BRANCH_NAMES: tuple[str, ...] = ("nedo/unified",)

CUDA_GRAPH_GUARDED_METHODS: tuple[tuple[str, str], ...] = (
    ("src/nedo/kernels/dispatch.py", "build_local_metric_f64_fused"),
    ("src/nedo/kernels/dispatch.py", "solve_subspace_4d_fused"),
    ("src/nedo/kernels/cuda_graph.py", "run"),
)
FORBIDDEN_GRAPH_CALL_ATTRS = frozenset({"item", "tolist", "new_tensor"})
FORBIDDEN_GRAPH_CALL_NAMES = frozenset({"bool"})

CORE_LAYER_PACKAGES = frozenset(
    {"physics", "energy", "collision", "numerics", "kernels", "network", "solver", "inference", "data"}
)
CORE_FORBIDDEN_TARGETS = frozenset(
    {"train", "benchmark", "bench_v2", "bench_hoi", "frontier_scenes", "eval", "vnext", "nn", "checkpoint"}
)
RETIRED_PACKAGES = frozenset({"vnext"})

ALLOWED_DECISIONS = frozenset({"KEEP", "DISCARD", "BASELINE", "SCOUT"})
REQUIRED_LEDGER_KEYS = ("ts", "exp_id", "decision", "sha", "hypothesis", "metrics_json")
FLOAT_LEDGER_KEYS = ("dev_gm", "holdout_gm", "p50_ms", "wall_s")
INT_LEDGER_KEYS = ("explosions", "inv_tet_frames", "n_violations")
STALE_ROOT_CLI_RE = re.compile(r"\bpython(?:3)?\s+(?:infer|render|train|prepare_data)\.py\b")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def compute_bench_v2_manifest(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    bench_dir = repo_root / "src" / "nedo" / "bench_v2"
    manifest: dict[str, str] = {}
    for p in sorted(bench_dir.glob("*.py")):
        rel = p.relative_to(repo_root).as_posix()
        manifest[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return manifest


def check_bench_v2_lock(repo_root: Path = REPO_ROOT) -> list[str]:
    lock_file = repo_root / ".auto" / "bench_v2_lock.sha256"
    if not lock_file.exists():
        return [f"bench_v2 lock file missing: {lock_file}"]
    expected = json.loads(lock_file.read_text(encoding="utf-8"))
    current = compute_bench_v2_manifest(repo_root)
    errors: list[str] = []
    for rel, sha in expected.items():
        cur = current.get(rel)
        if cur != sha:
            errors.append(f"locked bench_v2 file modified: {rel} (expected {sha[:12]}, got {str(cur)[:12]})")
    for rel in current:
        if rel not in expected:
            errors.append(f"unlocked new bench_v2 file: {rel}")
    return errors


def check_experiments_ledger(ledger_path: Path = LEDGER_PATH) -> list[str]:
    if not ledger_path.exists():
        return [f"experiment ledger missing: {ledger_path}"]
    errors: list[str] = []
    for lineno, raw in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{ledger_path.name}:{lineno}: invalid JSON ({exc})")
            continue
        if not isinstance(row, dict):
            errors.append(f"{ledger_path.name}:{lineno}: row must be a JSON object")
            continue
        for key in REQUIRED_LEDGER_KEYS:
            if key not in row:
                errors.append(f"{ledger_path.name}:{lineno}: missing required key '{key}'")
        decision = row.get("decision")
        if decision not in ALLOWED_DECISIONS:
            errors.append(f"{ledger_path.name}:{lineno}: invalid decision {decision!r}")
        metrics_json = row.get("metrics_json")
        if not isinstance(metrics_json, str) or not metrics_json.strip():
            errors.append(f"{ledger_path.name}:{lineno}: empty metrics_json provenance (manual transcription disallowed)")
        for key in FLOAT_LEDGER_KEYS:
            val = row.get(key)
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val)):
                errors.append(f"{ledger_path.name}:{lineno}: invalid float field '{key}'={val!r}")
        for key in INT_LEDGER_KEYS:
            val = row.get(key)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                errors.append(f"{ledger_path.name}:{lineno}: invalid non-negative int field '{key}'={val!r}")
    return errors


def check_test_device_markers(tests_dir: Path = TESTS_DIR) -> list[str]:
    """Device selection in tests has one convention: ``@pytest.mark.cuda`` (see ``tests/conftest.py``).

    Forbids ad-hoc CUDA probes (which silently turn GPU tests into skips/passes on CPU-only CI) and
    hand-written ``pytest.mark.cpu`` (auto-applied to every non-``cuda`` test) outside ``tests/conftest.py``.
    """
    if not tests_dir.exists():
        return []
    errors: list[str] = []
    for path in sorted(tests_dir.rglob("*.py")):
        if path.name == "conftest.py" and path.parent == tests_dir:
            continue
        rel = path.relative_to(tests_dir.parent).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip().startswith("#"):
                continue
            if TEST_CUDA_PROBE_RE.search(line):
                errors.append(
                    f"{rel}:{lineno}: ad-hoc CUDA probe in tests; mark the test @pytest.mark.cuda "
                    "(or request the `device` fixture) instead"
                )
            if TEST_CPU_MARK_RE.search(line):
                errors.append(f"{rel}:{lineno}: hand-written pytest.mark.cpu; `cpu` is auto-applied by tests/conftest.py")
    return errors


def check_cluster_scripts(cluster_dir: Path = CLUSTER_DIR) -> list[str]:
    if not cluster_dir.exists():
        return []
    errors: list[str] = []
    for path in sorted(cluster_dir.iterdir()):
        if not path.is_file() or path.suffix not in (".py", ".sh"):
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if re.search(r"\brsync\b", stripped):
                errors.append(f"{path.name}:{lineno}: forbidden 'rsync' in cluster script (use immutable SHA sync)")
            if re.search(r"\bwhile\b.*\bsleep\b", stripped):
                errors.append(f"{path.name}:{lineno}: forbidden polling sleep loop in cluster script")
    return errors


def check_markdown_docs(repo_root: Path = REPO_ROOT, *, paths: list[Path] | None = None) -> list[str]:
    errors: list[str] = []
    md_files = (
        paths
        if paths is not None
        else sorted(
            p
            for p in repo_root.rglob("*.md")
            if ".git" not in p.parts and ".jj" not in p.parts and ".venv" not in p.parts
        )
    )
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
            if STALE_ROOT_CLI_RE.search(line):
                errors.append(f"{md.relative_to(repo_root)}:{lineno}: stale root CLI command ({line.strip()})")
            if in_fence:
                continue
            for match in MD_LINK_RE.finditer(line):
                raw_target = match.group(1).strip().split()[0].strip("<>")
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#", "file://")):
                    continue
                target_path = raw_target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (md.parent / target_path).resolve()
                if not resolved.exists():
                    errors.append(f"{md.relative_to(repo_root)}:{lineno}: broken relative link '{raw_target}'")
    return errors


def check_cuda_graph_safety(repo_root: Path = REPO_ROOT) -> list[str]:
    """Static AST check forbidding host-device syncs / CPU copies inside CUDA-graph-captured methods."""
    errors: list[str] = []
    by_file: dict[str, set[str]] = {}
    for rel, fn_name in CUDA_GRAPH_GUARDED_METHODS:
        by_file.setdefault(rel, set()).add(fn_name)
    for rel, target_names in by_file.items():
        path = repo_root / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in target_names:
                found.add(node.name)
                for child in ast.walk(node):
                    if not isinstance(child, ast.Call):
                        continue
                    if isinstance(child.func, ast.Attribute) and child.func.attr in FORBIDDEN_GRAPH_CALL_ATTRS:
                        errors.append(
                            f"{rel}:{child.lineno}: forbidden '.{child.func.attr}()' inside CUDA-graph method {node.name}"
                        )
                    elif isinstance(child.func, ast.Name) and child.func.id in FORBIDDEN_GRAPH_CALL_NAMES:
                        errors.append(
                            f"{rel}:{child.lineno}: forbidden '{child.func.id}()' inside CUDA-graph method {node.name}"
                        )
        for missing in sorted(target_names - found):
            errors.append(f"{rel}: expected CUDA-graph guarded method '{missing}' not found")
    return errors


def check_architecture_dependencies(repo_root: Path = REPO_ROOT) -> list[str]:
    """Static AST check enforcing layered architecture dependency direction and zero retired imports.

    Rules:
    1. Core packages (`physics`, `energy`, `collision`, `numerics`, `kernels`, `network`, `solver`,
       `inference`, `data`) may NEVER import training, benchmark, locked exam, or compatibility shims
       (`train`, `benchmark`, `bench_v2`, `bench_hoi`, `frontier_scenes`, `eval`, `vnext`, `nn`, `checkpoint`).
    2. No module under `src/nedo/` may import retired namespaces (`nedo.vnext`).
    3. Outside locked `src/nedo/bench_v2/`, no `src/nedo/` module may import the locked-exam shims
       `nedo.nn` or `nedo.checkpoint`.
    """
    src_root = repo_root / "src" / "nedo"
    if not src_root.exists():
        return []
    errors: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root)
        top = rel.parts[0]
        rel_repo = py_path.relative_to(repo_root).as_posix()
        pkg = ".".join(("nedo", *rel.parts[:-1]))
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel_repo)

        targets: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    targets.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg.split(".")
                    if node.level > 1:
                        base = base[: -(node.level - 1)]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if target:
                    targets.append((node.lineno, target))

        for lineno, target in targets:
            parts = target.split(".")
            if parts[0] != "nedo" or len(parts) < 2:
                continue
            dst = parts[1]
            if dst in RETIRED_PACKAGES:
                errors.append(f"{rel_repo}:{lineno}: forbidden import of retired package '{target}'")
            elif top in CORE_LAYER_PACKAGES and dst in CORE_FORBIDDEN_TARGETS:
                errors.append(
                    f"{rel_repo}:{lineno}: core layer 'nedo.{top}' must not import '{target}'"
                )
            elif top not in {"bench_v2", "nn", "checkpoint"} and dst in {"nn", "checkpoint"}:
                errors.append(
                    f"{rel_repo}:{lineno}: production module outside locked bench_v2 must not import "
                    f"locked-exam shim '{target}'"
                )
    return errors


def check_agents_budget(repo_root: Path = REPO_ROOT, max_bytes: int = AGENTS_MAX_BYTES) -> list[str]:
    agents = repo_root / "AGENTS.md"
    if not agents.exists():
        return []
    size = agents.stat().st_size
    if size > max_bytes:
        return [f"AGENTS.md is {size} bytes (exceeds {max_bytes}-byte budget; convert rules to tests/lints)"]
    return []


def _git(repo_root: Path, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _resolve_commit(repo_root: Path, ref: str) -> str | None:
    proc = _git(repo_root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def check_retired_refs(repo_root: Path = REPO_ROOT) -> list[str]:
    """Fail if retired integration branches (e.g. ``nedo/unified``) exist in git/jj refs or Justfile."""
    errors: list[str] = []
    proc = _git(repo_root, "for-each-ref", "--format=%(refname)")
    if proc.returncode == 0:
        for ref in proc.stdout.splitlines():
            ref = ref.strip()
            if not ref:
                continue
            for name in RETIRED_BRANCH_NAMES:
                if ref == f"refs/heads/{name}":
                    errors.append(
                        f"retired branch ref '{ref}' exists; use 'main' exclusively "
                        f"(delete via 'jj bookmark delete {name}' or 'git branch -D {name}')"
                    )
                elif ref.startswith("refs/remotes/"):
                    parts = ref.split("/", 3)
                    if len(parts) == 4 and parts[3] == name:
                        errors.append(
                            f"retired remote ref '{ref}' exists; use 'main' exclusively "
                            f"(remove from remote and prune)"
                        )
                elif ref.startswith("refs/jj/remote-bookmarks/"):
                    parts = ref.split("/", 4)
                    if len(parts) == 5 and parts[4] == name:
                        errors.append(f"retired jj remote bookmark ref '{ref}' exists; use 'main' exclusively")
    justfile = repo_root / "Justfile"
    if justfile.exists():
        text = justfile.read_text(encoding="utf-8")
        for name in RETIRED_BRANCH_NAMES:
            if name in text:
                errors.append(f"Justfile references retired branch '{name}'; use 'main' exclusively")
    return errors


def check_main_ancestry(
    repo_root: Path = REPO_ROOT,
    *,
    base: str = "main",
    head: str = "HEAD",
    check_origin: bool | None = None,
) -> list[str]:
    """Fail when ``head`` is missing commits from ``base`` (and ``origin/main`` when ``base == 'main'``)."""
    head_sha = _resolve_commit(repo_root, head)
    if head_sha is None:
        return []

    targets: list[tuple[str, str]] = []
    seen_shas: set[str] = set()
    base_sha = _resolve_commit(repo_root, base)
    if base_sha is not None:
        targets.append((base, base_sha))
        seen_shas.add(base_sha)

    should_check_origin = (base == "main") if check_origin is None else check_origin
    if should_check_origin:
        origin_sha = _resolve_commit(repo_root, "refs/remotes/origin/main")
        if origin_sha is not None and origin_sha not in seen_shas:
            targets.append(("origin/main", origin_sha))

    errors: list[str] = []
    for ref_name, ref_sha in targets:
        anc = _git(repo_root, "merge-base", "--is-ancestor", ref_sha, head_sha)
        if anc.returncode == 0:
            continue
        counts = _git(repo_root, "rev-list", "--left-right", "--count", f"{ref_sha}...{head_sha}")
        behind, ahead = "?", "?"
        if counts.returncode == 0:
            parts = counts.stdout.strip().split()
            if len(parts) == 2:
                behind, ahead = parts[0], parts[1]
        latest = _git(repo_root, "log", "-1", "--format=%h %s", ref_sha).stdout.strip()
        errors.append(
            f"{head} ({head_sha[:7]}) is behind {ref_name} ({ref_sha[:7]}) by {behind} commit(s) "
            f"(ahead {ahead}; latest on {ref_name}: {latest}); rebase onto or merge {ref_name} "
            f"(override for historical repro: NEDO_ALLOW_STALE_MAIN=1)"
        )
    return errors


def count_commits_ahead(repo_root: Path = REPO_ROOT, *, base: str = "main", head: str = "HEAD") -> int:
    """Count commits reachable from ``head`` that are not yet in ``base``."""
    if _resolve_commit(repo_root, base) is None or _resolve_commit(repo_root, head) is None:
        return 0
    proc = _git(repo_root, "rev-list", "--count", f"{base}..{head}")
    if proc.returncode != 0:
        return 0
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO executable repository invariant linter")
    ap.add_argument("--update-bench-lock", action="store_true", help="Regenerate .auto/bench_v2_lock.sha256")
    ap.add_argument("--check-docs", action="store_true", help="Also verify relative links and CLI commands in all .md files")
    ap.add_argument(
        "--check-main-sync",
        action="store_true",
        help="Verify HEAD is not behind base/origin/main (exits standalone with promotion reminder when ahead)",
    )
    ap.add_argument("--fetch", action="store_true", help="With --check-main-sync, fetch origin/main (best-effort, 5s timeout)")
    ap.add_argument("--base", default="main", help="Base ref for --check-main-sync (default: main)")
    ap.add_argument("--head", default="HEAD", help="Head ref for --check-main-sync (default: HEAD)")
    args = ap.parse_args(argv)

    if args.update_bench_lock:
        manifest = compute_bench_v2_manifest()
        BENCH_V2_LOCK.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[repo_lint] updated {BENCH_V2_LOCK} ({len(manifest)} bench_v2 files locked)")
        return 0

    if args.check_main_sync:
        if args.fetch:
            try:
                fetch_proc = _git(REPO_ROOT, "fetch", "--quiet", "origin", "main", timeout=5.0)
                if fetch_proc.returncode != 0:
                    print("[main-sync] WARN: could not fetch origin/main; checking local refs", file=sys.stderr)
            except subprocess.TimeoutExpired:
                print("[main-sync] WARN: git fetch origin main timed out; checking local refs", file=sys.stderr)
        sync_errors = check_main_ancestry(REPO_ROOT, base=args.base, head=args.head)
        retired_errors = check_retired_refs(REPO_ROOT)
        if retired_errors:
            print("[main-sync] FAIL:", file=sys.stderr)
            for err in retired_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        if sync_errors:
            if os.environ.get("NEDO_ALLOW_STALE_MAIN") == "1":
                for err in sync_errors:
                    print(f"[main-sync] WARN (NEDO_ALLOW_STALE_MAIN=1): {err}", file=sys.stderr)
                return 0
            print("[main-sync] FAIL:", file=sys.stderr)
            for err in sync_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        ahead = count_commits_ahead(REPO_ROOT, base=args.base, head=args.head)
        if ahead > 0:
            print(
                f"[main-sync] PASS: {args.head} includes {args.base} and is ahead by {ahead} commit(s) — "
                "promote verified KEEP wins to Lantianyou/nedo main via PR "
                '(T3 pull_request_create base="main" or gh pr create --repo Lantianyou/nedo --base main).'
            )
        else:
            print(f"[main-sync] PASS: {args.head} is up to date with {args.base} (0 commits ahead)")
        return 0

    errors: list[str] = []
    errors.extend(check_bench_v2_lock())
    errors.extend(check_experiments_ledger())
    errors.extend(check_cluster_scripts())
    errors.extend(check_test_device_markers())
    errors.extend(check_cuda_graph_safety())
    errors.extend(check_architecture_dependencies())
    errors.extend(check_agents_budget())
    errors.extend(check_retired_refs())
    if args.check_docs:
        errors.extend(check_markdown_docs())

    if errors:
        print("[repo_lint] FAIL:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    scope = (
        "bench_v2 lock + EXPERIMENTS.jsonl + cluster + test markers + cuda-graph AST"
        " + architecture deps + AGENTS budget + retired refs"
        + (" + docs" if args.check_docs else "")
    )
    print(f"[repo_lint] PASS ({scope})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
