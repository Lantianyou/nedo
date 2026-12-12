#!/usr/bin/env python3
"""Tier-2 isolated worktree code-mutation engine for NeDO Autoresearch.

Enforces strict orthogonality and locked-exam safety before any code mutation
can ever be committed or dispatched to the GPU cluster:
  - Hard-FORBIDDEN paths (always rejected):
      * src/nedo/eval/**
      * src/nedo/bench_v2/**
      * .auto/*_lock.sha256
      * src/nedo/nn/fused/**  (strictly orthogonal to solver/fused work)
  - Allowed mutable surface (default):
      * src/nedo/train/multiphysics/**
      * src/nedo/nn/multigrid.py
      * src/nedo/nn/features.py
      * src/nedo/nn/coarsening.py
      * src/nedo/nn/sa_amg.py

Lifecycle:
  1. Create an isolated git worktree under ~/.t3/worktrees/nedo/ar-<trial_id>
     on branch ``ar/<campaign>/<trial_id>`` (never ``wip/*``) sharing ``.venv``.
  2. Apply a unified diff patch (or inspect an already-edited worktree).
  3. Enforce path allowlist/denylist on all modified + untracked files.
  4. Run static & CPU verification inside the worktree (ruff, ty, eval_lock,
     repo_lint, targeted pytest -m cpu).
  5. Commit on the isolated branch and return the exact commit SHA for
     immutable NFS checkout sync.
  6. On DISCARD, cleanly remove worktree + delete temporary branch.
     On KEEP, preserve the branch/commit for review and promotion to ``main``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKTREE_ROOT = Path(os.environ.get("NEDO_AUTORESEARCH_WORKTREES", Path.home() / ".t3/worktrees/nedo"))

DEFAULT_ALLOWED_PATTERNS: tuple[str, ...] = (
    "src/nedo/train/multiphysics/**",
    "src/nedo/nn/multigrid.py",
    "src/nedo/nn/features.py",
    "src/nedo/nn/coarsening.py",
    "src/nedo/nn/sa_amg.py",
)

HARD_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "src/nedo/eval/**",
    "src/nedo/bench_v2/**",
    ".auto/*_lock.sha256",
    "src/nedo/nn/fused/**",
    "AGENTS.md",
)

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _normalize_rel(path_str: str) -> str:
    norm = PurePosixPath(path_str.replace("\\", "/")).as_posix()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _matches_pattern(rel_path: str, pattern: str) -> bool:
    rel = _normalize_rel(rel_path)
    pat = _normalize_rel(pattern)
    if pat.endswith("/**"):
        prefix = pat[:-3].rstrip("/")
        return rel == prefix or rel.startswith(prefix + "/")
    if "*" in pat:
        return PurePosixPath(rel).match(pat)
    return rel == pat


def validate_mutation_paths(
    paths: list[str] | tuple[str, ...],
    *,
    allowed_patterns: tuple[str, ...] = DEFAULT_ALLOWED_PATTERNS,
    forbidden_patterns: tuple[str, ...] = HARD_FORBIDDEN_PATTERNS,
) -> list[str]:
    """Validate that every touched path is allowed and not hard-forbidden.

    Returns a list of human-readable violation strings (empty means PASS).
    """
    violations: list[str] = []
    if not paths:
        return ["code mutation touched zero files"]
    for raw in paths:
        rel = _normalize_rel(raw)
        if not rel or rel.startswith("/") or ".." in PurePosixPath(rel).parts:
            violations.append(f"invalid relative path: {raw!r}")
            continue
        if any(_matches_pattern(rel, pat) for pat in forbidden_patterns):
            violations.append(f"forbidden path touched: {rel}")
            continue
        if not any(_matches_pattern(rel, pat) for pat in allowed_patterns):
            violations.append(f"path outside mutable allowlist: {rel}")
    return violations


def _extract_patch_paths(patch_text: str) -> list[str]:
    touched: list[str] = []
    seen: set[str] = set()
    for line in patch_text.splitlines():
        if line.startswith(("+++ ", "--- ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            if raw.startswith(("a/", "b/")):
                raw = raw[2:]
            rel = _normalize_rel(raw)
            if rel and rel not in seen:
                seen.add(rel)
                touched.append(rel)
    return touched


@dataclass(frozen=True)
class WorktreeMutation:
    trial_id: str
    campaign: str
    branch: str
    worktree_path: Path
    base_ref: str
    commit_sha: str
    touched_files: tuple[str, ...]


def _run(cmd: list[str], *, cwd: Path, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=check, env=env)


def _safe_id(value: str, label: str) -> str:
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def create_isolated_worktree(
    *,
    campaign: str,
    trial_id: str,
    base_ref: str = "HEAD",
    repo_root: Path = REPO_ROOT,
    worktree_root: Path = WORKTREE_ROOT,
) -> tuple[Path, str]:
    """Create an isolated git worktree on branch ``ar/<campaign>/<trial_id>`` sharing ``.venv``."""
    safe_campaign = _safe_id(campaign, "campaign")
    safe_trial = _safe_id(trial_id, "trial_id")
    branch = f"ar/{safe_campaign}/{safe_trial}"
    wt_path = worktree_root / f"ar-{safe_campaign}-{safe_trial}"
    worktree_root.mkdir(parents=True, exist_ok=True)
    if wt_path.exists():
        cleanup_worktree(wt_path, branch, repo_root=repo_root)

    _run(["git", "worktree", "add", "-b", branch, str(wt_path), base_ref], cwd=repo_root, check=True)
    main_venv = repo_root / ".venv"
    if main_venv.exists() or main_venv.is_symlink():
        target = main_venv.resolve()
        link = wt_path / ".venv"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    return wt_path, branch


def _worktree_changed_paths(wt_path: Path) -> list[str]:
    proc = _run(["git", "status", "--porcelain", "-uall"], cwd=wt_path, check=True)
    out: list[str] = []
    for ln in proc.stdout.splitlines():
        if len(ln) < 4:
            continue
        raw = ln[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        if raw:
            out.append(_normalize_rel(raw))
    return sorted(set(out))


def verify_worktree_gate(wt_path: Path, touched_files: list[str], *, run_tests: bool = True) -> None:
    """Run static checks, lock verification, and CPU tests inside the mutated worktree."""
    py = str(wt_path / ".venv" / "bin" / "python")
    ruff = str(wt_path / ".venv" / "bin" / "ruff")
    ty = str(wt_path / ".venv" / "bin" / "ty")
    pytest_bin = str(wt_path / ".venv" / "bin" / "pytest")
    if not Path(py).exists():
        py = sys.executable

    env = {**os.environ, "PYTHONPATH": str(wt_path / "src")}
    py_files = [f for f in touched_files if f.endswith(".py")]
    checks: list[tuple[str, list[str]]] = []
    if py_files and Path(ruff).exists():
        checks.append(("ruff", [ruff, "check", *py_files]))
    if Path(ty).exists():
        checks.append(("ty", [ty, "check"]))
    checks.append(("eval_lock", [py, ".auto/eval_lock.py", "--verify"]))
    checks.append(("repo_lint", [py, ".auto/repo_lint.py"]))
    if run_tests and Path(pytest_bin).exists():
        checks.append(
            (
                "pytest-cpu",
                [
                    pytest_bin,
                    "-q",
                    "-m",
                    "cpu",
                    "tests/test_config_and_specs.py",
                    "tests/test_training_health.py",
                    "tests/test_generalist_tyro_config.py",
                    "tests/test_repo_invariants.py",
                ],
            )
        )

    for label, cmd in checks:
        proc = _run(cmd, cwd=wt_path, check=False, env=env)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1500:]
            raise RuntimeError(f"worktree gate '{label}' failed (exit {proc.returncode}): {detail}")


def apply_patch_and_commit(
    *,
    campaign: str,
    trial_id: str,
    patch_text: str,
    hypothesis: str,
    base_ref: str = "HEAD",
    allowed_patterns: tuple[str, ...] = DEFAULT_ALLOWED_PATTERNS,
    forbidden_patterns: tuple[str, ...] = HARD_FORBIDDEN_PATTERNS,
    run_gate: bool = True,
    run_tests: bool = True,
    repo_root: Path = REPO_ROOT,
    worktree_root: Path = WORKTREE_ROOT,
) -> WorktreeMutation:
    """Validate, apply, gate-check, and commit a unified diff inside an isolated worktree."""
    preview_paths = _extract_patch_paths(patch_text)
    pre_violations = validate_mutation_paths(
        preview_paths,
        allowed_patterns=allowed_patterns,
        forbidden_patterns=forbidden_patterns,
    )
    if pre_violations:
        raise ValueError("Patch rejected before worktree creation: " + "; ".join(pre_violations))

    wt_path, branch = create_isolated_worktree(
        campaign=campaign,
        trial_id=trial_id,
        base_ref=base_ref,
        repo_root=repo_root,
        worktree_root=worktree_root,
    )
    try:
        patch_file = wt_path / ".ar_candidate.patch"
        patch_file.write_text(patch_text, encoding="utf-8")
        try:
            apply_proc = _run(["git", "apply", "--index", "--whitespace=nowarn", str(patch_file)], cwd=wt_path, check=False)
            if apply_proc.returncode != 0:
                raise RuntimeError(f"git apply failed: {(apply_proc.stderr or apply_proc.stdout).strip()}")
        finally:
            if patch_file.exists():
                patch_file.unlink()

        touched = _worktree_changed_paths(wt_path)
        post_violations = validate_mutation_paths(
            touched,
            allowed_patterns=allowed_patterns,
            forbidden_patterns=forbidden_patterns,
        )
        if post_violations:
            raise ValueError("Mutated worktree rejected: " + "; ".join(post_violations))

        if run_gate:
            verify_worktree_gate(wt_path, touched, run_tests=run_tests)

        _run(["git", "add", "--", *touched], cwd=wt_path, check=True)
        msg = f"autoresearch({campaign}/{trial_id}): {hypothesis[:120]}"
        _run(["git", "commit", "-m", msg], cwd=wt_path, check=True)
        sha = _run(["git", "rev-parse", "HEAD"], cwd=wt_path, check=True).stdout.strip()
        return WorktreeMutation(
            trial_id=trial_id,
            campaign=campaign,
            branch=branch,
            worktree_path=wt_path,
            base_ref=base_ref,
            commit_sha=sha,
            touched_files=tuple(touched),
        )
    except Exception:
        cleanup_worktree(wt_path, branch, repo_root=repo_root)
        raise


def cleanup_worktree(wt_path: Path, branch: str, *, repo_root: Path = REPO_ROOT, delete_branch: bool = True) -> None:
    """Remove an isolated worktree and optionally delete its temporary ``ar/*`` branch."""
    if wt_path.exists():
        _run(["git", "worktree", "remove", "--force", str(wt_path)], cwd=repo_root, check=False)
        if wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
    _run(["git", "worktree", "prune"], cwd=repo_root, check=False)
    if delete_branch and branch.startswith("ar/"):
        _run(["git", "branch", "-D", branch], cwd=repo_root, check=False)
