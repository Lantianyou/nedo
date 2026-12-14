"""Executable tests enforcing repository invariants previously kept only in prose."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_LINT_PATH = REPO_ROOT / ".auto" / "repo_lint.py"
_SPEC = importlib.util.spec_from_file_location("nedo_repo_lint", REPO_LINT_PATH)
assert _SPEC and _SPEC.loader
repo_lint = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(repo_lint)


def test_bench_v2_sha256_lock_matches_and_detects_tampering(tmp_path: Path) -> None:
    assert repo_lint.check_bench_v2_lock(REPO_ROOT) == []

    # Verify tampering with a locked bench_v2 file is caught immediately.
    fake_repo = tmp_path / "repo"
    (fake_repo / ".auto").mkdir(parents=True)
    bench_dir = fake_repo / "src" / "nedo" / "bench_v2"
    bench_dir.mkdir(parents=True)
    target = bench_dir / "gates.py"
    target.write_text("GATE = 1\n", encoding="utf-8")
    manifest = repo_lint.compute_bench_v2_manifest(fake_repo)
    (fake_repo / ".auto" / "bench_v2_lock.sha256").write_text(json.dumps(manifest), encoding="utf-8")
    assert repo_lint.check_bench_v2_lock(fake_repo) == []

    target.write_text("GATE = 999\n", encoding="utf-8")
    errs = repo_lint.check_bench_v2_lock(fake_repo)
    assert len(errs) == 1
    assert "locked bench_v2 file modified" in errs[0]


def test_experiments_ledger_schema_and_provenance(tmp_path: Path) -> None:
    assert repo_lint.check_experiments_ledger(REPO_ROOT / "research" / "EXPERIMENTS.jsonl") == []

    bad = tmp_path / "EXPERIMENTS.jsonl"
    bad.write_text(
        json.dumps(
            {
                "ts": "2026-12-12T00:00:00+08:00",
                "exp_id": "manual_cheat",
                "decision": "KEEP",
                "sha": "1234567",
                "hypothesis": "hand typed",
                "dev_gm": 0.001,
                "metrics_json": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    errs = repo_lint.check_experiments_ledger(bad)
    assert any("empty metrics_json" in e for e in errs)


def test_cluster_scripts_forbid_rsync_and_poll_loops(tmp_path: Path) -> None:
    assert repo_lint.check_cluster_scripts(REPO_ROOT / "scripts" / "cluster") == []

    bad_dir = tmp_path / "cluster"
    bad_dir.mkdir()
    (bad_dir / "bad.sh").write_text("rsync -av . gpu-130:/tmp/\nwhile true; do sleep 5; done\n", encoding="utf-8")
    errs = repo_lint.check_cluster_scripts(bad_dir)
    assert any("rsync" in e for e in errs)
    assert any("polling sleep loop" in e for e in errs)


def test_tests_use_cuda_marker_not_adhoc_cuda_probes(tmp_path: Path) -> None:
    assert repo_lint.check_test_device_markers(REPO_ROOT / "tests") == []

    # Split literals so this file does not trip the lint it is testing.
    probe = "torch.cuda." + "is_available()"
    warp_probe = "wp.is_cuda_" + "available()"
    cpu_mark = "@pytest.mark." + "cpu"
    tests_dir = tmp_path / "tests"
    (tests_dir / "sub").mkdir(parents=True)
    (tests_dir / "conftest.py").write_text(f"REASON = {probe}\n", encoding="utf-8")
    (tests_dir / "test_ok.py").write_text(f"# {probe} in a comment is fine\n@pytest.mark.cuda\ndef test_x(): ...\n")
    (tests_dir / "test_bad.py").write_text(
        f"@pytest.mark.skipif(not {probe}, reason='x')\ndef test_a(): ...\n{cpu_mark}\ndef test_b(): ...\n",
        encoding="utf-8",
    )
    (tests_dir / "sub" / "test_warp.py").write_text(f"if not {warp_probe}:\n    pass\n", encoding="utf-8")
    errs = repo_lint.check_test_device_markers(tests_dir)
    assert len(errs) == 3, errs
    assert any(e.startswith("tests/test_bad.py:1:") and "pytest.mark.cuda" in e for e in errs)
    assert any(e.startswith("tests/test_bad.py:3:") and "auto-applied" in e for e in errs)
    assert any(e.startswith("tests/sub/test_warp.py:1:") for e in errs)
    assert not any(e.startswith(("tests/conftest.py:", "tests/test_ok.py:")) for e in errs)


def test_markdown_doc_lint_catches_broken_links_and_stale_cli(tmp_path: Path) -> None:
    (tmp_path / "existing.py").write_text("", encoding="utf-8")
    doc = tmp_path / "DOC.md"
    doc.write_text(
        "[ok](existing.py)\n[broken](missing.py)\n```bash\npython infer.py --config foo.yaml\n```\n",
        encoding="utf-8",
    )
    errs = repo_lint.check_markdown_docs(tmp_path, paths=[doc])
    assert any("broken relative link 'missing.py'" in e for e in errs)
    assert any("stale root CLI command" in e for e in errs)
    assert not any("existing.py" in e for e in errs)


def test_justfile_referenced_scripts_exist() -> None:
    justfile = (REPO_ROOT / "Justfile").read_text(encoding="utf-8")
    refs = set(re.findall(r"(?:scripts|\.auto)/[A-Za-z0-9_./-]+\.(?:py|sh)\b", justfile))
    assert refs, "expected script references in Justfile"
    for rel in sorted(refs):
        assert (REPO_ROOT / rel).exists(), f"Justfile references missing script: {rel}"


def test_pytest_imports_nedo_from_local_checkout_not_main_clone() -> None:
    """Guardrail against shared-.venv editable installs silently testing the wrong worktree."""
    import nedo

    assert nedo.__file__ is not None
    assert Path(nedo.__file__).resolve().is_relative_to((REPO_ROOT / "src").resolve())


def test_cuda_graph_ast_safety_passes_and_catches_host_sync(tmp_path: Path) -> None:
    assert repo_lint.check_cuda_graph_safety(REPO_ROOT) == []

    fake_repo = tmp_path / "repo"
    dispatch_target = fake_repo / "src" / "nedo" / "kernels" / "dispatch.py"
    dispatch_target.parent.mkdir(parents=True)
    dispatch_target.write_text(
        "def build_local_metric_f64_fused(x): return x.new_tensor(1.0)\n"
        "def solve_subspace_4d_fused(x): return x.item()\n",
        encoding="utf-8",
    )
    graph_target = fake_repo / "src" / "nedo" / "kernels" / "cuda_graph.py"
    graph_target.write_text(
        "class G:\n"
        "    def run(self, x): return x\n",
        encoding="utf-8",
    )
    errs = repo_lint.check_cuda_graph_safety(fake_repo)
    assert any("new_tensor" in e for e in errs)
    assert any("item" in e for e in errs)


def test_architecture_dependency_lint_passes_and_catches_violations(tmp_path: Path) -> None:
    assert repo_lint.check_architecture_dependencies(REPO_ROOT) == []

    fake_repo = tmp_path / "repo"
    solver_bad = fake_repo / "src" / "nedo" / "solver" / "bad.py"
    solver_bad.parent.mkdir(parents=True)
    solver_bad.write_text(
        "from ..bench_v2.problem import BenchProblem\n"
        "from nedo.vnext import UnifiedSolver\n",
        encoding="utf-8",
    )
    train_bad = fake_repo / "src" / "nedo" / "train" / "bad.py"
    train_bad.parent.mkdir(parents=True)
    train_bad.write_text("from ..checkpoint import load_optimizer\n", encoding="utf-8")

    errs = repo_lint.check_architecture_dependencies(fake_repo)
    assert any("core layer 'nedo.solver' must not import 'nedo.bench_v2.problem'" in e for e in errs), errs
    assert any("retired package 'nedo.vnext'" in e for e in errs), errs
    assert any("locked-exam shim 'nedo.checkpoint'" in e for e in errs), errs


def test_live_markdown_docs_and_agents_budget() -> None:
    assert repo_lint.check_markdown_docs(REPO_ROOT) == []
    assert repo_lint.check_agents_budget(REPO_ROOT) == []


def _git_run(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def test_main_ancestry_and_sync_sha_block_stale_research_branch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_run(repo, "init", "-b", "main")
    _git_run(repo, "config", "user.email", "test@example.com")
    _git_run(repo, "config", "user.name", "Test User")

    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git_run(repo, "add", "a.txt")
    _git_run(repo, "commit", "-m", "initial main")

    # Branch off main and make a research commit -> strictly ahead of main (passes).
    _git_run(repo, "checkout", "-b", "research")
    (repo / "exp.txt").write_text("win\n", encoding="utf-8")
    _git_run(repo, "add", "exp.txt")
    _git_run(repo, "commit", "-m", "research win")
    assert repo_lint.check_main_ancestry(repo, base="main") == []
    assert repo_lint.count_commits_ahead(repo, base="main") == 1

    # Orthogonal commit lands on main -> research branch is now behind main (fails).
    _git_run(repo, "checkout", "main")
    (repo / "ortho.txt").write_text("opt\n", encoding="utf-8")
    _git_run(repo, "add", "ortho.txt")
    _git_run(repo, "commit", "-m", "orthogonal optimization on main")
    _git_run(repo, "checkout", "research")

    errs = repo_lint.check_main_ancestry(repo, base="main")
    assert len(errs) == 1
    assert "behind main" in errs[0]
    assert "orthogonal optimization on main" in errs[0]

    # sync_sha.sh refuses to sync a stale HEAD without NEDO_ALLOW_STALE_MAIN=1 (before any SSH).
    sync_dst = repo / "scripts" / "cluster" / "sync_sha.sh"
    sync_dst.parent.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "scripts" / "cluster" / "sync_sha.sh", sync_dst)
    stale_proc = subprocess.run(["bash", str(sync_dst), "HEAD"], cwd=repo, capture_output=True, text=True)
    assert stale_proc.returncode != 0
    assert "behind main" in stale_proc.stderr

    # Rebase research onto main -> passes again and remains ahead by 1 commit.
    _git_run(repo, "rebase", "main")
    assert repo_lint.check_main_ancestry(repo, base="main") == []
    assert repo_lint.count_commits_ahead(repo, base="main") == 1

    # Also detect when origin/main moves ahead of local main.
    main_sha = _git_run(repo, "rev-parse", "main")
    _git_run(repo, "checkout", "main")
    (repo / "remote_only.txt").write_text("remote\n", encoding="utf-8")
    _git_run(repo, "add", "remote_only.txt")
    _git_run(repo, "commit", "-m", "remote main advance")
    remote_sha = _git_run(repo, "rev-parse", "HEAD")
    _git_run(repo, "update-ref", "refs/remotes/origin/main", remote_sha)
    _git_run(repo, "reset", "--hard", main_sha)
    _git_run(repo, "checkout", "research")

    origin_errs = repo_lint.check_main_ancestry(repo, base="main")
    assert any("behind origin/main" in e for e in origin_errs)


def test_retired_nedo_unified_ref_and_justfile_are_rejected(tmp_path: Path) -> None:
    assert repo_lint.check_retired_refs(REPO_ROOT) == []

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_run(repo, "init", "-b", "main")
    _git_run(repo, "config", "user.email", "test@example.com")
    _git_run(repo, "config", "user.name", "Test User")
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git_run(repo, "add", "a.txt")
    _git_run(repo, "commit", "-m", "initial main")

    assert repo_lint.check_retired_refs(repo) == []

    _git_run(repo, "branch", "nedo/unified")
    errs = repo_lint.check_retired_refs(repo)
    assert any("refs/heads/nedo/unified" in e and "main" in e for e in errs)

    _git_run(repo, "branch", "-D", "nedo/unified")
    assert repo_lint.check_retired_refs(repo) == []

    (repo / "Justfile").write_text('verify-diff base="nedo/unified":\n\t@true\n', encoding="utf-8")
    jf_errs = repo_lint.check_retired_refs(repo)
    assert any("Justfile" in e and "nedo/unified" in e for e in jf_errs)
