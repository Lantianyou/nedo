"""Executable tests enforcing repository invariants previously kept only in prose."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_LINT_PATH = REPO_ROOT / ".auto" / "repo_lint.py"
_SPEC = importlib.util.spec_from_file_location("nedo_repo_lint", REPO_LINT_PATH)
assert _SPEC and _SPEC.loader
repo_lint = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(repo_lint)


@pytest.mark.cpu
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


@pytest.mark.cpu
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


@pytest.mark.cpu
def test_cluster_scripts_forbid_rsync_and_poll_loops(tmp_path: Path) -> None:
    assert repo_lint.check_cluster_scripts(REPO_ROOT / "scripts" / "cluster") == []

    bad_dir = tmp_path / "cluster"
    bad_dir.mkdir()
    (bad_dir / "bad.sh").write_text("rsync -av . gpu-130:/tmp/\nwhile true; do sleep 5; done\n", encoding="utf-8")
    errs = repo_lint.check_cluster_scripts(bad_dir)
    assert any("rsync" in e for e in errs)
    assert any("polling sleep loop" in e for e in errs)


@pytest.mark.cpu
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


@pytest.mark.cpu
def test_justfile_referenced_scripts_exist() -> None:
    justfile = (REPO_ROOT / "Justfile").read_text(encoding="utf-8")
    refs = set(re.findall(r"(?:scripts|\.auto)/[A-Za-z0-9_./-]+\.(?:py|sh)\b", justfile))
    assert refs, "expected script references in Justfile"
    for rel in sorted(refs):
        assert (REPO_ROOT / rel).exists(), f"Justfile references missing script: {rel}"


@pytest.mark.cpu
def test_pytest_imports_nedo_from_local_checkout_not_main_clone() -> None:
    """Guardrail against shared-.venv editable installs silently testing the wrong worktree."""
    import nedo

    assert nedo.__file__ is not None
    assert Path(nedo.__file__).resolve().is_relative_to((REPO_ROOT / "src").resolve())


@pytest.mark.cpu
def test_cuda_graph_ast_safety_passes_and_catches_host_sync(tmp_path: Path) -> None:
    assert repo_lint.check_cuda_graph_safety(REPO_ROOT) == []

    fake_repo = tmp_path / "repo"
    target = fake_repo / "src" / "nedo" / "nn" / "multigrid.py"
    target.parent.mkdir(parents=True)
    target.write_text(
        "class M:\n"
        "    def _apply_secant_backtrack_single(self, x): return x\n"
        "    def _apply_krylov_trust_and_backtrack_single(self, x): return x.new_tensor(1.0)\n"
        "    def _apply_momentum_conservation_single(self, x): return x.item()\n"
        "    def _apply_momentum_conservation_packed(self, x): return x\n",
        encoding="utf-8",
    )
    errs = repo_lint.check_cuda_graph_safety(fake_repo)
    assert any("new_tensor" in e for e in errs)
    assert any("item" in e for e in errs)


@pytest.mark.cpu
def test_live_markdown_docs_and_agents_budget() -> None:
    assert repo_lint.check_markdown_docs(REPO_ROOT) == []
    assert repo_lint.check_agents_budget(REPO_ROOT) == []
