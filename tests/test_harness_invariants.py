"""CPU harness invariant tests: executable replacements for prose rules."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.cpu


def _is_warp_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr in ("kernel", "func"):
        return True
    if isinstance(dec, ast.Call):
        return _is_warp_decorator(dec.func)
    return False


def _mutated_names_in_loops(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.For, ast.While)):
            for inner in ast.walk(sub):
                if isinstance(inner, ast.AugAssign) and isinstance(inner.target, ast.Name):
                    names.add(inner.target.id)
                elif isinstance(inner, ast.Assign):
                    for target in inner.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
    return names


def find_warp_bare_loop_scalar_inits(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations where a @wp.kernel/@wp.func initializes a loop-mutated scalar as a bare literal."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _scan_block(stmts: list[ast.stmt], mutated: set[str], fn_name: str) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if (
                    name in mutated
                    and isinstance(stmt.value, ast.Constant)
                    and type(stmt.value.value) in (int, float)
                ):
                    ctor = "float" if isinstance(stmt.value.value, float) else "int"
                    violations.append(
                        f"{filename}:{stmt.lineno} ({fn_name}): `{name} = {stmt.value.value!r}` "
                        f"must use `{ctor}({stmt.value.value!r})` for Warp mutable loop scalars"
                    )
            elif isinstance(stmt, ast.If):
                _scan_block(stmt.body, mutated, fn_name)
                _scan_block(stmt.orelse, mutated, fn_name)

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(_is_warp_decorator(d) for d in node.decorator_list):
            mutated = _mutated_names_in_loops(node)
            _scan_block(node.body, mutated, node.name)
    return violations


def test_warp_bare_loop_scalar_checker_catches_bad_and_allows_typed() -> None:
    bad_src = """
import warp as wp
@wp.kernel
def bad_kernel():
    acc = 0.0
    for i in range(4):
        acc = acc + 1.0
"""
    good_src = """
import warp as wp
@wp.kernel
def good_kernel():
    acc = float(0.0)
    for i in range(4):
        acc = acc + 1.0
"""
    assert len(find_warp_bare_loop_scalar_inits(bad_src)) == 1
    assert find_warp_bare_loop_scalar_inits(good_src) == []


def test_warp_kernels_use_explicit_typed_loop_scalars() -> None:
    violations: list[str] = []
    for py_path in sorted((REPO_ROOT / "src" / "nedo").rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if "@wp.kernel" not in src and "@wp.func" not in src:
            continue
        violations.extend(find_warp_bare_loop_scalar_inits(src, str(py_path.relative_to(REPO_ROOT))))
    assert violations == [], "Warp mutable loop scalar violations:\n" + "\n".join(violations)


def test_locked_exam_guard_and_ledger_parity() -> None:
    justfile = (REPO_ROOT / "Justfile").read_text(encoding="utf-8")
    pre_commit = (REPO_ROOT / "scripts" / "hooks" / "pre-commit").read_text(encoding="utf-8")

    for locked_path in (
        "src/nedo/eval",
        "src/nedo/bench_v2",
        ".auto/eval_v2_lock.sha256",
        ".auto/bench_v2_lock.sha256",
    ):
        assert locked_path in justfile, f"Justfile missing locked-exam guard for {locked_path}"
        assert locked_path in pre_commit, f"pre-commit hook missing locked-exam guard for {locked_path}"

    from nedo.bench_v2.unified import DEFAULT_LEDGER

    assert str(DEFAULT_LEDGER) in justfile, f"Justfile cluster-ledger does not reference {DEFAULT_LEDGER}"
