"""Compute the transitive ``nedo.*`` import closure of the locked exam.

Walks the AST of every module under ``src/nedo/bench_v2`` and ``src/nedo/eval``
and recursively follows every ``import`` / ``from ... import`` statement that
resolves to a ``nedo`` module -- at module level *and* inside functions/classes
(lazy imports execute on the exam path too). Importing ``a.b.c`` also executes
``a/__init__.py`` and ``a/b/__init__.py``, so parent packages are included.

Any numerical change to a module in this closure silently changes the exam.

Usage::

    python scripts/research/exam_closure.py            # plain list
    python scripts/research/exam_closure.py --edges    # importer -> importee (scope)
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SEEDS = ("nedo.bench_v2", "nedo.eval")


def module_path(mod: str) -> Path | None:
    base = SRC.joinpath(*mod.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def is_package(mod: str) -> bool:
    return (SRC.joinpath(*mod.split(".")) / "__init__.py").is_file()


def parents(mod: str) -> list[str]:
    parts = mod.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def imports_of(mod: str) -> list[tuple[str, str]]:
    """Return ``(imported_module, scope)`` for every nedo import in ``mod``."""
    path = module_path(mod)
    if path is None:
        return []
    tree = ast.parse(path.read_text(), filename=str(path))
    pkg = mod if is_package(mod) else mod.rpartition(".")[0]
    out: list[tuple[str, str]] = []

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            child_scope = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                child_scope = f"{scope}.{child.name}" if scope != "<module>" else child.name
            if isinstance(child, ast.Import):
                for alias in child.names:
                    if alias.name.split(".")[0] == "nedo":
                        out.append((alias.name, scope))
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    base_parts = pkg.split(".")
                    if child.level > 1:
                        base_parts = base_parts[: -(child.level - 1)]
                    base = ".".join(base_parts)
                    target = f"{base}.{child.module}" if child.module else base
                else:
                    target = child.module or ""
                if target.split(".")[0] != "nedo":
                    continue
                out.append((target, scope))
                for alias in child.names:
                    sub = f"{target}.{alias.name}"
                    if module_path(sub) is not None:
                        out.append((sub, scope))
            visit(child, child_scope)

    visit(tree, "<module>")
    return out


def closure() -> tuple[set[str], list[tuple[str, str, str]]]:
    todo: list[str] = []
    for seed in SEEDS:
        todo.append(seed)
        seed_dir = SRC.joinpath(*seed.split("."))
        for f in sorted(seed_dir.glob("*.py")):
            if f.stem != "__init__":
                todo.append(f"{seed}.{f.stem}")
    seen: set[str] = set()
    edges: list[tuple[str, str, str]] = []
    while todo:
        mod = todo.pop()
        if mod in seen or module_path(mod) is None:
            continue
        seen.add(mod)
        for p in parents(mod):
            if p not in seen:
                todo.append(p)
        for target, scope in imports_of(mod):
            if module_path(target) is None:
                continue
            edges.append((mod, target, scope))
            if target not in seen:
                todo.append(target)
    return seen, edges


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edges", action="store_true")
    args = ap.parse_args()
    mods, edges = closure()
    if args.edges:
        for a, b, s in sorted(set(edges)):
            print(f"{a} -> {b}  [{s}]")
    else:
        for m in sorted(mods):
            print(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
