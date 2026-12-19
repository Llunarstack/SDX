"""Every ``from <internal module> import name`` (at any nesting level) names something that exists.

Imports inside functions only fail when that code path runs, so tests miss them; this catches a deleted or
renamed helper anywhere in the repo.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "external", "__pycache__", "node_modules", "pretrained", "outputs", "results"}
SEARCH = (ROOT, ROOT / "native" / "_experimental" / "python")


def _module_file(dotted: str) -> Path | None:
    rel = Path(*dotted.split("."))
    for base in SEARCH:
        for cand in (base / rel.with_suffix(".py"), base / rel / "__init__.py"):
            if cand.is_file():
                return cand
    return None


def _top_names(path: Path) -> tuple[set[str], bool]:
    """Names bound at module level (including under if/try), and whether a lazy ``__getattr__`` exists."""
    names: set[str] = set()
    lazy = False

    def visit(body: list[ast.stmt]) -> None:
        nonlocal lazy
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                lazy |= node.name == "__getattr__"
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update(a.asname or a.name.split(".")[0] for a in node.names)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                visit([*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])])
                for h in getattr(node, "handlers", []):
                    visit(h.body)

    visit(ast.parse(path.read_text(encoding="utf-8", errors="ignore")).body)
    return names, lazy


def _py_files() -> list[Path]:
    parts = (p.relative_to(ROOT).parts for p in ROOT.rglob("*.py"))
    return [ROOT.joinpath(*ps) for ps in parts if not any(x in SKIP or x.startswith(".") for x in ps)]


def _internal_roots() -> set[str]:
    roots = {p.name for p in ROOT.iterdir() if p.is_dir() and p.name not in SKIP} | {"sdx_native"}
    roots.discard("datasets")  # data folder without __init__; `datasets` is the Hugging Face package
    return roots


def _from_module(node: ast.ImportFrom, pkg: list[str]) -> str:
    base = pkg[: len(pkg) - node.level + 1] if node.level else []
    return ".".join([*base, *([node.module] if node.module else [])])


def test_internal_from_imports_resolve() -> None:
    internal = _internal_roots()
    problems = []
    for path in _py_files():
        rel = path.relative_to(ROOT)
        pkg = list(rel.parent.parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8", errors="ignore"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = _from_module(node, pkg)
            if not mod or mod.split(".")[0] not in internal:
                continue
            target = _module_file(mod)
            if target is None:
                if not (ROOT / Path(*mod.split("."))).is_dir():  # namespace packages are fine
                    problems.append(f"{rel}:{node.lineno} from {mod}: no such module")
                continue
            names, lazy = _top_names(target)
            missing = [a.name for a in node.names if not (lazy or a.name in names or _module_file(f"{mod}.{a.name}"))]
            problems += [f"{rel}:{node.lineno} from {mod} import {n}" for n in missing]
    assert not problems, "Unresolved internal imports:\n" + "\n".join(problems)


def _signatures(path: Path) -> dict[str, tuple[frozenset[str], bool, int, bool]]:
    """Module-level functions: keyword names accepted, takes **kwargs, positional slots, takes *args."""
    sigs = {}
    for node in ast.parse(path.read_text(encoding="utf-8", errors="ignore")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            sigs[node.name] = (
                frozenset(x.arg for x in a.args + a.kwonlyargs),
                a.kwarg is not None,
                len(a.posonlyargs + a.args),
                a.vararg is not None,
            )
    return sigs


def test_internal_calls_pass_accepted_arguments() -> None:
    """Calls to an imported internal function pass only argument names and counts it accepts.

    A renamed or dropped argument fails only in a test that reaches the call, so an untested caller keeps the
    old name silently (Genesis waves did this to chorus, flanger, sidechain and contrast_stretch).
    """
    internal = _internal_roots()
    sigs_of: dict[Path, dict[str, tuple[frozenset[str], bool, int, bool]]] = {}
    problems = []
    for path in _py_files():
        rel = path.relative_to(ROOT)
        pkg = list(rel.parent.parts)
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        bound = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = _from_module(node, pkg)
            target = _module_file(mod) if mod and mod.split(".")[0] in internal else None
            if target is None:
                continue
            if target not in sigs_of:
                sigs_of[target] = _signatures(target)
            bound |= {
                a.asname or a.name: (mod, sigs_of[target][a.name]) for a in node.names if a.name in sigs_of[target]
            }
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in bound):
                continue
            mod, (names, var_kw, n_pos, var_pos) = bound[node.func.id]
            bad = [f"{k.arg}=" for k in node.keywords if k.arg and not var_kw and k.arg not in names]
            if len(node.args) > n_pos and not var_pos and not any(isinstance(a, ast.Starred) for a in node.args):
                bad.append(f"{len(node.args)} positional, takes {n_pos}")
            problems += [f"{rel}:{node.lineno} {node.func.id}({b}) not accepted by {mod}" for b in bad]
    assert not problems, "Calls with arguments the callee does not accept:\n" + "\n".join(problems)
