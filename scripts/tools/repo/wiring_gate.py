#!/usr/bin/env python3
"""Fail CI when a new helper module is unreachable from product entry points.

The existing unreachable set is recorded in ``docs/v15/module_wiring.json``. Those modules
stay until deletion is approved. A newly added module under the helper-heavy areas must be
imported from an entry point, or this gate fails.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASELINE = REPO / "docs" / "v15" / "module_wiring.json"
AREAS = (
    "utils/generation/",
    "utils/audio/",
    "utils/prompt/",
    "utils/world/",
    "utils/agentic/",
    "pipelines/video/",
)
ENTRY_FILES = ("train.py", "sample.py", "inference.py", "demo.py")


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _iter_py() -> list[Path]:
    skip = {"external", "pretrained", ".venv", "tests", "docs"}
    out = []
    for path in REPO.rglob("*.py"):
        if any(part in skip for part in path.parts):
            continue
        out.append(path)
    return out


def _imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            for alias in node.names:
                found.add(f"{node.module}.{alias.name}")
    return found


def _entry_modules(modules: dict[str, Path]) -> set[str]:
    entries = set()
    for name, path in modules.items():
        rel = path.relative_to(REPO).as_posix()
        if rel in ENTRY_FILES or name.startswith("scripts.tools") or name.startswith("pipelines."):
            if name.count(".") <= 1 or name.startswith("scripts.tools") or rel.startswith("pipelines/"):
                entries.add(name)
    for rel in ENTRY_FILES:
        entries.add(Path(rel).stem)
    return {e for e in entries if e in modules}


def unreachable_helpers() -> list[str]:
    files = _iter_py()
    modules = {_module_name(p): p for p in files}
    graph = {name: _imports(path) for name, path in modules.items()}
    seen: set[str] = set()
    stack = list(_entry_modules(modules))
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in modules:
            continue
        seen.add(cur)
        for dep in graph.get(cur, ()):
            if dep in modules and dep not in seen:
                stack.append(dep)
            parent = dep.rsplit(".", 1)[0]
            if parent in modules and parent not in seen:
                stack.append(parent)
    missing = []
    for name, path in modules.items():
        rel = path.relative_to(REPO).as_posix()
        if not rel.startswith(AREAS):
            continue
        if name not in seen:
            missing.append(rel)
    return sorted(missing)


def main() -> int:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    allowed = set(baseline.get("unreachable_helper_modules") or [])
    current = unreachable_helpers()
    new = [p for p in current if p not in allowed]
    if new:
        print("New unreachable helper modules (wire them or do not add them):", file=sys.stderr)
        for path in new:
            print(f"  {path}", file=sys.stderr)
        return 1
    print(f"wiring gate: {len(current)} unreachable helpers, none newer than the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
