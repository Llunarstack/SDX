"""Filesystem scan for Genesis module paths (capabilities companion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_ROOTS = (
    "utils/world",
    "utils/generation",
    "utils/prompt",
    "utils/audio",
    "utils/tools",
    "utils/agentic",
    "pipelines/video",
    "training",
    "models",
)


def scan_modules(repo: str | Path | None = None) -> dict[str, Any]:
    """Return counted ``.py`` modules under Genesis-ish roots (excludes ``__init__``)."""
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    found: dict[str, list[str]] = {}
    total = 0
    for rel in _ROOTS:
        base = root / rel
        paths: list[str] = []
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if p.name == "__init__.py":
                    continue
                paths.append(str(p.relative_to(root)).replace("\\", "/"))
        found[rel] = paths
        total += len(paths)
    return {"total": total, "by_root": {k: len(v) for k, v in found.items()}, "paths": found}
