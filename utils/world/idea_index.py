"""Index Genesis ideas / subsystems for `genesis capabilities` expansion."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def list_genesis_modules(repo_root: str | Path | None = None) -> list[dict[str, str]]:
    """Scan known Genesis paths and return existing module files."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    globs = [
        "utils/world/*.py",
        "utils/generation/*.py",
        "utils/prompt/*dna*.py",
        "utils/prompt/dna_bundle.py",
        "utils/tools/*adapter*.py",
        "utils/tools/hve.py",
        "pipelines/video/*.py",
        "utils/audio/*.py",
    ]
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for pattern in globs:
        for path in root.glob(pattern):
            if path.name.startswith("_"):
                continue
            rel = str(path.relative_to(root)).replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            rows.append({"path": rel, "name": path.stem})
    rows.sort(key=lambda r: r["path"])
    return rows


def index_report(repo_root: str | Path | None = None) -> dict[str, Any]:
    mods = list_genesis_modules(repo_root)
    return {"schema": "sdx.genesis_idea_index.v0", "count": len(mods), "modules": mods}
