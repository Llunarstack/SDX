"""Content-addressed hash tree for project file integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hash_tree(root: str | Path, *, patterns: tuple[str, ...] = ("**/*",)) -> dict[str, Any]:
    base = Path(root)
    entries: dict[str, str] = {}
    for pattern in patterns:
        for path in sorted(base.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(base).as_posix()
            if rel.endswith(".hash.json"):
                continue
            entries[rel] = file_digest(path)
    # Root hash over sorted key=value lines
    blob = "\n".join(f"{k}={v}" for k, v in sorted(entries.items())).encode()
    root_hash = hashlib.sha256(blob).hexdigest()
    return {"schema": "sdx.hash_tree.v0", "root": root_hash, "files": entries}


def write_hash_tree(root: str | Path, out_name: str = "project.hash.json") -> Path:
    tree = build_hash_tree(root)
    out = Path(root) / out_name
    out.write_text(json.dumps(tree, indent=2), encoding="utf-8")
    return out
