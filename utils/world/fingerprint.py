"""Stable content fingerprint for directories (manifest / cache keys)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_fingerprint(path: str | Path, *, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    path = Path(path)
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dir_fingerprint(root: str | Path, *, pattern: str = "**/*", algo: str = "sha256") -> str:
    root = Path(root)
    h = hashlib.new(algo)
    paths = sorted(p for p in root.glob(pattern) if p.is_file())
    for p in paths:
        rel = str(p.relative_to(root)).replace("\\", "/")
        h.update(rel.encode())
        h.update(file_fingerprint(p, algo=algo).encode())
    return h.hexdigest()
