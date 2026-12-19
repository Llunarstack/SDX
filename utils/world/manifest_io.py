"""JSON manifest read/write with atomic replace (run manifests / seed ledgers)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def write_manifest(path: str | Path, payload: dict[str, Any], *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=indent, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_manifest(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"manifest must be an object, got {type(data).__name__}")
    return data
