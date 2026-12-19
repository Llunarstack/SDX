"""Minimal EXIF/XMP-ish sidecar JSON for provenance (does not write binary EXIF)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def write_sidecar(
    image_path: str | Path,
    *,
    prompt: str = "",
    seed: int | None = None,
    model: str = "",
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(image_path)
    side = path.with_suffix(path.suffix + ".meta.json")
    payload = {
        "schema": "sdx.image_meta.v0",
        "image": path.name,
        "prompt": prompt,
        "seed": seed,
        "model": model,
        "created_at": time.time(),
        "extra": dict(extra or {}),
    }
    side.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return side


def read_sidecar(image_path: str | Path) -> dict[str, Any] | None:
    path = Path(image_path)
    side = path.with_suffix(path.suffix + ".meta.json")
    if not side.is_file():
        return None
    return json.loads(side.read_text(encoding="utf-8"))
