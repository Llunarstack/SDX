"""Content checksums for layer/provenance integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def image_sha256(image: Image.Image) -> str:
    raw = image.convert("RGBA").tobytes()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
