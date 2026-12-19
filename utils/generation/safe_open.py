"""Open image with path sandbox + format guard."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from utils.world.path_sandbox import resolve_under

_ALLOWED = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def safe_open_image(root: str | Path, relative: str | Path) -> Image.Image:
    path = resolve_under(root, relative)
    if path.suffix.lower() not in _ALLOWED:
        raise ValueError(f"disallowed image extension: {path.suffix}")
    return Image.open(path)
