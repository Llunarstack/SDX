"""Save image as RGB to a path."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from utils.generation.ensure_rgb import ensure_rgb


def save_rgb(image: Image.Image, path: str | Path) -> Path:
    p = Path(path)
    ensure_rgb(image).save(p)
    return p
