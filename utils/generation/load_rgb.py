"""Open a path as RGB (requires existing file)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from utils.generation.ensure_rgb import ensure_rgb


def load_rgb(path: str | Path) -> Image.Image:
    return ensure_rgb(Image.open(path))
