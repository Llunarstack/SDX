"""Porter-Duff destination: keep base, ignore overlay."""

from __future__ import annotations

from PIL import Image


def dst(base: Image.Image, overlay: Image.Image | None = None) -> Image.Image:
    del overlay
    return base.convert("RGBA")
