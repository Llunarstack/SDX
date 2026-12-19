"""Porter-Duff source: replace with overlay."""

from __future__ import annotations

from PIL import Image


def src(base: Image.Image, overlay: Image.Image) -> Image.Image:
    fg = overlay.convert("RGBA")
    if fg.size != base.size:
        fg = fg.resize(base.size, Image.Resampling.BILINEAR)
    return fg
