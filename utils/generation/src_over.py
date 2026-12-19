"""Porter-Duff source-over for RGBA."""

from __future__ import annotations

from PIL import Image


def src_over(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = base.convert("RGBA")
    fg = overlay.convert("RGBA")
    if fg.size != bg.size:
        fg = fg.resize(bg.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(bg, fg)
