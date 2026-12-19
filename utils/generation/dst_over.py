"""Porter-Duff destination-over (overlay under base)."""

from __future__ import annotations

from PIL import Image

from utils.generation.src_over import src_over


def dst_over(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return src_over(overlay, base)
