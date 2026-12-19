"""Porter-Duff destination-in."""

from __future__ import annotations

from PIL import Image

from utils.generation.src_in import src_in


def dst_in(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return src_in(overlay, base)
