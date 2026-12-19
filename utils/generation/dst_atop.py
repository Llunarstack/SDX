"""Porter-Duff destination-atop."""

from __future__ import annotations

from PIL import Image

from utils.generation.src_atop import src_atop


def dst_atop(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return src_atop(overlay, base)
