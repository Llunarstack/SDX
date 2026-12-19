"""Porter-Duff destination-out."""

from __future__ import annotations

from PIL import Image

from utils.generation.src_out import src_out


def dst_out(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return src_out(overlay, base)
