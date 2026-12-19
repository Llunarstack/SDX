"""Crop with automatic clamp to image bounds."""

from __future__ import annotations

from PIL import Image

from utils.generation.bbox_ops import clamp_box


def safe_crop(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Crop ``box`` (x0,y0,x1,y1) clamped to image; empty box → 1×1 copy of (0,0)."""
    w, h = img.size
    x0, y0, x1, y1 = clamp_box(box, width=w, height=h)
    if x1 <= x0 or y1 <= y0:
        return img.crop((0, 0, 1, 1))
    return img.crop((x0, y0, x1, y1))
