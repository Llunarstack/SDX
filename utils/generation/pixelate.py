"""Blocky pixelate by downscale then nearest upscale."""

from __future__ import annotations

from PIL import Image


def pixelate(image: Image.Image, *, block: int = 8) -> Image.Image:
    img = image.convert("RGB")
    b = max(1, int(block))
    w, h = img.size
    small = img.resize((max(1, w // b), max(1, h // b)), Image.Resampling.NEAREST)
    return small.resize((w, h), Image.Resampling.NEAREST)
