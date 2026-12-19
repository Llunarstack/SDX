"""Add cinematic letterbox bars (black)."""

from __future__ import annotations

from PIL import Image


def letterbox_bars(image: Image.Image, *, bar_ratio: float = 0.12) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    bar = max(0, int(round(h * float(bar_ratio))))
    if bar == 0:
        return img.copy()
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(img.crop((0, bar, w, h - bar)), (0, bar))
    return canvas
