"""Pad image with edge pixels."""

from __future__ import annotations

from PIL import Image


def pad_edge(image: Image.Image, *, pad: int = 8) -> Image.Image:
    img = image.convert("RGB")
    p = max(0, int(pad))
    if p == 0:
        return img.copy()
    w, h = img.size
    canvas = Image.new("RGB", (w + 2 * p, h + 2 * p))
    # Fill by expanding edge colors via resize trick
    stretched = img.resize((w + 2 * p, h + 2 * p), Image.Resampling.NEAREST)
    canvas.paste(stretched, (0, 0))
    canvas.paste(img, (p, p))
    return canvas
