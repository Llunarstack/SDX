"""Pad to a target aspect ratio with fill."""

from __future__ import annotations

from PIL import Image


def aspect_pad(
    image: Image.Image,
    aspect: float,
    *,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    target = float(aspect)
    if target <= 0:
        raise ValueError("aspect must be positive")
    current = w / h
    if abs(current - target) < 1e-6:
        return img.copy()
    if current > target:
        # too wide → pad height
        nh = max(1, int(round(w / target)))
        canvas = Image.new("RGB", (w, nh), fill)
        canvas.paste(img, (0, (nh - h) // 2))
        return canvas
    nw = max(1, int(round(h * target)))
    canvas = Image.new("RGB", (nw, h), fill)
    canvas.paste(img, ((nw - w) // 2, 0))
    return canvas
