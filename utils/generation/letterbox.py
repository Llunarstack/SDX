"""Letterbox / pillarbox an image into a target canvas without cropping content."""

from __future__ import annotations

from PIL import Image


def letterbox(
    img: Image.Image,
    width: int,
    height: int,
    *,
    fill: tuple[int, int, int] = (0, 0, 0),
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Fit ``img`` inside ``(width, height)`` preserving aspect; pad with ``fill``."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("empty image")
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), resample)
    canvas = Image.new("RGB", (width, height), fill)
    ox = (width - new_w) // 2
    oy = (height - new_h) // 2
    canvas.paste(resized, (ox, oy))
    return canvas
