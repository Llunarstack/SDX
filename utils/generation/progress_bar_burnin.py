"""Burn a simple progress bar into a frame (for flipbooks / debug)."""

from __future__ import annotations

from PIL import Image, ImageDraw


def burn_progress(image: Image.Image, t: float, *, height: int = 6, color=(80, 200, 120)) -> Image.Image:
    t = max(0.0, min(1.0, float(t)))
    out = image.convert("RGB").copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    bar_y0 = h - height - 2
    draw.rectangle([2, bar_y0, w - 3, h - 3], outline=(40, 40, 40), width=1)
    fill_w = int((w - 6) * t)
    if fill_w > 0:
        draw.rectangle([3, bar_y0 + 1, 3 + fill_w, h - 4], fill=color)
    return out
