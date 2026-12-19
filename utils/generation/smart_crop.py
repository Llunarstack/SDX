"""Saliency-ish smart crop using attention heatmap (no learned detector)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.quality.attention_map import attention_heatmap


def smart_crop(
    image: Image.Image,
    *,
    width: int,
    height: int,
) -> Image.Image:
    """Crop to ``width``×``height`` centered on attention mass; pad if needed."""
    img = image.convert("RGB")
    w, h = img.size
    if width >= w and height >= h:
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(img, ((width - w) // 2, (height - h) // 2))
        return canvas
    heat = np.asarray(attention_heatmap(img), dtype=np.float32)
    # Integral image for fast window sum
    integral = heat.cumsum(axis=0).cumsum(axis=1)
    tw, th = min(width, w), min(height, h)

    def rect_sum(x0: int, y0: int, x1: int, y1: int) -> float:
        # inclusive-exclusive via integral trick with care at 0
        a = integral[y1 - 1, x1 - 1]
        b = integral[y0 - 1, x1 - 1] if y0 > 0 else 0.0
        c = integral[y1 - 1, x0 - 1] if x0 > 0 else 0.0
        d = integral[y0 - 1, x0 - 1] if x0 > 0 and y0 > 0 else 0.0
        return float(a - b - c + d)

    best = (-1.0, 0, 0)
    step_x = max(1, (w - tw) // 32) if w > tw else 1
    step_y = max(1, (h - th) // 32) if h > th else 1
    for y0 in range(0, max(1, h - th + 1), step_y):
        for x0 in range(0, max(1, w - tw + 1), step_x):
            s = rect_sum(x0, y0, x0 + tw, y0 + th)
            if s > best[0]:
                best = (s, x0, y0)
    _, x0, y0 = best
    crop = img.crop((x0, y0, x0 + tw, y0 + th))
    if crop.size == (width, height):
        return crop
    out = Image.new("RGB", (width, height), (0, 0, 0))
    out.paste(crop, ((width - tw) // 2, (height - th) // 2))
    return out
