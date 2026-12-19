"""Center-crop to a target aspect ratio without scaling."""

from __future__ import annotations

from PIL import Image

from utils.generation.aspect_ratio import parse_aspect


def crop_center_ratio(img: Image.Image, aspect: str | float | tuple[float, float]) -> Image.Image:
    target = parse_aspect(aspect)
    w, h = img.size
    current = w / h
    if abs(current - target) < 1e-6:
        return img.copy()
    if current > target:
        # too wide
        nw = max(1, int(round(h * target)))
        x0 = (w - nw) // 2
        return img.crop((x0, 0, x0 + nw, h))
    nh = max(1, int(round(w / target)))
    y0 = (h - nh) // 2
    return img.crop((0, y0, w, y0 + nh))
