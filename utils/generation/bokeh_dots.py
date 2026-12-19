"""Fake bokeh: paint soft circles over bright peaks."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def bokeh_dots(
    image: Image.Image,
    *,
    n: int = 40,
    threshold: float = 0.7,
    radius: int = 6,
    seed: int = 0,
) -> Image.Image:
    base = image.convert("RGBA")
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    ys, xs = np.where(gray >= threshold)
    if len(xs) == 0:
        return base.convert("RGB")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for i in pick:
        x, y = int(xs[i]), int(ys[i])
        color = tuple(int(c) for c in image.convert("RGB").getpixel((x, y))) + (110,)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return Image.alpha_composite(base, overlay).convert("RGB")
