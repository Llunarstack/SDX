"""Voronoi-ish stipple overlay for illustration DNA previews."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def stipple(
    image: Image.Image,
    *,
    n_points: int = 200,
    seed: int = 0,
    dot_radius: int = 1,
) -> Image.Image:
    base = image.convert("RGB")
    w, h = base.size
    rng = np.random.default_rng(seed)
    gray = np.asarray(base.convert("L"), dtype=np.float32) / 255.0
    # Importance sample darker areas
    flat = gray.ravel()
    weights = (1.0 - flat) + 0.05
    weights /= weights.sum()
    idx = rng.choice(flat.size, size=min(n_points, flat.size), replace=False, p=weights)
    ys, xs = np.unravel_index(idx, gray.shape)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for x, y in zip(xs.tolist(), ys.tolist()):
        draw.ellipse((x - dot_radius, y - dot_radius, x + dot_radius, y + dot_radius), fill=(0, 0, 0))
    return canvas
