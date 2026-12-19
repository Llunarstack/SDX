"""Checkerboard dissolve between two frames over steps."""

from __future__ import annotations

import numpy as np
from PIL import Image


def checker_blend(
    a: Image.Image,
    b: Image.Image,
    *,
    steps: int = 6,
    cell: int = 8,
) -> list[Image.Image]:
    aa = np.asarray(a.convert("RGB"))
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.BILINEAR))
    h, w = aa.shape[:2]
    c = max(1, int(cell))
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // c) + (yy // c)) % 2
    n = max(2, int(steps))
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        # Grow from checker cells
        use_b = checker.astype(np.float32) * t + (1 - checker) * max(0.0, t - 0.5) * 2
        use_b = np.clip(use_b, 0.0, 1.0)[..., None]
        frame = aa * (1 - use_b) + bb * use_b
        out.append(Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8), mode="RGB"))
    return out
