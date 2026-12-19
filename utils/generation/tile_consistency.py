"""Tile seam consistency v0: detect and feather edge discontinuities for tiled gens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class SeamReport:
    max_edge_delta: float
    mean_edge_delta: float
    needs_feather: bool

    def to_dict(self) -> dict:
        return {
            "max_edge_delta": self.max_edge_delta,
            "mean_edge_delta": self.mean_edge_delta,
            "needs_feather": self.needs_feather,
        }


def measure_seams(image: Image.Image, *, tile: int = 64, threshold: float = 0.12) -> SeamReport:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    deltas: list[float] = []
    for x in range(tile, w, tile):
        if x >= w:
            break
        left = arr[:, x - 1, :]
        right = arr[:, x, :]
        deltas.append(float(np.abs(left - right).mean()))
    for y in range(tile, h, tile):
        if y >= h:
            break
        top = arr[y - 1, :, :]
        bot = arr[y, :, :]
        deltas.append(float(np.abs(top - bot).mean()))
    if not deltas:
        return SeamReport(0.0, 0.0, False)
    mx, mn = max(deltas), float(np.mean(deltas))
    return SeamReport(mx, mn, mx >= threshold)


def feather_seams(image: Image.Image, *, tile: int = 64, width: int = 4) -> Image.Image:
    """Blend across vertical/horizontal tile boundaries."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    out = arr.copy()
    half = max(1, width)
    for x in range(tile, w, tile):
        x0 = max(0, x - half)
        x1 = min(w, x + half)
        for i, xi in enumerate(range(x0, x1)):
            t = i / max(1, x1 - x0 - 1)
            # lerp columns toward local mean of neighbors
            if 0 < xi < w - 1:
                out[:, xi] = (1 - t) * arr[:, max(0, xi - 1)] + t * arr[:, min(w - 1, xi + 1)]
    for y in range(tile, h, tile):
        y0 = max(0, y - half)
        y1 = min(h, y + half)
        for i, yi in enumerate(range(y0, y1)):
            t = i / max(1, y1 - y0 - 1)
            if 0 < yi < h - 1:
                out[yi] = (1 - t) * arr[max(0, yi - 1)] + t * arr[min(h - 1, yi + 1)]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
