"""Composition attention heatmap v0: saliency proxy from contrast + center bias.

Not a gaze model — useful for council/composition warnings.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def attention_heatmap(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    # Gradient magnitude
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    mag = mag / (mag.max() + 1e-6)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = np.sqrt(((yy - cy) / max(1, h)) ** 2 + ((xx - cx) / max(1, w)) ** 2)
    center = np.clip(1.0 - dist * 1.4, 0.0, 1.0)
    heat = np.clip(0.65 * mag + 0.35 * center, 0.0, 1.0)
    return Image.fromarray((heat * 255).astype(np.uint8), mode="L")


def focal_balance_score(heatmap: Image.Image) -> dict[str, float]:
    """Return mass in thirds grid (rule-of-thirds balance)."""
    hmap = np.asarray(heatmap.convert("L"), dtype=np.float32)
    h, w = hmap.shape
    total = float(hmap.sum()) + 1e-6
    scores = {}
    for yi, y0 in enumerate((0, h // 3, 2 * h // 3)):
        y1 = h if yi == 2 else (yi + 1) * (h // 3)
        for xi, x0 in enumerate((0, w // 3, 2 * w // 3)):
            x1 = w if xi == 2 else (xi + 1) * (w // 3)
            scores[f"cell_{yi}_{xi}"] = float(hmap[y0:y1, x0:x1].sum() / total)
    # Prefer not all mass in center cell
    scores["center_mass"] = scores.get("cell_1_1", 0.0)
    scores["edge_mass"] = 1.0 - scores["center_mass"]
    return scores
