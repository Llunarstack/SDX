"""Semantic compute allocation v0: spend more refinement where content matters.

Produces a spatial weight map from masks / saliency proxies for guiding tiled
refine, adaptive denoise strength, or critic crops.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def importance_map(
    size: tuple[int, int],
    masks: list[Image.Image] | None = None,
    *,
    center_bias: float = 0.25,
    edge_boost: Image.Image | None = None,
) -> np.ndarray:
    """Return HxW float weights in roughly [0,1]."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = np.sqrt(((yy - cy) / max(1, h)) ** 2 + ((xx - cx) / max(1, w)) ** 2)
    base = (1.0 - dist).clip(0, 1) * float(center_bias)
    if masks:
        acc = np.zeros((h, w), dtype=np.float32)
        for m in masks:
            arr = np.asarray(m.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            acc = np.maximum(acc, arr)
        base = np.maximum(base, acc)
    if edge_boost is not None:
        e = edge_boost.convert("L").resize((w, h), Image.Resampling.BILINEAR)
        e = e.filter(ImageFilter.FIND_EDGES)
        ea = np.asarray(e, dtype=np.float32) / 255.0
        base = np.maximum(base, ea * 0.8)
    mx = float(base.max()) or 1.0
    return (base / mx).astype(np.float32)


def allocate_steps(total_steps: int, importance: np.ndarray, *, min_frac: float = 0.35) -> dict[str, float]:
    """Summarize how much of a step budget should target high-importance regions."""
    mean_imp = float(importance.mean())
    high = float((importance >= 0.6).mean())
    return {
        "total_steps": float(total_steps),
        "mean_importance": mean_imp,
        "high_importance_frac": high,
        "recommended_refine_frac": max(min_frac, min(0.9, 0.3 + high)),
    }
