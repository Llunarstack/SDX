"""Focus peaking overlay: highlight high-frequency edges for focus QC."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.generation.edge_detect import edge_detect


def focus_peak(
    image: Image.Image,
    *,
    threshold: float = 0.35,
    color: tuple[int, int, int] = (255, 40, 40),
) -> Image.Image:
    edges = np.asarray(edge_detect(image).convert("L"), dtype=np.float32) / 255.0
    base = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    mask = edges >= threshold
    base[mask] = np.array(color, dtype=np.uint8)
    return Image.fromarray(base, mode="RGB")


def focus_score(image: Image.Image) -> float:
    edges = np.asarray(edge_detect(image).convert("L"), dtype=np.float32) / 255.0
    return float(edges.mean())
