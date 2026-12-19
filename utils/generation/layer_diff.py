"""Layer diff v0: visualize pixel deltas between two composites / layer versions."""

from __future__ import annotations

import numpy as np
from PIL import Image


def abs_diff(a: Image.Image, b: Image.Image, *, amplify: float = 4.0) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32)
    d = np.clip(np.abs(aa - bb) * amplify, 0, 255).astype(np.uint8)
    return Image.fromarray(d, mode="RGB")


def change_mask(a: Image.Image, b: Image.Image, *, threshold: float = 12.0) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32)
    mag = np.abs(aa - bb).mean(axis=2)
    m = (mag >= threshold).astype(np.uint8) * 255
    return Image.fromarray(m, mode="L")


def change_ratio(a: Image.Image, b: Image.Image, *, threshold: float = 12.0) -> float:
    m = np.asarray(change_mask(a, b, threshold=threshold))
    return float((m > 0).mean())
