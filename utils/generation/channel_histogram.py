"""Per-channel histograms for proof / immune diagnostics."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_histograms(img: Image.Image, *, bins: int = 16) -> dict[str, list[float]]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    out: dict[str, list[float]] = {}
    for i, name in enumerate("rgb"):
        hist, _ = np.histogram(arr[..., i], bins=bins, range=(0, 256), density=True)
        out[name] = [float(x) for x in hist]
    return out


def hist_l1(a: dict[str, list[float]], b: dict[str, list[float]]) -> float:
    total = 0.0
    for k in "rgb":
        aa, bb = np.asarray(a[k]), np.asarray(b[k])
        total += float(np.abs(aa - bb).sum())
    return total
