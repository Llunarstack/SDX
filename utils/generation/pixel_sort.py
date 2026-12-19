"""Sort pixels in each row by luminance (glitch aesthetic)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def pixel_sort(image: Image.Image, *, threshold: int = 100) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    lum = arr.astype(np.int16).sum(axis=2)
    thr = int(threshold) * 3
    for y in range(arr.shape[0]):
        row = arr[y]
        mask = lum[y] >= thr
        if not mask.any():
            continue
        idxs = np.flatnonzero(mask)
        start, end = int(idxs[0]), int(idxs[-1]) + 1
        segment = row[start:end]
        order = np.argsort(segment.astype(np.int16).sum(axis=1))
        row[start:end] = segment[order]
    return Image.fromarray(arr, mode="RGB")
