"""Detect solid-color borders for auto-trim (companion to letterbox crop)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def content_bbox(image: Image.Image, *, tol: float = 3.0) -> tuple[int, int, int, int]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    # Compare to corner color
    corner = arr[0, 0]
    diff = np.abs(arr - corner).mean(axis=2)
    mask = diff > tol
    if not mask.any():
        return 0, 0, w, h
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def auto_trim(image: Image.Image, *, tol: float = 3.0) -> Image.Image:
    return image.crop(content_bbox(image, tol=tol))
