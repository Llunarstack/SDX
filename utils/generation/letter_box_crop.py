"""Detect and remove near-black letterbox bars."""

from __future__ import annotations

import numpy as np
from PIL import Image


def detect_letterbox(image: Image.Image, *, thresh: float = 8.0) -> tuple[int, int, int, int]:
    """Return content bbox (x0,y0,x1,y1)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    luma = arr.mean(axis=2)
    h, w = luma.shape
    rows = luma.mean(axis=1)
    cols = luma.mean(axis=0)
    y_idx = np.where(rows > thresh)[0]
    x_idx = np.where(cols > thresh)[0]
    if len(y_idx) == 0 or len(x_idx) == 0:
        return 0, 0, w, h
    return int(x_idx[0]), int(y_idx[0]), int(x_idx[-1] + 1), int(y_idx[-1] + 1)


def crop_letterbox(image: Image.Image, *, thresh: float = 8.0) -> Image.Image:
    box = detect_letterbox(image, thresh=thresh)
    return image.crop(box)
