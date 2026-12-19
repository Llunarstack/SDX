"""Grow / shrink binary masks (morphological dilate/erode via max/min filters)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _as_mask(mask: Image.Image | np.ndarray, thresh: int = 128) -> np.ndarray:
    if isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"))
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
    return (arr >= thresh).astype(np.uint8)


def grow_mask(mask: Image.Image | np.ndarray, *, pixels: int = 1, thresh: int = 128) -> Image.Image:
    """Dilate (pixels>0) or erode (pixels<0) a mask; ``pixels==0`` copies."""
    m = _as_mask(mask, thresh)
    if pixels == 0:
        return Image.fromarray(m * 255, mode="L")
    rad = abs(int(pixels))
    h, w = m.shape
    out = m.copy()
    # separable box max/min
    for _ in range(rad):
        padded = np.pad(out, 1, mode="edge")
        if pixels > 0:
            stacked = np.stack(
                [
                    padded[:-2, 1:-1],
                    padded[1:-1, 1:-1],
                    padded[2:, 1:-1],
                    padded[1:-1, :-2],
                    padded[1:-1, 2:],
                ],
                axis=0,
            )
            out = stacked.max(axis=0).astype(np.uint8)
        else:
            stacked = np.stack(
                [
                    padded[:-2, 1:-1],
                    padded[1:-1, 1:-1],
                    padded[2:, 1:-1],
                    padded[1:-1, :-2],
                    padded[1:-1, 2:],
                ],
                axis=0,
            )
            out = stacked.min(axis=0).astype(np.uint8)
        assert out.shape == (h, w)
    return Image.fromarray(out * 255, mode="L")
