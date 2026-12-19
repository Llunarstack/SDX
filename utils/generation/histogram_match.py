"""Histogram matching for Style DNA / grade transfer between images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _match_channel(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    src = source.astype(np.float64).ravel()
    ref = reference.astype(np.float64).ravel()
    src_values, src_idx, src_counts = np.unique(src, return_inverse=True, return_counts=True)
    ref_values, ref_counts = np.unique(ref, return_counts=True)
    src_cdf = np.cumsum(src_counts).astype(np.float64)
    src_cdf /= src_cdf[-1]
    ref_cdf = np.cumsum(ref_counts).astype(np.float64)
    ref_cdf /= ref_cdf[-1]
    interp = np.interp(src_cdf, ref_cdf, ref_values)
    return interp[src_idx].reshape(source.shape)


def match_histogram(image: Image.Image, reference: Image.Image) -> Image.Image:
    src = np.asarray(image.convert("RGB"), dtype=np.uint8)
    ref = np.asarray(reference.convert("RGB").resize(image.size, Image.Resampling.LANCZOS), dtype=np.uint8)
    out = np.zeros_like(src)
    for c in range(3):
        out[..., c] = np.clip(_match_channel(src[..., c], ref[..., c]), 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")
