"""sRGB ↔ approximate CIE Lab (D65) for perceptual diffs (CPU, no skimage)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(img: Image.Image) -> np.ndarray:
    """Return float Lab array ``(H,W,3)``."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    lin = _srgb_to_linear(rgb)
    # sRGB D65 matrix
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = lin @ m.T
    # D65 white
    white = np.array([0.95047, 1.0, 1.08883])
    x = xyz / white
    eps = 216 / 24389
    kappa = 24389 / 27

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16) / 116)

    fx, fy, fz = f(x[..., 0]), f(x[..., 1]), f(x[..., 2])
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def delta_e76(a: Image.Image, b: Image.Image) -> float:
    """Mean CIE76 ΔE between two images (resized to match ``a`` if needed)."""
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.BILINEAR)
    la, lb = rgb_to_lab(a), rgb_to_lab(b)
    return float(np.sqrt(((la - lb) ** 2).sum(axis=-1)).mean())
