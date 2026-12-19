"""Approximate color temperature shift (warm/cool)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def color_temperature(image: Image.Image, *, kelvin_delta: float = 0.0) -> Image.Image:
    """Positive delta warms (more red/yellow); negative cools (more blue)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    t = float(kelvin_delta) / 1000.0
    r = arr[..., 0] + 30.0 * t
    g = arr[..., 1] + 10.0 * t
    b = arr[..., 2] - 30.0 * t
    out = np.stack([r, g, b], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
