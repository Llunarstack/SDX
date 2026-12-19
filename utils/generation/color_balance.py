"""Shadows/midtones/highlights color balance (Lift/Gamma/Gain-ish)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def color_balance(
    image: Image.Image,
    *,
    lift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gamma: tuple[float, float, float] = (1.0, 1.0, 1.0),
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lift_a = np.array(lift, dtype=np.float32)
    gamma_a = np.array(gamma, dtype=np.float32)
    gain_a = np.array(gain, dtype=np.float32)
    x = np.clip(arr + lift_a, 0, 1)
    # gamma per channel
    x = np.power(np.clip(x, 1e-6, 1.0), 1.0 / np.clip(gamma_a, 1e-3, 10.0))
    x = np.clip(x * gain_a, 0, 1)
    return Image.fromarray((x * 255).astype(np.uint8), mode="RGB")
