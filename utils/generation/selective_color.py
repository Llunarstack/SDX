"""Boost one RGB channel while leaving others."""

from __future__ import annotations

import numpy as np
from PIL import Image


def selective_color(
    image: Image.Image,
    *,
    channel: str = "r",
    amount: float = 1.25,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    ch = str(channel).strip().lower()[:1]
    idx = {"r": 0, "g": 1, "b": 2}.get(ch, 0)
    arr[..., idx] = np.clip(arr[..., idx] * float(amount), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")
