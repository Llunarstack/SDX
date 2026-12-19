"""Simulate focus pull: blend sharp↔blur over a progress value."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def focus_pull(image: Image.Image, *, t: float = 0.0, radius: float = 5.0) -> Image.Image:
    img = image.convert("RGB")
    u = float(min(1.0, max(0.0, t)))
    if u <= 0:
        return img.copy()
    blur = img.filter(ImageFilter.GaussianBlur(radius=float(radius) * u))
    if u >= 1:
        return blur
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    out = a * (1 - u) + b * u
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
