"""Resize preserving aspect to a target height."""

from __future__ import annotations

from PIL import Image


def fit_height(image: Image.Image, height: int) -> Image.Image:
    img = image.convert("RGB")
    h = max(1, int(height))
    w = max(1, int(round(img.width * (h / img.height))))
    return img.resize((w, h), Image.Resampling.LANCZOS)
