"""Resize preserving aspect to a target width."""

from __future__ import annotations

from PIL import Image


def fit_width(image: Image.Image, width: int) -> Image.Image:
    img = image.convert("RGB")
    w = max(1, int(width))
    h = max(1, int(round(img.height * (w / img.width))))
    return img.resize((w, h), Image.Resampling.LANCZOS)
