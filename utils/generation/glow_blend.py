"""Glow blend (screen of blurred overlay onto base)."""

from __future__ import annotations

from PIL import Image, ImageFilter

from utils.generation.screen_blend import screen_blend


def glow_blend(base: Image.Image, overlay: Image.Image, *, radius: float = 2.0) -> Image.Image:
    blur = (
        overlay.convert("RGB")
        .resize(base.size, Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=radius))
    )
    return screen_blend(base.convert("RGB"), blur)
