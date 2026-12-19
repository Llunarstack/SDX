"""Hard-light blend (overlay with layers swapped)."""

from __future__ import annotations

from PIL import Image

from utils.generation.overlay_blend import overlay_blend


def hard_light(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return overlay_blend(overlay.resize(base.size, Image.Resampling.BILINEAR), base)
