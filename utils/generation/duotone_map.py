"""Alias-friendly duotone with hex-like RGB ints."""

from __future__ import annotations

from PIL import Image

from utils.generation.duotone import duotone


def duotone_map(
    image: Image.Image,
    *,
    shadow_rgb: tuple[int, int, int] = (10, 20, 40),
    highlight_rgb: tuple[int, int, int] = (240, 220, 180),
) -> Image.Image:
    return duotone(image, shadow=shadow_rgb, highlight=highlight_rgb)
