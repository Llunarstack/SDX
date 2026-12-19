"""Convert to grayscale but keep RGB mode (R=G=B)."""

from __future__ import annotations

from PIL import Image

from utils.generation.channel_mean_image import channel_mean_image


def grayscale_rgb(image: Image.Image) -> Image.Image:
    g = channel_mean_image(image)
    return Image.merge("RGB", (g, g, g))
