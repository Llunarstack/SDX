"""Ensure image is RGB (flatten alpha onto optional background)."""

from __future__ import annotations

from PIL import Image

from utils.generation.rgba_to_rgb import rgba_to_rgb


def ensure_rgb(
    image: Image.Image,
    *,
    bg: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    if image.mode == "RGB":
        return image.copy()
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        return rgba_to_rgb(image, background=bg)
    return image.convert("RGB")
