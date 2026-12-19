"""Draw filled rectangles onto RGB canvases."""

from __future__ import annotations

from PIL import Image, ImageDraw


def fill_rect(
    image: Image.Image,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle(list(box), fill=color)
    return out
