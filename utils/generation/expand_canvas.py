"""Expand canvas with fill color, keeping original centered."""

from __future__ import annotations

from PIL import Image


def expand_canvas(
    image: Image.Image,
    size: tuple[int, int],
    *,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    img = image.convert("RGB")
    tw, th = int(size[0]), int(size[1])
    canvas = Image.new("RGB", (tw, th), fill)
    x = (tw - img.width) // 2
    y = (th - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas
