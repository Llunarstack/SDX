"""Checkerboard transparency preview background."""

from __future__ import annotations

from PIL import Image, ImageDraw


def checkerboard(size: tuple[int, int], *, cell: int = 8, c1=(180, 180, 180), c2=(220, 220, 220)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(img)
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            if ((x // cell) + (y // cell)) % 2:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=c2)
    return img


def composite_over_checker(rgba: Image.Image, *, cell: int = 8) -> Image.Image:
    bg = checkerboard(rgba.size, cell=cell).convert("RGBA")
    return Image.alpha_composite(bg, rgba.convert("RGBA")).convert("RGB")
