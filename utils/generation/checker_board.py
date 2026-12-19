"""Generate a checkerboard calibration plate."""

from __future__ import annotations

from PIL import Image, ImageDraw


def checkerboard(
    width: int,
    height: int,
    *,
    cell: int = 8,
    a: tuple[int, int, int] = (240, 240, 240),
    b: tuple[int, int, int] = (40, 40, 40),
) -> Image.Image:
    if cell <= 0:
        raise ValueError("cell must be positive")
    img = Image.new("RGB", (width, height), a)
    draw = ImageDraw.Draw(img)
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if ((x // cell) + (y // cell)) % 2:
                draw.rectangle([x, y, min(x + cell - 1, width - 1), min(y + cell - 1, height - 1)], fill=b)
    return img
