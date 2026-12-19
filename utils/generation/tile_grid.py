"""Split an image into a regular tile grid (with optional overlap)."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class Tile:
    row: int
    col: int
    box: tuple[int, int, int, int]  # left, top, right, bottom
    image: Image.Image


def iter_tiles(
    img: Image.Image,
    *,
    tile: int = 256,
    overlap: int = 0,
) -> list[Tile]:
    if tile <= 0:
        raise ValueError("tile must be positive")
    if overlap < 0 or overlap >= tile:
        raise ValueError("overlap must be in [0, tile)")
    w, h = img.size
    step = tile - overlap
    tiles: list[Tile] = []
    row = 0
    y = 0
    while y < h:
        col = 0
        x = 0
        y2 = min(y + tile, h)
        while x < w:
            x2 = min(x + tile, w)
            box = (x, y, x2, y2)
            tiles.append(Tile(row=row, col=col, box=box, image=img.crop(box)))
            if x2 >= w:
                break
            x += step
            col += 1
        if y2 >= h:
            break
        y += step
        row += 1
    return tiles


def merge_tiles(
    tiles: list[Tile],
    *,
    size: tuple[int, int],
    mode: str = "RGB",
) -> Image.Image:
    """Paste tiles back by box (later tiles win on overlap)."""
    canvas = Image.new(mode, size)
    for t in tiles:
        canvas.paste(t.image, t.box[:2])
    return canvas
