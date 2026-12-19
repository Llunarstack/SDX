"""Tile an image by mirroring neighbors (seamless-ish expand)."""

from __future__ import annotations

from PIL import Image


def mirror_tile(img: Image.Image, *, tiles_x: int = 2, tiles_y: int = 2) -> Image.Image:
    if tiles_x < 1 or tiles_y < 1:
        raise ValueError("tiles must be >= 1")
    base = img.convert("RGB")
    w, h = base.size
    canvas = Image.new("RGB", (w * tiles_x, h * tiles_y))
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            tile = base
            if tx % 2:
                tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if ty % 2:
                tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            canvas.paste(tile, (tx * w, ty * h))
    return canvas
