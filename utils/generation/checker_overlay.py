"""Overlay a semi-transparent checker for transparency preview."""

from __future__ import annotations

from PIL import Image

from utils.generation.checkerboard import checkerboard


def checker_overlay(image: Image.Image, *, cell: int = 8, opacity: float = 0.35) -> Image.Image:
    img = image.convert("RGBA")
    board = checkerboard(img.size, cell=cell).convert("RGBA")
    # Blend checker behind using opacity on the board only in transparent areas
    a = float(min(1.0, max(0.0, opacity)))
    base = Image.new("RGBA", img.size, (0, 0, 0, 0))
    # Reduce board alpha
    bands = list(board.split())
    bands[3] = bands[3].point(lambda p: int(p * a))
    board = Image.merge("RGBA", bands)
    out = Image.alpha_composite(base, board)
    out = Image.alpha_composite(out, img)
    return out.convert("RGB")
