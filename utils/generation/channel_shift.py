"""Shift RGB channels independently (pixels)."""

from __future__ import annotations

from PIL import Image


def channel_shift(
    image: Image.Image,
    *,
    r: tuple[int, int] = (0, 0),
    g: tuple[int, int] = (0, 0),
    b: tuple[int, int] = (0, 0),
) -> Image.Image:
    img = image.convert("RGB")
    rr, gg, bb = img.split()
    rr = rr.transform(img.size, Image.Transform.AFFINE, (1, 0, -int(r[0]), 0, 1, -int(r[1])))
    gg = gg.transform(img.size, Image.Transform.AFFINE, (1, 0, -int(g[0]), 0, 1, -int(g[1])))
    bb = bb.transform(img.size, Image.Transform.AFFINE, (1, 0, -int(b[0]), 0, 1, -int(b[1])))
    return Image.merge("RGB", (rr, gg, bb))
