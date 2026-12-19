"""Fit image inside a box (contain) or cover a box, returning size + offset."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class Fit:
    size: tuple[int, int]
    offset: tuple[int, int]
    scale: float


def contain(src: tuple[int, int], box: tuple[int, int]) -> Fit:
    sw, sh = src
    bw, bh = box
    if min(sw, sh, bw, bh) <= 0:
        raise ValueError("sizes must be positive")
    scale = min(bw / sw, bh / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    return Fit(size=(nw, nh), offset=((bw - nw) // 2, (bh - nh) // 2), scale=scale)


def cover(src: tuple[int, int], box: tuple[int, int]) -> Fit:
    sw, sh = src
    bw, bh = box
    if min(sw, sh, bw, bh) <= 0:
        raise ValueError("sizes must be positive")
    scale = max(bw / sw, bh / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    return Fit(size=(nw, nh), offset=((bw - nw) // 2, (bh - nh) // 2), scale=scale)


def fit_image(img: Image.Image, box: tuple[int, int], *, mode: str = "contain") -> Image.Image:
    f = contain(img.size, box) if mode == "contain" else cover(img.size, box)
    resized = img.convert("RGB").resize(f.size, Image.Resampling.LANCZOS)
    if mode == "contain":
        canvas = Image.new("RGB", box, (0, 0, 0))
        canvas.paste(resized, f.offset)
        return canvas
    # cover: crop center of oversized resize
    x = max(0, -f.offset[0])
    y = max(0, -f.offset[1])
    return resized.crop((x, y, x + box[0], y + box[1]))
