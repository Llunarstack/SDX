"""Split / join RGBA channels as separate L-mode images."""

from __future__ import annotations

from PIL import Image


def split_rgba(img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    r, g, b, a = img.convert("RGBA").split()
    return r, g, b, a


def join_rgba(r: Image.Image, g: Image.Image, b: Image.Image, a: Image.Image | None = None) -> Image.Image:
    if a is None:
        a = Image.new("L", r.size, 255)
    return Image.merge("RGBA", (r.convert("L"), g.convert("L"), b.convert("L"), a.convert("L")))
