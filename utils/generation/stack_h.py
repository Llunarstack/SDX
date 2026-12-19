"""Stack images horizontally or vertically with optional gap."""

from __future__ import annotations

from PIL import Image


def stack_h(images: list[Image.Image], *, gap: int = 0, bg: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    if not images:
        raise ValueError("need images")
    rgb = [im.convert("RGB") for im in images]
    h = max(im.height for im in rgb)
    w = sum(im.width for im in rgb) + gap * (len(rgb) - 1)
    canvas = Image.new("RGB", (w, h), bg)
    x = 0
    for im in rgb:
        canvas.paste(im, (x, (h - im.height) // 2))
        x += im.width + gap
    return canvas


def stack_v(images: list[Image.Image], *, gap: int = 0, bg: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    if not images:
        raise ValueError("need images")
    rgb = [im.convert("RGB") for im in images]
    w = max(im.width for im in rgb)
    h = sum(im.height for im in rgb) + gap * (len(rgb) - 1)
    canvas = Image.new("RGB", (w, h), bg)
    y = 0
    for im in rgb:
        canvas.paste(im, ((w - im.width) // 2, y))
        y += im.height + gap
    return canvas
