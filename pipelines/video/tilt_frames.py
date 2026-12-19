"""Vertical tilt (pan vertically) across a tall image."""

from __future__ import annotations

from PIL import Image


def tilt_frames(
    image: Image.Image,
    *,
    view_height: int,
    steps: int = 8,
) -> list[Image.Image]:
    img = image.convert("RGB")
    w, h = img.size
    vh = max(1, min(int(view_height), h))
    n = max(2, int(steps))
    max_y = max(0, h - vh)
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        y = int(round(max_y * t))
        out.append(img.crop((0, y, w, y + vh)))
    return out
