"""Horizontal pan crop across a wide image over N steps."""

from __future__ import annotations

from PIL import Image


def pan_frames(
    image: Image.Image,
    *,
    view_width: int,
    steps: int = 8,
) -> list[Image.Image]:
    img = image.convert("RGB")
    w, h = img.size
    vw = max(1, min(int(view_width), w))
    n = max(2, int(steps))
    max_x = max(0, w - vw)
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        x = int(round(max_x * t))
        out.append(img.crop((x, 0, x + vw, h)))
    return out
