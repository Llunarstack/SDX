"""Zoom into center of a frame over N steps."""

from __future__ import annotations

from PIL import Image


def zoom_frames(frame: Image.Image, *, steps: int = 8, end_scale: float = 1.5) -> list[Image.Image]:
    img = frame.convert("RGB")
    w, h = img.size
    n = max(2, int(steps))
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        scale = 1.0 + (float(end_scale) - 1.0) * t
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        big = img.resize((nw, nh), Image.Resampling.BILINEAR)
        left = (nw - w) // 2
        top = (nh - h) // 2
        out.append(big.crop((left, top, left + w, top + h)))
    return out
