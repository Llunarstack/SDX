"""Ken Burns: combined slow zoom + pan over steps."""

from __future__ import annotations

from PIL import Image


def ken_burns(
    image: Image.Image,
    *,
    steps: int = 12,
    start_scale: float = 1.0,
    end_scale: float = 1.25,
    start_xy: tuple[float, float] = (0.5, 0.5),
    end_xy: tuple[float, float] = (0.5, 0.5),
) -> list[Image.Image]:
    img = image.convert("RGB")
    w, h = img.size
    n = max(2, int(steps))
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        scale = float(start_scale) + (float(end_scale) - float(start_scale)) * t
        cx = float(start_xy[0]) + (float(end_xy[0]) - float(start_xy[0])) * t
        cy = float(start_xy[1]) + (float(end_xy[1]) - float(start_xy[1])) * t
        vw = max(1, int(round(w / scale)))
        vh = max(1, int(round(h / scale)))
        left = int(round(cx * w - vw / 2))
        top = int(round(cy * h - vh / 2))
        left = max(0, min(left, w - vw))
        top = max(0, min(top, h - vh))
        crop = img.crop((left, top, left + vw, top + vh))
        out.append(crop.resize((w, h), Image.Resampling.BILINEAR))
    return out
