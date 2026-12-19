"""Render a small image as ASCII art string."""

from __future__ import annotations

from PIL import Image

_CHARS = " .:-=+*#%@"


def ascii_art(image: Image.Image, *, width: int = 40) -> str:
    img = image.convert("L")
    w = max(8, int(width))
    h = max(1, int(round(img.height * (w / img.width) * 0.5)))
    small = img.resize((w, h), Image.Resampling.BILINEAR)
    pixels = list(small.get_flattened_data())
    n = len(_CHARS) - 1
    lines: list[str] = []
    for y in range(h):
        row = pixels[y * w : (y + 1) * w]
        lines.append("".join(_CHARS[min(n, int(p / 255 * n))] for p in row))
    return "\n".join(lines)
