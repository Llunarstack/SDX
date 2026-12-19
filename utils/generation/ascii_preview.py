"""ASCII art preview of an image for terminal / council notes."""

from __future__ import annotations

from PIL import Image

_CHARS = " .:-=+*#%@"


def to_ascii(image: Image.Image, *, width: int = 64) -> str:
    img = image.convert("L")
    w, h = img.size
    aspect = h / max(1, w)
    height = max(1, int(width * aspect * 0.55))
    img = img.resize((width, height), Image.Resampling.BILINEAR)
    pixels = list(img.tobytes())
    lines = []
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        lines.append("".join(_CHARS[min(len(_CHARS) - 1, p * len(_CHARS) // 256)] for p in row))
    return "\n".join(lines)
