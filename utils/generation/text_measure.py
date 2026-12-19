"""Measure rendered text size with Pillow default/truetype fonts."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def measure_text(
    text: str,
    *,
    font_size: int = 16,
    font_path: str | None = None,
) -> tuple[int, int]:
    """Return ``(width, height)`` of ``text``."""
    if font_path:
        font = ImageFont.truetype(font_path, font_size)
    else:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
    img = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])
