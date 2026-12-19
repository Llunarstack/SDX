"""Simple debug text box on an image (not FreeType typography engine)."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def draw_text_box(
    image: Image.Image,
    text: str,
    *,
    xy: tuple[int, int] = (8, 8),
    fill: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int] | None = (0, 0, 0),
) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    bbox = draw.textbbox(xy, text, font=font)
    if bg is not None:
        draw.rectangle(bbox, fill=bg)
    draw.text(xy, text, fill=fill, font=font)
    return out
