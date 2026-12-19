"""Contact sheet builder for multi-hypothesis / batch sample review."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def build_contact_sheet(
    images: list[Image.Image],
    *,
    cols: int | None = None,
    thumb: int = 256,
    pad: int = 8,
    labels: list[str] | None = None,
    bg: tuple[int, int, int] = (20, 20, 20),
) -> Image.Image:
    if not images:
        raise ValueError("need images")
    n = len(images)
    cols = cols or max(1, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / cols))
    cell = thumb + pad * 2
    label_h = 18 if labels else 0
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label_h)), bg)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x, y = c * cell + pad, r * (cell + label_h) + pad
        thumb_img = img.convert("RGB").copy()
        thumb_img.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
        ox = x + (thumb - thumb_img.size[0]) // 2
        oy = y + (thumb - thumb_img.size[1]) // 2
        sheet.paste(thumb_img, (ox, oy))
        if labels and i < len(labels):
            draw.text((x, y + thumb + 2), labels[i][:40], fill=(220, 220, 220), font=font)
    return sheet


def save_contact_sheet(path: str | Path, images: list[Image.Image], **kwargs) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_contact_sheet(images, **kwargs).save(out)
    return out
