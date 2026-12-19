"""Side-by-side before/after comparison panel."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def compare_panel(
    before: Image.Image,
    after: Image.Image,
    *,
    labels: tuple[str, str] = ("before", "after"),
    pad: int = 8,
) -> Image.Image:
    a = before.convert("RGB")
    b = after.convert("RGB").resize(a.size, Image.Resampling.LANCZOS)
    w, h = a.size
    label_h = 18
    canvas = Image.new("RGB", (w * 2 + pad * 3, h + pad * 2 + label_h), (24, 24, 24))
    canvas.paste(a, (pad, pad + label_h))
    canvas.paste(b, (pad * 2 + w, pad + label_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((pad, 2), labels[0], fill=(220, 220, 220), font=font)
    draw.text((pad * 2 + w, 2), labels[1], fill=(220, 220, 220), font=font)
    return canvas
