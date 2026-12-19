"""Mirror / reflect padding for outpainting canvas prep."""

from __future__ import annotations

from PIL import Image


def mirror_pad(
    image: Image.Image,
    *,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w + left + right, h + top + bottom))
    canvas.paste(img, (left, top))
    # Left
    if left > 0:
        strip = img.crop((0, 0, min(left, w), h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas.paste(strip.resize((left, h), Image.Resampling.NEAREST), (0, top))
    if right > 0:
        strip = img.crop((max(0, w - right), 0, w, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas.paste(strip.resize((right, h), Image.Resampling.NEAREST), (left + w, top))
    # Refresh full content region for vertical pads
    core = canvas.crop((0, top, canvas.size[0], top + h))
    if top > 0:
        strip = core.transpose(Image.Transpose.FLIP_TOP_BOTTOM).crop((0, 0, core.size[0], top))
        canvas.paste(strip, (0, 0))
    if bottom > 0:
        strip = core.transpose(Image.Transpose.FLIP_TOP_BOTTOM).crop((0, max(0, h - bottom), core.size[0], h))
        # If crop shorter, resize
        strip = strip.resize((core.size[0], bottom), Image.Resampling.NEAREST)
        canvas.paste(strip, (0, top + h))
    return canvas
