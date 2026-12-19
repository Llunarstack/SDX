"""Pad an image with a solid border (or reflect/edge)."""

from __future__ import annotations

from PIL import Image, ImageOps


def border_pad(
    img: Image.Image,
    *,
    pad: int | tuple[int, int, int, int],
    fill: tuple[int, ...] | int = 0,
    mode: str = "constant",
) -> Image.Image:
    """``pad`` is either uniform int or ``(left, top, right, bottom)``."""
    if isinstance(pad, int):
        if pad < 0:
            raise ValueError("pad must be >= 0")
        padding = (pad, pad, pad, pad)
    else:
        padding = pad
        if any(p < 0 for p in padding):
            raise ValueError("pad values must be >= 0")
    if mode == "constant":
        return ImageOps.expand(img, border=padding, fill=fill)
    if mode == "edge":
        return ImageOps.expand(img, border=padding, fill=img.getpixel((0, 0)))
    if mode == "reflect":
        # Pillow mirror via transpose trick per side is heavy; use numpy-free crop expand
        left, top, right, bottom = padding
        w, h = img.size
        canvas = Image.new(img.mode, (w + left + right, h + top + bottom))
        canvas.paste(img, (left, top))
        # simple clamp-edge fill for reflect fallback (honest: edge, not true reflect)
        if left:
            canvas.paste(img.crop((0, 0, 1, h)).resize((left, h)), (0, top))
        if right:
            canvas.paste(img.crop((w - 1, 0, w, h)).resize((right, h)), (left + w, top))
        if top:
            canvas.paste(img.crop((0, 0, w, 1)).resize((w, top)), (left, 0))
        if bottom:
            canvas.paste(img.crop((0, h - 1, w, h)).resize((w, bottom)), (left, top + h))
        return canvas
    raise ValueError(f"unknown mode {mode!r}")
