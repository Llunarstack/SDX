"""Infinite hidden canvas v0: expand image bounds with edge-aware fill placeholders.

Does not hallucinate high-quality content — pads / mirrors / edge-extend so moves
don't leave empty holes until a neural outpaint pass runs.
"""

from __future__ import annotations

from PIL import Image


def expand(
    image: Image.Image,
    *,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    mode: str = "edge",  # edge | mirror | solid
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    nw, nh = w + left + right, h + top + bottom
    if mode == "solid":
        canvas = Image.new("RGB", (nw, nh), fill)
        canvas.paste(img, (left, top))
        return canvas
    if mode == "mirror":
        canvas = Image.new("RGB", (nw, nh))
        canvas.paste(img, (left, top))
        # Simple mirror strips
        if left:
            strip = img.crop((0, 0, min(left, w), h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            canvas.paste(strip.resize((left, h)), (0, top))
        if right:
            strip = img.crop((max(0, w - right), 0, w, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            canvas.paste(strip.resize((right, h)), (left + w, top))
        if top:
            strip = canvas.crop((0, top, nw, top + min(top, h))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            canvas.paste(strip.resize((nw, top)), (0, 0))
        if bottom:
            strip = canvas.crop((0, max(top, nh - bottom - min(bottom, h)), nw, nh - bottom)).transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )
            canvas.paste(strip.resize((nw, bottom)), (0, top + h))
        return canvas
    # edge replicate via Pillow's EDGE pad using crop of 1px borders
    canvas = Image.new("RGB", (nw, nh))
    canvas.paste(img, (left, top))
    if left:
        col = img.crop((0, 0, 1, h)).resize((left, h))
        canvas.paste(col, (0, top))
    if right:
        col = img.crop((w - 1, 0, w, h)).resize((right, h))
        canvas.paste(col, (left + w, top))
    if top:
        row = canvas.crop((0, top, nw, top + 1)).resize((nw, top))
        canvas.paste(row, (0, 0))
    if bottom:
        row = canvas.crop((0, top + h - 1, nw, top + h)).resize((nw, bottom))
        canvas.paste(row, (0, top + h))
    return canvas
