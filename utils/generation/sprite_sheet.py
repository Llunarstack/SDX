"""Pack frames into a sprite sheet grid."""

from __future__ import annotations

import math

from PIL import Image


def pack_sprites(
    frames: list[Image.Image],
    *,
    cols: int | None = None,
    pad: int = 0,
    bg: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    if not frames:
        raise ValueError("need frames")
    tw, th = frames[0].size
    n = len(frames)
    cols = cols or max(1, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / cols))
    sheet = Image.new("RGB", (cols * tw + pad * (cols + 1), rows * th + pad * (rows + 1)), bg)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        sheet.paste(fr.convert("RGB").resize((tw, th), Image.Resampling.NEAREST), (x, y))
    return sheet
