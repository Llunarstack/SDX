"""Red/cyan anaglyph from two views (or horizontal shift of one)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def anaglyph(left: Image.Image, right: Image.Image | None = None, *, shift: int = 4) -> Image.Image:
    l_img = left.convert("RGB")
    if right is None:
        r_img = l_img.transform(l_img.size, Image.Transform.AFFINE, (1, 0, -int(shift), 0, 1, 0))
    else:
        r_img = right.convert("RGB").resize(l_img.size, Image.Resampling.BILINEAR)
    l = np.asarray(l_img, dtype=np.uint8)
    r = np.asarray(r_img, dtype=np.uint8)
    out = np.zeros_like(l)
    out[..., 0] = l[..., 0]
    out[..., 1] = r[..., 1]
    out[..., 2] = r[..., 2]
    return Image.fromarray(out, mode="RGB")
