"""Linear wipe transition from A to B over N frames."""

from __future__ import annotations

import numpy as np
from PIL import Image


def wipe_frames(a: Image.Image, b: Image.Image, *, steps: int = 8, axis: str = "x") -> list[Image.Image]:
    aa = a.convert("RGB")
    bb = b.convert("RGB").resize(aa.size, Image.Resampling.BILINEAR)
    n = max(2, int(steps))
    wa, ha = aa.size
    a_arr = np.asarray(aa)
    b_arr = np.asarray(bb)
    out: list[Image.Image] = []
    for i in range(n):
        t = i / (n - 1)
        frame = a_arr.copy()
        if axis == "y":
            cut = int(round(t * ha))
            frame[:cut] = b_arr[:cut]
        else:
            cut = int(round(t * wa))
            frame[:, :cut] = b_arr[:, :cut]
        out.append(Image.fromarray(frame, mode="RGB"))
    return out
