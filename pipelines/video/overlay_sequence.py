"""Alpha-composite overlay frames onto base frames (paired)."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image


def overlay_sequence(
    base: Sequence[Image.Image],
    overlay: Sequence[Image.Image],
    *,
    opacity: float = 1.0,
) -> list[Image.Image]:
    a = float(min(1.0, max(0.0, opacity)))
    n = min(len(base), len(overlay))
    out: list[Image.Image] = []
    for i in range(n):
        b = base[i].convert("RGBA")
        o = overlay[i].convert("RGBA").resize(b.size, Image.Resampling.BILINEAR)
        if a < 1.0:
            arr = np_alpha(o, a)
            o = arr
        out.append(Image.alpha_composite(b, o).convert("RGB"))
    return out


def np_alpha(img: Image.Image, a: float) -> Image.Image:
    import numpy as np

    arr = np.asarray(img, dtype=np.float32)
    arr[..., 3] *= a
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
