"""Channel / full invert helpers."""

from __future__ import annotations

from PIL import Image, ImageOps


def invert(image: Image.Image) -> Image.Image:
    return ImageOps.invert(image.convert("RGB"))


def invert_luma_keep_chroma(image: Image.Image) -> Image.Image:
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    y = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    y_inv = 255.0 - y
    scale = (y_inv / np.maximum(y, 1.0))[..., None]
    out = np.clip(arr * scale, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")
