"""Aggregate mean luma curve across a frame sequence."""

from __future__ import annotations

import numpy as np
from PIL import Image


def frame_luma_curve(frames: list[Image.Image]) -> list[float]:
    out: list[float] = []
    for fr in frames:
        arr = np.asarray(fr.convert("RGB"), dtype=np.float32)
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        out.append(float(luma.mean()))
    return out
