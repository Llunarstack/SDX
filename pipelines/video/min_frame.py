"""Per-pixel min composite across frames."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def min_frame(frames: Sequence[Image.Image]) -> Image.Image:
    if not frames:
        raise ValueError("frames must be non-empty")
    size = frames[0].size
    acc = np.asarray(frames[0].convert("RGB").resize(size), dtype=np.uint8)
    for frame in frames[1:]:
        arr = np.asarray(frame.convert("RGB").resize(size), dtype=np.uint8)
        acc = np.minimum(acc, arr)
    return Image.fromarray(acc, mode="RGB")
