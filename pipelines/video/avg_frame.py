"""Average a sequence of frames into one mean image."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def avg_frame(frames: Sequence[Image.Image]) -> Image.Image:
    if not frames:
        raise ValueError("frames must be non-empty")
    size = frames[0].size
    acc = np.zeros((*size[::-1], 3), dtype=np.float64)
    for frame in frames:
        acc += np.asarray(frame.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float64)
    acc /= float(len(frames))
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB")
