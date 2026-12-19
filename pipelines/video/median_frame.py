"""Per-pixel median across frames (temporal denoise)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def median_frame(frames: Sequence[Image.Image]) -> Image.Image:
    if not frames:
        raise ValueError("frames must be non-empty")
    size = frames[0].size
    stack = np.stack(
        [np.asarray(f.convert("RGB").resize(size), dtype=np.uint8) for f in frames],
        axis=0,
    )
    med = np.median(stack, axis=0).astype(np.uint8)
    return Image.fromarray(med, mode="RGB")
