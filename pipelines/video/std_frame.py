"""Per-pixel standard deviation across frames (motion heatmap proxy)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def std_frame(frames: Sequence[Image.Image]) -> Image.Image:
    if not frames:
        raise ValueError("frames must be non-empty")
    size = frames[0].size
    stack = np.stack(
        [np.asarray(f.convert("RGB").resize(size), dtype=np.float32) for f in frames],
        axis=0,
    )
    std = np.std(stack, axis=0)
    # Scale for visibility
    mx = float(std.max()) or 1.0
    out = (std / mx * 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
