"""Proxy HDR merge: weighted average of exposures (not true HDR)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def hdr_merge_proxy(frames: Sequence[Image.Image], *, weights: Sequence[float] | None = None) -> Image.Image:
    if not frames:
        raise ValueError("frames must be non-empty")
    size = frames[0].size
    arrays = [np.asarray(f.convert("RGB").resize(size), dtype=np.float32) for f in frames]
    if weights is None:
        w = [1.0] * len(arrays)
    else:
        w = [float(x) for x in weights]
        if len(w) != len(arrays):
            raise ValueError("weights length must match frames")
    total_w = sum(w) or 1.0
    acc = sum(a * wi for a, wi in zip(arrays, w, strict=True)) / total_w
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB")
