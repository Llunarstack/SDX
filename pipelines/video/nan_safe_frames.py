"""Replace non-finite numeric frames with fill."""

from __future__ import annotations

import math
from collections.abc import Sequence


def nan_safe_frames(frames: Sequence[float], fill: float = 0.0) -> list[float]:
    f = float(fill)
    out: list[float] = []
    for x in frames:
        v = float(x)
        out.append(f if not math.isfinite(v) else v)
    return out
