"""Product ignoring non-finite values (empty→0)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def safe_product_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    if not vals:
        return 0.0
    prod = 1.0
    for v in vals:
        prod *= v
    return prod
