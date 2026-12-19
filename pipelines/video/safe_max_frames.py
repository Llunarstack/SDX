"""Max ignoring non-finite values (empty→0)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def safe_max_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return max(vals) if vals else 0.0
