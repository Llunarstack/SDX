"""Energy ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence


def safe_energy_frames(frames: Sequence[float]) -> float:
    return sum(float(x) * float(x) for x in frames if math.isfinite(float(x)))
