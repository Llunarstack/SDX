"""RMS of numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence


def rms_frames_num(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames]
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / float(len(vals)))
