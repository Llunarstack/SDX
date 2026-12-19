"""Population std of numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.var_frames import var_frames


def std_frames(frames: Sequence[float]) -> float:
    return math.sqrt(var_frames(frames))
