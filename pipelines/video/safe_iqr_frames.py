"""IQR ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.iqr_frames import iqr_frames


def safe_iqr_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return iqr_frames(vals)
