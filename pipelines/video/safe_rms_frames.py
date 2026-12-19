"""RMS ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.rms_frames_num import rms_frames_num


def safe_rms_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return rms_frames_num(vals)
