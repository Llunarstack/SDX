"""Convert RMS amplitude to dBFS (ref=1.0)."""

from __future__ import annotations

import math


def rms_to_db(rms: float, eps: float = 1e-12) -> float:
    return 20.0 * math.log10(max(float(rms), float(eps)))
