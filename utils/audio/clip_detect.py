"""Detect sample clipping in float waveforms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class ClipReport:
    n_samples: int
    n_clipped: int
    peak: float
    ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_clipping(x: np.ndarray, *, thresh: float = 0.999) -> ClipReport:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return ClipReport(0, 0, 0.0, 0.0)
    peak = float(np.max(np.abs(a)))
    n_clipped = int(np.sum(np.abs(a) >= thresh))
    return ClipReport(n_samples=int(a.size), n_clipped=n_clipped, peak=peak, ratio=n_clipped / a.size)
