"""True if peak absolute amplitude is below threshold."""

from __future__ import annotations

import numpy as np

from utils.audio.peak import peak


def is_silent(x: np.ndarray, *, threshold: float = 1e-4) -> bool:
    return peak(x) < float(threshold)
