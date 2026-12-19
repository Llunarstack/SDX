"""Report channel count for audio arrays."""

from __future__ import annotations

import numpy as np


def n_channels(x: np.ndarray) -> int:
    a = np.asarray(x)
    if a.ndim == 1:
        return 1
    if a.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got {a.shape}")
    if a.shape[0] in (1, 2) and a.shape[0] < a.shape[-1]:
        return int(a.shape[0])
    if a.shape[1] in (1, 2):
        return int(a.shape[1])
    return int(a.shape[0])
