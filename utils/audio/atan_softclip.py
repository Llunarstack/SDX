"""Arctangent soft clipper."""

from __future__ import annotations

import numpy as np


def atan_softclip(x: np.ndarray, *, drive: float = 1.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    d = max(1e-6, float(drive))
    return (np.arctan(a * d) * (2.0 / np.pi)).astype(np.float32)
