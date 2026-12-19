"""Apply DC blocker to each channel of (2,N) stereo."""

from __future__ import annotations

import numpy as np

from utils.audio.dc_block import dc_block


def dc_block_stereo(x: np.ndarray, *, r: float = 0.995) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError("expected (2, N) stereo")
    return np.stack([dc_block(a[0], r=r), dc_block(a[1], r=r)], axis=0)
