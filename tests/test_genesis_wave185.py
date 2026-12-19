"""Genesis wave 185: clip detect."""

from __future__ import annotations

import numpy as np
from utils.audio.clip_detect import detect_clipping


def test_clip_detect():
    x = np.array([0.0, 0.5, 1.0, -1.0], dtype=np.float32)
    r = detect_clipping(x, thresh=0.999)
    assert r.n_clipped == 2 and r.peak == 1.0
