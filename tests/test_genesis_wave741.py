"""Genesis wave 741: clip_count."""

from __future__ import annotations

import numpy as np
from utils.audio.clip_count import clip_count


def test_clip_count():
    x = np.array([0.5, 1.0, -1.2, 0.0], dtype=np.float32)
    assert clip_count(x, threshold=1.0) == 2
