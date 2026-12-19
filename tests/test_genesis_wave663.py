"""Genesis wave 663: hard_clip_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.hard_clip_stereo import hard_clip_stereo


def test_hard_clip_stereo():
    x = np.array([[1.5, -2.0], [0.5, 0.0]], dtype=np.float32)
    y = hard_clip_stereo(x, peak=1.0)
    assert y[0].tolist() == [1.0, -1.0]
