"""Genesis wave 384: stereo width."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo_width import stereo_width


def test_stereo_width():
    st = np.stack([np.ones(8), -np.ones(8)], axis=0).astype(np.float32)
    mono = stereo_width(st, width=0.0)
    assert abs(float(mono[0, 0] - mono[1, 0])) < 1e-5
