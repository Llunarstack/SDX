"""Genesis wave 687: interleave/deinterleave stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.deinterleave_stereo import deinterleave_stereo
from utils.audio.interleave_stereo import interleave_stereo


def test_interleave_roundtrip():
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y = deinterleave_stereo(interleave_stereo(x))
    assert np.allclose(x, y)
