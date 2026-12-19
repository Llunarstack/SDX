"""Genesis wave 585: mono_to_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.mono_to_stereo import mono_to_stereo


def test_mono_to_stereo():
    y = mono_to_stereo(np.array([1.0, 2.0], dtype=np.float32))
    assert y.shape == (2, 2)
    assert y[0].tolist() == y[1].tolist()
