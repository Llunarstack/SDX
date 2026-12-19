"""Genesis wave 702: ensure_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.ensure_stereo import ensure_stereo


def test_ensure_stereo():
    y = ensure_stereo(np.ones(4, dtype=np.float32))
    assert y.shape == (2, 4)
