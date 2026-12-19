"""Genesis wave 602: stereo_width_db."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo_width_db import stereo_width_db


def test_stereo_width_db():
    x = np.array([[1.0, 0.5], [-0.5, 0.25]], dtype=np.float32)
    y = stereo_width_db(x, side_db=6.0)
    assert y.shape == (2, 2)
