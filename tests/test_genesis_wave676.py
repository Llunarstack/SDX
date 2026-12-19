"""Genesis wave 676: length_stereo."""

from __future__ import annotations

import numpy as np
from utils.audio.length_stereo import length_stereo


def test_length_stereo():
    assert length_stereo(np.zeros((2, 12), dtype=np.float32)) == 12
