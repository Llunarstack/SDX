"""Genesis wave 407: reshape channels."""

from __future__ import annotations

import numpy as np
from utils.audio.reshape_channels import as_mono, as_stereo


def test_reshape_channels():
    x = np.ones(8, dtype=np.float32)
    assert as_stereo(x).shape == (2, 8)
    assert as_mono(as_stereo(x)).shape == (8,)
