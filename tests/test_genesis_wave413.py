"""Genesis wave 413: rms."""

from __future__ import annotations

import numpy as np
from utils.audio.rms import rms


def test_rms():
    assert abs(rms(np.ones(100)) - 1.0) < 1e-9
