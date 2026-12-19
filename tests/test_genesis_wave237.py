"""Genesis wave 237: zero crossing rate."""

from __future__ import annotations

import numpy as np
from utils.audio.zero_crossings import zero_crossing_rate


def test_zcr():
    tone = np.sin(np.linspace(0, 20 * np.pi, 1000, dtype=np.float32))
    silence = np.zeros(1000, dtype=np.float32)
    assert zero_crossing_rate(tone) > zero_crossing_rate(silence)
