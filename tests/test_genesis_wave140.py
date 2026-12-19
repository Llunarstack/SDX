"""Genesis wave 140: silence trim."""

from __future__ import annotations

import numpy as np
from utils.audio.silence import is_silent, trim_silence


def test_trim_silence():
    x = np.zeros(4000, dtype=np.float32)
    x[1500:2500] = 0.5
    assert is_silent(np.zeros(100, dtype=np.float32))
    assert not is_silent(x[1500:2500])
    y = trim_silence(x, rms_thresh=0.05, frame=256, hop=128, pad_frames=1)
    assert 500 < len(y) < len(x)
    assert float(np.sqrt(np.mean(y * y))) > 0.05
