"""Genesis wave 381: mono mixdown."""

from __future__ import annotations

import numpy as np
from utils.audio.mono_mixdown import mono_mixdown


def test_mono_mixdown():
    st = np.stack([np.ones(4), np.zeros(4)], axis=0).astype(np.float32)
    assert abs(float(mono_mixdown(st).mean()) - 0.5) < 1e-5
