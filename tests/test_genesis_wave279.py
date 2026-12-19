"""Genesis wave 279: mono to stereo pan."""

from __future__ import annotations

import numpy as np
from utils.audio.mono_to_stereo_pan import mono_to_stereo_pan


def test_mono_to_stereo_pan():
    x = np.ones(8, dtype=np.float32)
    st = mono_to_stereo_pan(x, pan=-1.0)
    assert st.shape == (2, 8)
    assert float(st[0].mean()) > float(st[1].mean())
