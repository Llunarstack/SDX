"""Genesis wave 163: stereo helpers."""

from __future__ import annotations

import numpy as np
from utils.audio.stereo import pan_mono, to_mono, to_stereo


def test_stereo_mono():
    mono = np.ones(8, dtype=np.float32)
    st = to_stereo(mono)
    assert st.shape == (2, 8)
    assert np.allclose(to_mono(st), mono)
    panned = pan_mono(mono, pan=-1.0)
    assert panned[0].mean() > panned[1].mean()
