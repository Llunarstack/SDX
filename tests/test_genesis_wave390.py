"""Genesis wave 390: mid/side."""

from __future__ import annotations

import numpy as np
from utils.audio.mono_to_mid_side import from_mid_side, to_mid_side


def test_mid_side_roundtrip():
    st = np.stack([np.linspace(0, 1, 16), np.linspace(1, 0, 16)], axis=0).astype(np.float32)
    back = from_mid_side(to_mid_side(st))
    assert np.allclose(st, back, atol=1e-5)
