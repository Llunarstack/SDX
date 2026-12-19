"""Genesis wave 221: ensure mono."""

from __future__ import annotations

import numpy as np
from utils.audio.mix_to_mono_file import ensure_mono


def test_ensure_mono():
    st = np.stack([np.ones(8), np.zeros(8)], axis=0).astype(np.float32)
    m = ensure_mono(st)
    assert m.shape == (8,) and abs(float(m.mean()) - 0.5) < 1e-5
