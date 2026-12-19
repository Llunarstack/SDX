"""Genesis wave 151: stem mixer."""

from __future__ import annotations

import numpy as np
from utils.audio.mix import mix_stems


def test_mix_stems():
    a = np.ones(100, dtype=np.float32) * 0.2
    b = np.ones(80, dtype=np.float32) * 0.2
    out = mix_stems([a, b], gains=[1.0, 1.0], normalize=False)
    assert out.shape == (100,)
    assert abs(float(out[0]) - 0.4) < 1e-5
    assert abs(float(out[90]) - 0.2) < 1e-5
    normed = mix_stems([a, a], normalize=True, peak=0.5)
    assert float(np.max(np.abs(normed))) <= 0.5 + 1e-5
