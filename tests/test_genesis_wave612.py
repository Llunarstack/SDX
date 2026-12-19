"""Genesis wave 612: spectral_centroid_proxy."""

from __future__ import annotations

import numpy as np
from utils.audio.spectral_centroid_proxy import spectral_centroid_proxy


def test_spectral_centroid_proxy():
    x = np.array([1.0, -1.0] * 50, dtype=np.float32)
    assert spectral_centroid_proxy(x, sr=1000.0) > 0
