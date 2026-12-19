"""Genesis wave 159: log spectrogram helpers."""

from __future__ import annotations

import numpy as np
from training.audio_log_spec import exp_magnitude, log_magnitude, normalize_spec


def test_log_spec():
    mag = np.array([[1.0, 2.0], [0.5, 4.0]], dtype=np.float32)
    logged = log_magnitude(mag)
    back = exp_magnitude(logged)
    assert np.allclose(back, mag, rtol=1e-5)
    norm, mean, std = normalize_spec(mag)
    assert abs(float(norm.mean())) < 1e-5
    assert std > 0
