"""Genesis wave 147: audio fades."""

from __future__ import annotations

import numpy as np
from utils.audio.fade import apply_fade, fade_envelope


def test_fade_envelope():
    env = fade_envelope(100, fade_in=10, fade_out=10)
    assert env[0] == 0.0 and env[-1] == 0.0
    assert env[50] == 1.0
    x = np.ones(50, dtype=np.float32)
    y = apply_fade(x, fade_in=5, fade_out=5, curve="equal_power")
    assert y[0] == 0.0 and y[-1] == 0.0 and y[25] == 1.0
