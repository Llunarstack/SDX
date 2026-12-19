"""Genesis wave 296: pink noise."""

from __future__ import annotations

from utils.audio.noise_pink import pink_noise


def test_pink_noise():
    a = pink_noise(n=256, seed=3)
    b = pink_noise(n=256, seed=3)
    assert a.tobytes() == b.tobytes()
    assert abs(float(a.mean())) < 0.05
