"""Genesis wave 299: brown noise."""

from __future__ import annotations

from utils.audio.noise_brown import brown_noise


def test_brown_noise():
    a = brown_noise(n=256, seed=2)
    b = brown_noise(n=256, seed=2)
    assert a.tobytes() == b.tobytes()
