"""Genesis wave 293: white noise."""

from __future__ import annotations

from utils.audio.noise_white import white_noise


def test_white_noise():
    a = white_noise(n=64, seed=1)
    b = white_noise(n=64, seed=1)
    c = white_noise(n=64, seed=2)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()
