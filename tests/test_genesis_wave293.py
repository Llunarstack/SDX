"""Genesis wave 293: white noise."""

from __future__ import annotations

from utils.audio.noise_white import noise_white


def test_white_noise():
    a = noise_white(n=64, seed=1)
    b = noise_white(n=64, seed=1)
    c = noise_white(n=64, seed=2)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()
