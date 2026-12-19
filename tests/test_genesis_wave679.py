"""Genesis wave 679: silence_stereo."""

from __future__ import annotations

from utils.audio.silence_stereo import silence_stereo


def test_silence_stereo():
    y = silence_stereo(5)
    assert y.shape == (2, 5)
    assert float(y.sum()) == 0.0
