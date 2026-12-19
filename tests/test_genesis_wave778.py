"""Genesis wave 778: center_point / arange_signal."""

from __future__ import annotations

from PIL import Image
from utils.audio.arange_signal import arange_signal
from utils.generation.center_point import center_point


def test_wave778():
    assert center_point(Image.new("RGB", (5, 5))) == (2.0, 2.0)
    y = arange_signal(4)
    assert abs(float(y[0]) - 0.0) < 1e-6
    assert abs(float(y[-1]) - 0.75) < 1e-6
