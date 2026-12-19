"""Genesis wave 801: format_of / range_signal / is_sorted / abs1."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.is_sorted import is_sorted
from utils.audio.range_signal import range_signal
from utils.generation.format_of import format_of
from utils.world.abs1 import abs1


def test_wave801():
    assert format_of(Image.new("RGB", (1, 1))) is None
    assert range_signal(np.array([-1.0, 2.0])) == (-1.0, 2.0)
    assert is_sorted([1, 2, 3]) is True
    assert abs1(-4) == 4.0
