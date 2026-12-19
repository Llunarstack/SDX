"""Genesis wave 791: match_size / mean_signal / sorted_frames / cmp."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.sorted_frames import sorted_frames
from utils.audio.mean_signal import mean_signal
from utils.generation.match_size import match_size
from utils.world.cmp import cmp


def test_wave791():
    a = Image.new("RGB", (10, 5))
    b = Image.new("RGB", (4, 4))
    assert match_size(a, b).size == (4, 4)
    assert abs(mean_signal(np.array([1.0, 3.0])) - 2.0) < 1e-6
    assert sorted_frames([3, 1, 2]) == [1, 2, 3]
    assert cmp(2, 5) == -1
