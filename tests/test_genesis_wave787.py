"""Genesis wave 787: scale_to_short_side / pad_to / transpose_lists."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.transpose_lists import transpose_lists
from utils.audio.pad_to import pad_to
from utils.generation.scale_to_short_side import scale_to_short_side


def test_wave787():
    out = scale_to_short_side(Image.new("RGB", (100, 50)), 25)
    assert min(out.size) == 25
    assert pad_to(np.array([1.0, 2.0]), 4).tolist() == [1.0, 2.0, 0.0, 0.0]
    assert transpose_lists([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]
