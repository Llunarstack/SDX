"""Genesis wave 785: either / concat_mono / scan / scale_to_long_side."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.scan import scan
from utils.audio.concat_mono import concat_mono
from utils.generation.scale_to_long_side import scale_to_long_side
from utils.world.either import either


def test_wave785():
    assert either(lambda x: x < 0, lambda x: x > 5)(9) is True
    assert concat_mono(np.array([1.0]), np.array([2.0, 3.0])).tolist() == [1.0, 2.0, 3.0]
    assert scan([1, 2, 3], lambda a, b: a + b) == [1, 3, 6]
    out = scale_to_long_side(Image.new("RGB", (100, 50)), 20)
    assert max(out.size) == 20
