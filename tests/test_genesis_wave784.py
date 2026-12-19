"""Genesis wave 784: fit_square / flip_signal / partition / both / and_tokens."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.partition import partition
from utils.audio.flip_signal import flip_signal
from utils.generation.fit_square import fit_square
from utils.prompt.and_tokens import and_tokens
from utils.world.both import both


def test_wave784():
    img = Image.new("RGB", (20, 10), (1, 2, 3))
    assert fit_square(img, 8).size == (8, 8)
    assert flip_signal(np.array([1.0, 2.0, 3.0])).tolist() == [3.0, 2.0, 1.0]
    yes, no = partition([1, 2, 3, 4], lambda x: x % 2 == 0)
    assert yes == [2, 4] and no == [1, 3]
    assert both(lambda x: x > 0, lambda x: x < 10)(5) is True
    assert and_tokens(["fog", "neon", "rain"]) == "fog, neon, and rain"
