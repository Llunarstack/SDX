"""Genesis wave 771: identity / palette / pixel_count / empty_like."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.audio.empty_like import empty_like_audio
from utils.generation.pixel_count import pixel_count
from utils.prompt.palette_tokens import palette_tokens
from utils.world.identity import identity


def test_wave771():
    assert identity(9) == 9
    assert "warm" in palette_tokens("warm")
    assert pixel_count(Image.new("RGB", (3, 4))) == 12
    y = empty_like_audio(np.ones(5, dtype=np.float32))
    assert y.shape == (5,) and float(y.sum()) == 0.0
