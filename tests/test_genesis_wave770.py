"""Genesis wave 770: has_alpha / channels_of / index helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.index_of import index_of
from pipelines.video.last_index_of import last_index_of
from utils.audio.channels_of import channels_of
from utils.generation.has_alpha import has_alpha


def test_wave770():
    assert has_alpha(Image.new("RGBA", (2, 2))) is True
    assert channels_of(np.zeros((2, 8))) == 2
    assert index_of([1, 2, 3, 2], lambda x: x == 2) == 1
    assert last_index_of([1, 2, 3, 2], lambda x: x == 2) == 3
