"""Genesis wave 767: all_where video/world + get_size + ndim_of."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.all_where import all_where as video_all_where
from utils.audio.ndim_of import ndim_of
from utils.generation.get_size import get_size
from utils.world.all_where import all_where as world_all_where


def test_helpers_bundle():
    assert video_all_where([2, 4, 6], lambda x: x % 2 == 0) is True
    assert world_all_where([1, 2, 3], lambda x: x > 0) is True
    assert get_size(Image.new("RGB", (7, 9))) == (7, 9)
    assert ndim_of(np.zeros((2, 4))) == 2
