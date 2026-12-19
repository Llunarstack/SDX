"""Genesis wave 781: diagonal / to_list / windows / apply / weight_token / area."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.windows import windows
from utils.audio.to_list import to_list
from utils.generation.area import area
from utils.generation.diagonal import diagonal
from utils.prompt.weight_token import weight_token
from utils.world.apply import apply


def test_wave781():
    assert abs(diagonal(Image.new("RGB", (3, 4))) - 5.0) < 1e-9
    assert to_list(np.array([1.0, 2.0])) == [1.0, 2.0]
    assert windows([1, 2, 3, 4], 2) == [[1, 2], [2, 3], [3, 4]]
    assert apply(lambda x: x + 1, 4) == 5
    assert weight_token("sharp", 1.2) == "(sharp:1.20)"
    assert area(Image.new("RGB", (2, 3))) == 6
