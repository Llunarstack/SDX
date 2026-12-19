"""Genesis wave 809: sort/unique signal, lengths, mod2, filter_tokens, flatten_depth."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.flatten_depth import flatten_depth
from pipelines.video.lengths import lengths
from utils.audio.sort_signal import sort_signal
from utils.audio.unique_signal import unique_signal
from utils.generation.exif_orientation_noop import exif_orientation_noop
from utils.prompt.filter_tokens import filter_tokens
from utils.world.mod2 import mod2


def test_wave809():
    assert sort_signal(np.array([3.0, 1.0, 2.0])).tolist() == [1.0, 2.0, 3.0]
    assert unique_signal(np.array([1.0, 2.0, 1.0])).tolist() == [1.0, 2.0]
    assert lengths([[1], [2, 3]]) == [1, 2]
    assert mod2(17, 5) == 2
    assert filter_tokens(["aa", "b", "ccc"], lambda s: len(s) > 1) == ["aa", "ccc"]
    assert flatten_depth([1, [2, [3]], 4]) == [1, 2, 3, 4]
    img = Image.new("RGB", (2, 2))
    assert exif_orientation_noop(img).size == img.size
