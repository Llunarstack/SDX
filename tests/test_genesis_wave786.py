"""Genesis wave 786: or_tokens / split_mono / unzip_pairs."""

from __future__ import annotations

import numpy as np
from pipelines.video.unzip_pairs import unzip_pairs
from utils.audio.split_mono import split_mono
from utils.prompt.or_tokens import or_tokens


def test_wave786():
    assert or_tokens(["dawn", "dusk"]) == "dawn or dusk"
    a, b = split_mono(np.arange(5, dtype=np.float32))
    assert a.tolist() == [0.0, 1.0] and b.tolist() == [2.0, 3.0, 4.0]
    left, right = unzip_pairs([(1, "a"), (2, "b")])
    assert left == [1, 2] and right == ["a", "b"]
