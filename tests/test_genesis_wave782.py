"""Genesis wave 782: stack_mono / flatten_once / always / never / quote / sides."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.flatten_once import flatten_once
from utils.audio.stack_mono import stack_mono
from utils.generation.longest_side import longest_side
from utils.generation.shortest_side import shortest_side
from utils.prompt.quote_token import quote_token
from utils.world.always import always
from utils.world.never import never


def test_wave782():
    y = stack_mono(np.ones(2), np.zeros(3))
    assert y.shape == (2, 3)
    assert flatten_once([1, [2, 3], 4]) == [1, 2, 3, 4]
    assert always() is True and never() is False
    assert quote_token("soft light") == '"soft light"'
    img = Image.new("RGB", (10, 4))
    assert longest_side(img) == 10 and shortest_side(img) == 4
