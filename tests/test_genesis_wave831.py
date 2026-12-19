"""Genesis wave 831: unit_to_luma, invert, square, hinge, tokens_diff, score_iqr."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.square_frames import square_frames
from utils.agentic.score_iqr import score_iqr
from utils.audio.invert_polarity import invert_polarity
from utils.generation.luma_to_unit import luma_to_unit
from utils.generation.unit_to_luma_image import unit_to_luma_image
from utils.prompt.tokens_diff import tokens_diff
from utils.world.hinge import hinge


def test_wave831():
    img = Image.new("L", (2, 2), 128)
    roundtrip = unit_to_luma_image(luma_to_unit(img))
    assert abs(int(roundtrip.getpixel((0, 0))) - 128) <= 1
    inv = invert_polarity(np.array([0.5, -0.25], dtype=np.float32))
    assert abs(float(inv[0]) + 0.5) < 1e-6
    assert square_frames([2.0, -3.0]) == [4.0, 9.0]
    assert hinge(1.0, 0.5) == 0.5
    assert hinge(1.0, 2.0) == 0.0
    assert tokens_diff(["a", "b", "c"], ["b"]) == {"a", "c"}
    assert score_iqr([1.0, 2.0, 3.0, 4.0, 5.0]) > 0.0
