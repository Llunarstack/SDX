"""Genesis wave 858: lighten, compressor, nan_safe, square_bbox, at_join, chebyshev."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pipelines.video.nan_safe_frames import nan_safe_frames
from utils.agentic.score_chebyshev import score_chebyshev
from utils.audio.compressor_simple import compressor_simple
from utils.generation.blend_rgb_lighten import blend_rgb_lighten
from utils.prompt.at_join import at_join
from utils.world.square_bbox2 import square_bbox2


def test_wave858():
    a = Image.new("RGB", (1, 1), (10, 200, 10))
    b = Image.new("RGB", (1, 1), (100, 50, 100))
    assert blend_rgb_lighten(a, b).getpixel((0, 0)) == (100, 200, 100)
    c = compressor_simple(np.array([0.2, 0.9], dtype=np.float32), threshold=0.5, ratio=2.0)
    assert abs(float(c[0]) - 0.2) < 1e-6 and float(c[1]) < 0.9
    assert nan_safe_frames([1.0, math.nan, math.inf], fill=0.0) == [1.0, 0.0, 0.0]
    assert square_bbox2(0, 0, 10, 4) == (0.0, -3.0, 10.0, 7.0)
    assert at_join(["user", "tag"]) == "user@tag"
    assert abs(score_chebyshev([0.0, 0.0], [1.0, 5.0]) - 5.0) < 1e-12
