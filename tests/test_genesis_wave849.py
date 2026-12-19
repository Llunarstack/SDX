"""Genesis wave 849: blend_max, upsample, mean, intersects, snake, score_sum."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pipelines.video.mean_frames import mean_frames
from utils.agentic.score_sum import score_sum
from utils.audio.upsample_linear import upsample_linear
from utils.generation.blend_rgb_max import blend_rgb_max
from utils.prompt.snake_join import snake_join
from utils.world.intersects_bbox2 import intersects_bbox2


def test_wave849():
    a = Image.new("RGB", (1, 1), (10, 200, 10))
    b = Image.new("RGB", (1, 1), (100, 50, 100))
    assert blend_rgb_max(a, b).getpixel((0, 0)) == (100, 200, 100)
    up = upsample_linear(np.array([0.0, 1.0], dtype=np.float32), factor=2)
    assert up.shape == (3,) and abs(float(up[1]) - 0.5) < 1e-5
    assert abs(mean_frames([1.0, 3.0]) - 2.0) < 1e-12
    assert intersects_bbox2((0, 0, 2, 2), (1, 1, 3, 3))
    assert not intersects_bbox2((0, 0, 1, 1), (2, 2, 3, 3))
    assert snake_join(["soft", "light"]) == "soft_light"
    assert abs(score_sum([1.0, 2.0, 3.0]) - 6.0) < 1e-12
